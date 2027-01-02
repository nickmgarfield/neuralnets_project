"""Compares heat pumps measured in homes with the laboratory model, and derives their field factors.

Running `python -m studies.validate_installed` prints the results, including the constants in
birches/heat_pump/field_factors.py. It takes a few seconds.

The field factor of a unit is its COP in the home divided by the COP that the laboratory model predicts for the same
hours. A factor of 0.8 means a COP 20% below the laboratory.
"""

import dataclasses

import numpy as np
import pandas as pd

from birches.common.units import BTU_PER_KWH
from birches.heat_pump import HeatPump, HeatPumpSystemType, compute_field_factor, field_factors
from studies import load_table

_WARM_RATING_TEMP_F = 47.0
_COLD_RATING_TEMP_F = 5.0

# Maximum heat output over peak heat used, for units of unknown size.
_ASSUMED_SIZE_RATIO = 1.5
# The field data include colder hours than the default shutoff temperature.
_SHUTOFF_TEMP_F = -40.0

# Bins for the effect of outdoor temperature. The third is the reference.
_TEMP_BIN_EDGES_F = (-15, 10, 20, 30, 40, 60)
_REFERENCE_BIN = 2
_MIN_BIN_ELECTRICITY_KWH = 30.0

# Average ratings of the 160 heat pumps metered in Maine, Table 14 of Efficiency Maine Trust (2026).
_MAINE_RATING_TEMPS_F = np.array([47.0, 17.0, 5.0])
_MAINE_MIN_HEAT_BTU_PER_H = np.array([3694.0, 3594.0, 2945.0])
_MAINE_MAX_HEAT_BTU_PER_H = np.array([22130.0, 18287.0, 16604.0])
_MAINE_MIN_HEAT_COP = np.array([4.66, 3.02, 2.63])
_MAINE_MAX_HEAT_COP = np.array([2.95, 2.40, 2.21])

# Example house: the average heat loss of the Maine homes at 5 F, falling to zero at 60 F.
_EXAMPLE_DESIGN_LOAD_BTU_PER_H = 25_700
_EXAMPLE_BALANCE_TEMP_F = 60.0
_EXAMPLE_NOMINAL_HEAT_BTU_PER_H = 41_000


def load_field_units() -> pd.DataFrame:
    """Loads the description of each heat pump measured in the field.

    Returns:
        pd.DataFrame: One row for each unit.
    """
    return load_table("field_units.csv", index_col="unit")


def load_field_hours() -> pd.DataFrame:
    """Loads the field measurements, averaged over similar hours.

    Returns:
        pd.DataFrame: One row for each group of similar hours of a unit.
    """
    return load_table("field_hours.csv")


def load_electricity_split() -> pd.DataFrame:
    """Loads the electricity of the ducted NREL homes by operating mode.

    Returns:
        pd.DataFrame: One row for each home.
    """
    return load_table("field_electricity_split.csv", index_col="unit")


def load_maine_curve() -> pd.DataFrame:
    """Loads the average performance of the Maine heat pumps against outdoor temperature.

    Returns:
        pd.DataFrame: Power, COP and heat at each outdoor temperature.
    """
    curve = load_table("maine_metered_curve.csv")
    curve["heat_btu_per_h"] = curve["power_kw"] * curve["cop"] * BTU_PER_KWH
    return curve


def load_maine_unit_cops() -> np.ndarray:
    """Loads the seasonal COPs of individual Maine heat pumps.

    Returns:
        np.ndarray: One COP for each unit.
    """
    return load_table("maine_unit_cop.csv")["seasonal_cop"].to_numpy()


def _load_ratings() -> pd.DataFrame:
    return load_table("field_ratings.csv", index_col="unit")


def build_laboratory_models(units: pd.DataFrame, size_ratio: float = _ASSUMED_SIZE_RATIO) -> dict[str, HeatPump]:
    """Builds the laboratory model of each unit.

    Units with published ratings are calibrated to them. The others get the generic model, because the study did not
    report what they were.

    Args:
        units (pd.DataFrame): Descriptions of the units.
        size_ratio (float): Maximum heat output over peak heat used, where the size is unknown.

    Returns:
        dict[str, HeatPump]: The models by the name of the unit.
    """
    models = {}
    for name, rating in _load_ratings().iterrows():
        max_heat_btu_per_h = rating["max_heat_47f_kbtu_per_h"] * 1000
        cold_heat_btu_per_h = rating["max_heat_5f_kbtu_per_h"] * 1000
        temps_f, heats_btu_per_h, cops = [_COLD_RATING_TEMP_F], [cold_heat_btu_per_h], [rating["max_heat_cop_5f"]]
        min_heat_btu_per_h = max_heat_btu_per_h
        if np.isfinite(rating["min_heat_47f_kbtu_per_h"]):
            min_heat_btu_per_h = rating["min_heat_47f_kbtu_per_h"] * 1000
            temps_f.append(_WARM_RATING_TEMP_F)
            heats_btu_per_h.append(min_heat_btu_per_h)
            cops.append(rating["min_heat_cop_47f"])
        models[name] = HeatPump(
            max_heat_btu_per_h,
            system_type=None,
            min_heat_fraction=min_heat_btu_per_h / max_heat_btu_per_h,
            shutoff_temp_f=_SHUTOFF_TEMP_F,
        ).calibrate_to_tests(
            outdoor_temp_f=temps_f,
            heat_btu_per_h=heats_btu_per_h,
            cop=cops,
            max_heat_outdoor_temp_f=[_COLD_RATING_TEMP_F, _WARM_RATING_TEMP_F],
            max_heat_btu_per_h=[cold_heat_btu_per_h, max_heat_btu_per_h],
        )
    for name, unit in units.iterrows():
        if name not in models:
            models[name] = HeatPump(
                size_ratio * unit["peak_heat_btu_per_h"], system_type=None, shutoff_temp_f=_SHUTOFF_TEMP_F
            )
    return models


def build_maine_model() -> HeatPump:
    """Builds the laboratory model of a heat pump with the average ratings of the Maine units.

    Returns:
        HeatPump: The heat pump.
    """
    return HeatPump(
        _MAINE_MAX_HEAT_BTU_PER_H[0],
        system_type=None,
        min_heat_fraction=_MAINE_MIN_HEAT_BTU_PER_H[0] / _MAINE_MAX_HEAT_BTU_PER_H[0],
        shutoff_temp_f=_SHUTOFF_TEMP_F,
    ).calibrate_to_tests(
        outdoor_temp_f=np.tile(_MAINE_RATING_TEMPS_F, 2),
        heat_btu_per_h=np.concatenate([_MAINE_MIN_HEAT_BTU_PER_H, _MAINE_MAX_HEAT_BTU_PER_H]),
        cop=np.concatenate([_MAINE_MIN_HEAT_COP, _MAINE_MAX_HEAT_COP]),
        max_heat_outdoor_temp_f=_MAINE_RATING_TEMPS_F,
        max_heat_btu_per_h=_MAINE_MAX_HEAT_BTU_PER_H,
    )


def add_laboratory_power(hours: pd.DataFrame, models: dict[str, HeatPump]) -> pd.DataFrame:
    """Adds the energy measured, and the electricity that the laboratory model predicts for the same heat.

    Args:
        hours (pd.DataFrame): Field measurements.
        models (dict[str, HeatPump]): Laboratory model of each unit.

    Returns:
        pd.DataFrame: A copy with the heat in Btu, and the measured and predicted electricity in kWh.
    """
    hours = hours.copy()
    power_kw = pd.Series(0.0, index=hours.index)
    for name, group in hours.groupby("unit"):
        # Heat beyond the maximum is charged at the COP of maximum output.
        result = models[name].run_at_load(group["heat_btu_per_h"], outdoor_temp_f=group["outdoor_temp_f"])
        power_kw[group.index] = np.where(
            group["heat_btu_per_h"] > 0, group["heat_btu_per_h"] / (result.cop * BTU_PER_KWH), result.power_kw
        )
    hours["heat_btu"] = hours["heat_btu_per_h"] * hours["hours"]
    hours["electricity_kwh"] = hours["power_kw"] * hours["hours"]
    hours["laboratory_kwh"] = power_kw * hours["hours"]
    return hours


def compute_temperature_effect(hours: pd.DataFrame) -> pd.DataFrame:
    """Computes how the field factor varies with outdoor temperature within a unit.

    Args:
        hours (pd.DataFrame): Output of add_laboratory_power().

    Returns:
        pd.DataFrame: One row per temperature bin: average temperature, and the quartiles across units of the factor
        relative to the same unit's factor in the reference bin.
    """
    bins = pd.cut(hours["outdoor_temp_f"], _TEMP_BIN_EDGES_F, labels=False).rename("bin")
    totals = hours.groupby(["unit", bins])[["laboratory_kwh", "electricity_kwh"]].sum()
    totals = totals[totals["electricity_kwh"] > _MIN_BIN_ELECTRICITY_KWH]
    factors = (totals["laboratory_kwh"] / totals["electricity_kwh"]).unstack()
    relative = factors.div(factors[_REFERENCE_BIN], axis=0)
    average_temp_f = (hours["outdoor_temp_f"] * hours["heat_btu"]).groupby(bins).sum() / hours["heat_btu"].groupby(
        bins
    ).sum()
    quartiles = relative.quantile([0.25, 0.5, 0.75]).T
    quartiles.columns = ["lower_quartile", "median", "upper_quartile"]
    return quartiles.assign(outdoor_temp_f=average_temp_f, units=relative.notna().sum())


def summarize_units(hours: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Computes seasonal COPs and field factors of each unit.

    Args:
        hours (pd.DataFrame): Output of add_laboratory_power().
        units (pd.DataFrame): Descriptions of the units.

    Returns:
        pd.DataFrame: The units, with their seasonal COP in the field and laboratory, their field factor over the
        season, and their factor corrected to the reference temperature as HeatPump uses it.
    """
    hours = hours.assign(
        corrected_kwh=hours["laboratory_kwh"] / field_factors.compute_temperature_factor(hours["outdoor_temp_f"])
    )
    totals = hours.groupby("unit")[["heat_btu", "electricity_kwh", "laboratory_kwh", "corrected_kwh"]].sum()
    units = units.join(totals)
    return units.assign(
        field_cop=units["heat_btu"] / (units["electricity_kwh"] * BTU_PER_KWH),
        laboratory_cop=units["heat_btu"] / (units["laboratory_kwh"] * BTU_PER_KWH),
        seasonal_factor=units["laboratory_kwh"] / units["electricity_kwh"],
        field_factor=units["corrected_kwh"] / units["electricity_kwh"],
    )


def evaluate_held_out(summary: pd.DataFrame) -> pd.DataFrame:
    """Predicts the winter electricity of each unit from other homes with the same type of system.

    Args:
        summary (pd.DataFrame): Output of summarize_units().

    Returns:
        pd.DataFrame: Log errors of predicted over measured electricity, for the laboratory model and with the field
        factor, and whether the measurement fell within the range predicted from the quartiles.
    """
    rows = []
    for name, unit in summary.iterrows():
        others = summary[(summary["system_type"] == unit["system_type"]) & (summary["home"] != unit["home"])]
        low, typical, high = np.quantile(others["field_factor"], [0.25, 0.5, 0.75])
        rows.append(
            {
                "unit": name,
                "system_type": unit["system_type"],
                "laboratory": np.log(unit["laboratory_kwh"] / unit["electricity_kwh"]),
                "installed": np.log(unit["corrected_kwh"] / typical / unit["electricity_kwh"]),
                "is_in_range": low <= unit["field_factor"] <= high,
            }
        )
    return pd.DataFrame(rows).set_index("unit")


def evaluate_maine() -> pd.DataFrame:
    """Predicts the average performance of the Maine heat pumps, which were not used in any fit.

    Returns:
        pd.DataFrame: The metered curve, with the COPs predicted by the laboratory model and as installed.
    """
    curve = load_maine_curve()
    laboratory = build_maine_model()
    typical = dataclasses.replace(laboratory, system_type=HeatPumpSystemType.DUCTLESS_SINGLE_ZONE)
    return curve.assign(
        laboratory_cop=laboratory.run_at_load(curve["heat_btu_per_h"], outdoor_temp_f=curve["outdoor_temp_f"]).cop,
        installed_cop=typical.run_at_load(curve["heat_btu_per_h"], outdoor_temp_f=curve["outdoor_temp_f"]).cop,
    )


def estimate_example_season() -> pd.DataFrame:
    """Estimates a year of heating for an average Maine home.

    Returns:
        pd.DataFrame: One row per estimate, with the seasonal COP and the electricity used in kWh.
    """
    outdoor_temp_f = load_table("augusta_weather.csv")["outdoor_temp_f"]
    load_btu_per_h = _EXAMPLE_DESIGN_LOAD_BTU_PER_H * np.clip(
        (_EXAMPLE_BALANCE_TEMP_F - outdoor_temp_f) / (_EXAMPLE_BALANCE_TEMP_F - _COLD_RATING_TEMP_F), 0, None
    )
    laboratory = HeatPump(_EXAMPLE_NOMINAL_HEAT_BTU_PER_H, system_type=None)
    cases = {("laboratory", ""): laboratory}
    for system_type in HeatPumpSystemType:
        for percentile in (25, 50, 75):
            cases[system_type.value, percentile] = HeatPump(
                _EXAMPLE_NOMINAL_HEAT_BTU_PER_H, system_type, field_factor=compute_field_factor(system_type, percentile)
            )
    rows = {}
    for name, heat_pump in cases.items():
        result = heat_pump.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temp_f)
        rows[name] = {
            "seasonal_cop": result.heat_btu_per_h.sum() / (result.power_kw.sum() * BTU_PER_KWH),
            "heat_btu": result.heat_btu_per_h.sum(),
            "electricity_kwh": result.power_kw.sum(),
            "unmet_share": result.unmet_load_btu_per_h.sum() / load_btu_per_h.sum(),
            "hours": len(load_btu_per_h),
        }
    return pd.DataFrame(rows).T


def split_shortfall(summary: pd.DataFrame) -> pd.DataFrame:
    """Breaks down the gap between laboratory and field COP in the NREL homes by cause.

    Args:
        summary (pd.DataFrame): Result of summarize_units.

    Returns:
        pd.DataFrame: One row per home. Each column adds one loss to those before it.
    """
    split = load_electricity_split()
    heat_btu = split["heat_btu"]
    auxiliary_btu = split["auxiliary_kwh"] * BTU_PER_KWH
    running_kwh = split["heating_power_kwh"]
    defrosting_kwh = running_kwh + split["defrost_power_kwh"]
    all_kwh = defrosting_kwh + split["off_power_kwh"]
    return pd.DataFrame(
        {
            "laboratory": summary["laboratory_cop"].reindex(split.index),
            "heating": (heat_btu + split["defrost_heat_btu"]) / (running_kwh * BTU_PER_KWH),
            "with_defrost": heat_btu / (defrosting_kwh * BTU_PER_KWH),
            "with_standby": heat_btu / (all_kwh * BTU_PER_KWH),
            "with_auxiliary": (heat_btu + auxiliary_btu) / (all_kwh * BTU_PER_KWH + auxiliary_btu),
        }
    )


def run_field_comparison(size_ratio: float = _ASSUMED_SIZE_RATIO) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compares every unit with the laboratory model.

    Args:
        size_ratio (float): Maximum output over peak heat used, for units of unknown make.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The hours with laboratory electricity, and the summary of each unit.
    """
    units = load_field_units()
    hours = add_laboratory_power(load_field_hours(), build_laboratory_models(units, size_ratio))
    return hours, summarize_units(hours, units)


def main() -> None:
    """Prints the comparison with the field data."""
    hours, summary = run_field_comparison()

    print("Field factor against outdoor temperature, relative to 20-30 F:")
    print(compute_temperature_effect(hours).round(3).to_string())

    columns = ["field_cop", "laboratory_cop", "seasonal_factor", "field_factor"]
    print("\nQuartiles by system type:")
    for keys in (["system_type"], ["system_type", "study"]):
        groups = summary.groupby(keys)
        quartiles = groups[columns].quantile([0.25, 0.5, 0.75]).rename_axis([*keys, "quantile"])
        print(quartiles.round(3).join(groups.size().rename("units")).to_string())
    multi_zone = summary[summary["system_type"] == "ductless_multi_zone"]
    print(multi_zone.groupby("zones")[columns].median().join(multi_zone.groupby("zones").size().rename("n")).round(2))

    print("\nMedian factor if maximum output is 1, 1.5 or 2.5 times the peak heat used:")
    for size_ratio in (1.0, 1.5, 2.5):
        _, resized = run_field_comparison(size_ratio)
        print(size_ratio, resized.groupby("system_type")["field_factor"].median().round(3).to_dict())

    errors = evaluate_held_out(summary)
    print("\nHeld-out errors in winter electricity:")
    for name, group in [("all", errors), *errors.groupby("system_type")]:
        print(
            name,
            len(group),
            {
                k: f"median {group[k].abs().median():.1%}, bias {group[k].mean():+.1%}"
                for k in ("laboratory", "installed")
            },
            f"within range {group['is_in_range'].mean():.0%}",
        )

    ducted = summary[summary["system_type"] == "ducted"].groupby("study")["field_factor"].median()
    print("\nDucted median factor by study:", ducted.round(3).to_dict())

    maine = evaluate_maine()
    print("\nMaine:")
    print(maine[::3].round(2).to_string())
    for name in ("laboratory_cop", "installed_cop"):
        print(name, "median error", f"{np.log(maine[name] / maine['cop']).abs().median():.1%}")
    cops = load_maine_unit_cops()
    print(
        "Quartiles over median, Maine units:", (np.quantile(cops, [0.25, 0.75]) / np.median(cops)).round(2), len(cops)
    )

    print("\nA year in an average Maine home:")
    print(estimate_example_season().round(3).to_string())

    print("\nCOP of the NREL homes as losses are added:")
    print(split_shortfall(summary).round(2).to_string())
    print(split_shortfall(summary).median().round(2).to_string())


if __name__ == "__main__":
    main()
