"""Measures how well the boiler model predicts tests it was not calibrated to.

Running `python -m model.validate_boiler` prints the results. It takes a few seconds. All errors are logarithms of
predicted over measured fuel use.
"""

import numpy as np
import pandas as pd

from model import calibrate
from model.boiler import BTU_PER_GALLON_OIL, BoilerControl, OilBoiler
from model.validate import format_error_table

# Heat needed by the source's example house on its design day.
_EXAMPLE_DESIGN_LOAD_BTU_PER_H = 40_000

_PART_LOAD_MODES = ("heating", "hot_water", "mixed")


def load_boiler_tests(representative_only: bool = True) -> pd.DataFrame:
    """Loads the laboratory tests.

    Args:
        representative_only: Whether to leave out tests at unusual drafts or temperatures.

    Returns:
        One row per test, including the average heat output and fuel use.
    """
    tests = pd.read_csv(calibrate.DATA_DIR / "boiler_tests.csv", comment="#", dtype={"unit": str})
    tests = tests.rename(columns={"output_btu_per_h": "heat_btu_per_h", "input_btu_per_h": "fuel_btu_per_h"})
    return tests[tests["representative"] == 1].reset_index(drop=True) if representative_only else tests


def load_boiler_units() -> pd.DataFrame:
    """Loads the description, label rating and annual efficiency of each unit."""
    units = pd.read_csv(calibrate.DATA_DIR / "boiler_units.csv", comment="#", dtype={"unit": str})
    return units.set_index("unit")


def calibrate_boiler(tests: pd.DataFrame, nominal_heat_btu_per_h: float) -> OilBoiler:
    """Calibrates a boiler to the tests of one unit."""
    return OilBoiler(nominal_heat_btu_per_h).calibrate_to_tests(tests["heat_btu_per_h"], tests["fuel_btu_per_h"])


def _compute_fuel_errors(boiler: OilBoiler, tests: pd.DataFrame) -> np.ndarray:
    return np.log(boiler.run_at_load(tests["heat_btu_per_h"]).fuel_btu_per_h / tests["fuel_btu_per_h"]).to_numpy()


def evaluate_part_load(tests: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Predicts the fuel used in each part load test.

    Args:
        tests: Laboratory tests.
        units: Descriptions of the units.

    Returns:
        The part load tests, with the error of the model after calibrating to the other tests of the unit, and after
        calibrating only to its steady and idle tests. Also the error of assuming the label efficiency.
    """
    results = []
    for unit, unit_tests in tests.groupby("unit"):
        is_part_load = unit_tests["mode"].isin(_PART_LOAD_MODES)
        is_steady = unit_tests["mode"] == "steady"
        if not is_part_load.any():
            continue
        nominal_heat_btu_per_h = unit_tests.loc[is_steady, "heat_btu_per_h"].mean()
        part_load = unit_tests[is_part_load].copy()
        part_load["heat_fraction"] = part_load["heat_btu_per_h"] / nominal_heat_btu_per_h

        two_test_boiler = calibrate_boiler(unit_tests[~is_part_load], nominal_heat_btu_per_h)
        part_load["two_test"] = _compute_fuel_errors(two_test_boiler, part_load)
        for index in part_load.index:
            calibrated_boiler = calibrate_boiler(unit_tests.drop(index), nominal_heat_btu_per_h)
            part_load.loc[index, "calibrated"] = _compute_fuel_errors(calibrated_boiler, part_load.loc[[index]])[0]
        label_fuel_btu_per_h = part_load["heat_btu_per_h"] / (units.loc[unit, "afue_pct"] / 100)
        part_load["label"] = np.log(label_fuel_btu_per_h / part_load["fuel_btu_per_h"])
        results.append(part_load)
    return pd.concat(results)


def fit_units(tests: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Calibrates every unit to all its tests.

    Args:
        tests: Laboratory tests.
        units: Descriptions of the units.

    Returns:
        The descriptions, with the fitted steady efficiency and idle loss. Units without part load tests keep the
        values reported by the source.
    """
    fitted = units.assign(steady_efficiency=units["steady_pct"] / 100, idle_loss_fraction=units["idle_pct"] / 100)
    for unit, unit_tests in tests.groupby("unit"):
        if unit_tests["mode"].isin(_PART_LOAD_MODES).any():
            nominal_heat_btu_per_h = unit_tests.loc[unit_tests["mode"] == "steady", "heat_btu_per_h"].mean()
            boiler = calibrate_boiler(unit_tests, nominal_heat_btu_per_h)
            fitted.loc[unit, "steady_efficiency"] = boiler.steady_efficiency
            fitted.loc[unit, "idle_loss_fraction"] = boiler.idle_loss_fraction
    return fitted


def compute_annual_efficiency(steady_efficiency, idle_loss_fraction, full_load_hours):
    """Computes annual efficiency for a boiler that stays on all year.

    The model is linear in load, so the annual total does not depend on how the load is distributed over the year.

    Args:
        steady_efficiency: Efficiency with the burner on continuously.
        idle_loss_fraction: Idle fuel use as a fraction of full fuel use.
        full_load_hours: Annual heat output divided by nominal heat output, in hours.

    Returns:
        Annual heat output divided by annual fuel energy.
    """
    heat_fraction = full_load_hours / 8760
    return steady_efficiency * heat_fraction / (heat_fraction + idle_loss_fraction * (1 - heat_fraction))


def compute_source_full_load_hours(units: pd.DataFrame, size_ratio: float) -> float:
    """Infers the annual load of the source's example house from its results for all units.

    Args:
        units: Descriptions of the units.
        size_ratio: Boiler output divided by the largest load of the house.

    Returns:
        Annual heat output divided by the nominal output of a boiler of this size, in hours.
    """
    if size_ratio not in (2, 3):
        # The house is the same, so the hours are inversely proportional to boiler size.
        return compute_source_full_load_hours(units, 3) * 3 / size_ratio
    candidates = np.linspace(500, 3000, 2501)
    reported = units[f"annual_{size_ratio}x_pct"].dropna() / 100
    units = units.loc[reported.index]
    errors = [
        np.median(
            np.abs(compute_annual_efficiency(units["steady_pct"] / 100, units["idle_pct"] / 100, hours) - reported)
        )
        for hours in candidates
    ]
    return float(candidates[np.argmin(errors)])


def evaluate_annual_methods(units: pd.DataFrame, full_load_hours: float) -> pd.DataFrame:
    """Compares ways to estimate annual fuel use without testing the boiler.

    Every typical value is a median of the other units.

    Args:
        units: Fitted units.
        full_load_hours: Annual heat output divided by nominal heat output.

    Returns:
        One row per rated oil boiler, with the error in annual fuel use of each method.
    """
    units = units.assign(
        annual_efficiency=compute_annual_efficiency(
            units["steady_efficiency"], units["idle_loss_fraction"], full_load_hours
        )
    )
    rows = {}
    for unit, boiler in units[units["afue_pct"].notna() & (units["fuel"] == "oil")].iterrows():
        # The two modes of unit 12 are the same boiler.
        others = units[units.index.str.rstrip("ab") != unit.rstrip("ab")]
        same_control = others[others["control"] == boiler["control"]]
        idle_loss_fraction = same_control["idle_loss_fraction"].median()
        estimates = {
            "label": boiler["afue_pct"] / 100,
            "typical_unit": others["annual_efficiency"].median(),
            "label_and_control": compute_annual_efficiency(
                boiler["afue_pct"] / 100 - (others["afue_pct"] / 100 - others["steady_efficiency"]).median(),
                idle_loss_fraction,
                full_load_hours,
            ),
            "combustion_and_control": compute_annual_efficiency(
                boiler["combustion_pct"] / 100
                - (others["combustion_pct"] / 100 - others["steady_efficiency"]).median(),
                idle_loss_fraction,
                full_load_hours,
            ),
        }
        errors = {method: np.log(boiler["annual_efficiency"] / estimate) for method, estimate in estimates.items()}
        rows[unit] = {"annual_efficiency": boiler["annual_efficiency"], **errors}
    return pd.DataFrame(rows).T


def compute_temperature_effect() -> pd.DataFrame:
    """Measures how the idle loss of two boilers changed with water temperature.

    Returns:
        The idle loss implied by each test of units 5 and 8 at a known temperature, relative to the fuel used with the
        burner on continuously.
    """
    tests = load_boiler_tests(representative_only=False)
    rows = []
    for unit, modes in (("5", ("heating",)), ("8", ("idle",))):
        unit_tests = tests[tests["unit"] == unit]
        steady = unit_tests[unit_tests["mode"] == "steady"]
        nominal_heat_btu_per_h = steady["heat_btu_per_h"].mean()
        nominal_fuel_btu_per_h = steady["fuel_btu_per_h"].mean()
        for test in unit_tests[unit_tests["mode"].isin(modes) & unit_tests["boiler_temp_f"].notna()].itertuples():
            heat_fraction = test.heat_btu_per_h / nominal_heat_btu_per_h
            idle_loss_fraction = (test.fuel_btu_per_h / nominal_fuel_btu_per_h - heat_fraction) / (1 - heat_fraction)
            rows.append(
                {
                    "unit": unit,
                    "test": test.test,
                    "boiler_temp_f": test.boiler_temp_f,
                    "idle_loss_fraction": idle_loss_fraction,
                }
            )
    return pd.DataFrame(rows)


def evaluate_older_boilers() -> pd.DataFrame:
    """Predicts the seasonal efficiency of very oversized 1970s boilers from less oversized ones.

    With the model, fuel used per unit of heat is a straight line in boiler size.

    Returns:
        The error in fuel use at 3 and 4 times the needed size, after fitting each boiler at 1 and 2 times.
    """
    seasons = pd.read_csv(calibrate.DATA_DIR / "older_boiler_seasons.csv", comment="#")
    fuel_per_heat = 1 / seasons.pivot(index="boiler", columns="size_ratio", values="seasonal_efficiency")
    slope = fuel_per_heat[2] - fuel_per_heat[1]
    return pd.DataFrame(
        {
            size_ratio: np.log((fuel_per_heat[2] + slope * (size_ratio - 2)) / fuel_per_heat[size_ratio])
            for size_ratio in (3, 4)
        }
    )


def compare_example_house(units: pd.DataFrame, size_ratio: float = 3) -> pd.DataFrame:
    """Compares label and predicted oil use for the source's example house.

    Args:
        units: Descriptions of the units.
        size_ratio: Boiler output divided by the largest load of the house.

    Returns:
        Annual efficiency and oil use with an 84% label, and with each kind of control at 84% combustion efficiency.
    """
    nominal_heat_btu_per_h = size_ratio * _EXAMPLE_DESIGN_LOAD_BTU_PER_H
    average_load_btu_per_h = nominal_heat_btu_per_h * compute_source_full_load_hours(units, size_ratio) / 8760
    rows = {"label": 0.84}
    for control in BoilerControl:
        boiler = OilBoiler.from_inspection(nominal_heat_btu_per_h, combustion_efficiency=0.84, control=control)
        rows[control.value] = float(boiler.run_at_load(average_load_btu_per_h).efficiency)
    example = pd.DataFrame({"efficiency": rows})
    example["gallons"] = average_load_btu_per_h * 8760 / example["efficiency"] / BTU_PER_GALLON_OIL
    return example


def main() -> None:
    """Prints the accuracy of the model and the typical values used in boiler.py."""
    tests, units = load_boiler_tests(), load_boiler_units()
    results = evaluate_part_load(tests, units)
    methods = ["calibrated", "two_test", "label"]
    for name, subset in {
        "all": results,
        "heating": results[results["mode"] == "heating"],
        "hot water": results[results["mode"] == "hot_water"],
    }.items():
        print(f"\nError in fuel use, part load tests: {name}")
        print(format_error_table({method: subset[method] for method in methods}))
        print("bias:", subset[methods].mean().round(3).to_dict())
    print(results.groupby("unit")[["calibrated", "two_test"]].agg(lambda errors: errors.abs().mean()).round(3))

    print("\nCheck of the annual calculation against the source, percentage points")
    for size_ratio in (2, 3):
        hours = compute_source_full_load_hours(units, size_ratio)
        predicted = 100 * compute_annual_efficiency(units["steady_pct"] / 100, units["idle_pct"] / 100, hours)
        differences = (predicted - units[f"annual_{size_ratio}x_pct"]).dropna().round(1)
        print(f"  {size_ratio}x: {hours:.0f} full load hours, differences {differences.to_dict()}")

    fitted = fit_units(tests, units)
    print("\nFitted units\n", fitted[["control", "afue_pct", "steady_efficiency", "idle_loss_fraction"]].round(4))
    oil = fitted[fitted["fuel"] == "oil"]
    combustion_gap = fitted["combustion_pct"] / 100 - fitted["steady_efficiency"]
    print("Typical steady efficiency:", round(oil["steady_efficiency"].median(), 4))
    print("Typical combustion minus steady efficiency:", round(combustion_gap.median(), 4))
    for control in BoilerControl:
        idle_loss_fractions = fitted.loc[fitted["control"] == control.value, "idle_loss_fraction"]
        print(f"Typical idle loss, {control.value}: {idle_loss_fractions.median():.4f} of {len(idle_loss_fractions)}")

    annual = evaluate_annual_methods(fitted, compute_source_full_load_hours(units, 3))
    print("\nError in annual fuel use for units 3 times larger than needed")
    print(annual.round(3).to_string())
    print(format_error_table({method: annual[method] for method in annual.columns[1:]}))
    print("\nError in fuel use of 1970s boilers, by size relative to need\n", evaluate_older_boilers().round(3))
    for size_ratio in (1.5, 2, 3, 4):
        print(f"\nExample house, boiler {size_ratio}x\n", compare_example_house(units, size_ratio).round(3))
    print("\nIdle loss against water temperature\n", compute_temperature_effect().round(4))


if __name__ == "__main__":
    main()
