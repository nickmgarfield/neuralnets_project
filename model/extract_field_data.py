"""Condenses the published field measurements into the tables in model/data/.

Usage: python -m model.extract_field_data path/to/cadmus_folder path/to/nrel_folder

The raw files total about 4 GB and are not redistributed here. Both sets come from the US Department of Energy's
Heat Pump Field Database, https://heatpumpdata.energy.gov:

  Cadmus: hourly spreadsheets of the 2020-2021 study of homes in Massachusetts and New York.
  NREL: minute files named NREL_2021_2023_site_*_hp_MINUTE*.csv.

Hours are grouped by outdoor temperature and heat output within each unit, which shrinks the data by a factor of 50 and
changes the electricity that the laboratory model predicts by less than 1%.
"""

import concurrent.futures
import pathlib
import re
import sys

import numpy as np
import pandas as pd

from model import calibrate
from model.units import BTU_PER_KWH

_WINTER_MONTHS = (12, 1, 2, 3)
_TEMP_BIN_F = 5.0
# Edges of the heat output bins, as fractions of the unit's peak hour.
_HEAT_BIN_EDGES = (-np.inf, 0.001, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, np.inf)
# Heat output exceeded in only 0.5% of hours.
_PEAK_QUANTILE = 0.995

# Cadmus months are dropped if the unit drew substantial power but recorded no heat in more than this share of hours,
# because the heat sensors must have failed.
_SUBSTANTIAL_POWER_KW = 0.3
_MAX_MISSING_HEAT_SHARE = 0.05
_MIN_SUBSTANTIAL_HOURS = 100
_MIN_UNIT_ELECTRICITY_KWH = 200.0
_CADMUS_COLUMNS = ("site", "outdoor_unit", "type", "zones", "time_utc", "time")

# Airflow in cubic feet per minute is this coefficient times the cube root of blower power in kW, from Table 8 of the
# NREL report. Site 9 is left out as in the report. Site 3 is left out because its published COP cannot be reproduced.
_NREL_FAN_COEFFICIENTS = {
    1: 1851.83, 2: 1935.90, 4: 1696.72, 5: 1643.87, 6: 1624.89, 7: 1439.28, 8: 1848.41, 10: 1608.64, 11: 1733.14,
    12: 1916.93, 13: 1426.82,
}  # fmt: skip
_NREL_ELEVATIONS_FT = {
    1: 380, 2: 666, 4: 499, 5: 1648, 6: 2002, 7: 1876, 8: 2487, 10: 3570, 11: 1843, 12: 1843, 13: 1900,
}  # fmt: skip
_COMPRESSOR_ON_KW = 0.2
_AUXILIARY_ON_KW = 0.5
_M3_PER_S_PER_CFM = 4.719e-4


def _group_hours(hours: pd.DataFrame) -> pd.DataFrame:
    """Averages the hours of one unit within bins of outdoor temperature and heat output."""
    temp_f = hours["outdoor_temp_c"] * 1.8 + 32
    peak_heat_btu_per_h = hours["heat_btu_per_h"].quantile(_PEAK_QUANTILE)
    groups = hours.groupby(
        [
            np.floor(temp_f / _TEMP_BIN_F),
            pd.cut(hours["heat_btu_per_h"] / peak_heat_btu_per_h, _HEAT_BIN_EDGES, labels=False),
        ]
    )
    binned = groups[["outdoor_temp_c", "heat_btu_per_h", "power_kw"]].mean()
    binned.insert(0, "hours", groups.size())
    return binned.reset_index(drop=True)


def _classify_cadmus_system(description: str) -> str:
    if description.startswith("Singlezone Centrally"):
        return "ducted"
    return "ductless_single_zone" if description.startswith("Singlezone") else "ductless_multi_zone"


def _read_cadmus_file(path: pathlib.Path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None, engine="calamine")
    (sheet,) = (sheet for sheet in sheets.values() if any("COP" in str(column) for column in sheet.columns))
    # Column order is the same in every file, unlike the spelling of the first name.
    selected = sheet.iloc[:, [0, 1, 2, 3, 4, 5, 6, 9, 11, 16, 18]]
    selected.columns = [*_CADMUS_COLUMNS, "temp_f", "power_kw", "resistance_kw", "heat_btu_per_h", "heating_flag"]
    return selected


def extract_cadmus(folder: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extracts winter performance from the Cadmus spreadsheets.

    Args:
        folder: Folder with one spreadsheet per home.

    Returns:
        The binned hours, and one row per outdoor unit.
    """
    with concurrent.futures.ProcessPoolExecutor(4) as executor:
        hours = pd.concat(executor.map(_read_cadmus_file, sorted(folder.glob("*.xlsx"))))
    hours["time"] = pd.to_datetime(hours["time"], format="mixed")
    hours = hours.drop_duplicates(["site", "outdoor_unit", "time"])
    # Hours with resistance heat are left out because the heat measured includes it.
    hours = hours[
        (hours["heating_flag"] == "Y")
        & hours["time"].dt.month.isin(_WINTER_MONTHS)
        & (hours["resistance_kw"].fillna(0) < 0.01)
    ].dropna(subset=["temp_f", "power_kw", "heat_btu_per_h"])
    hours["outdoor_temp_c"] = calibrate.fahrenheit_to_celsius(hours["temp_f"])
    hours["month"] = hours["time"].dt.month

    substantial = hours[hours["power_kw"] > _SUBSTANTIAL_POWER_KW]
    months = substantial.assign(is_missing=substantial["heat_btu_per_h"] <= 3.4).groupby(
        ["site", "outdoor_unit", "month"]
    )
    month_quality = months["is_missing"].agg(["mean", "size"])
    is_good = (month_quality["mean"] < _MAX_MISSING_HEAT_SHARE) & (month_quality["size"] >= _MIN_SUBSTANTIAL_HOURS)
    good_months = month_quality[is_good].reset_index()[["site", "outdoor_unit", "month"]]
    hours = hours.merge(good_months, on=["site", "outdoor_unit", "month"])

    bins, units = [], []
    for (site, outdoor_unit), unit_hours in hours.groupby(["site", "outdoor_unit"]):
        if unit_hours["power_kw"].sum() < _MIN_UNIT_ELECTRICITY_KWH:
            continue
        name = f"{site}-{int(outdoor_unit[-2:])}"
        bins.append(_group_hours(unit_hours).assign(unit=name))
        units.append(
            {
                "unit": name,
                "home": site,
                "study": "cadmus",
                "system_type": _classify_cadmus_system(unit_hours["type"].iloc[0]),
                "zones": unit_hours["zones"].iloc[0],
                "peak_heat_btu_per_h": unit_hours["heat_btu_per_h"].quantile(_PEAK_QUANTILE),
            }
        )
    return pd.concat(bins), pd.DataFrame(units)


def _read_nrel_file(path: pathlib.Path) -> tuple[pd.DataFrame, dict] | None:
    """Reconstructs heat output from the minute data of one home."""
    site = int(re.search(r"site_(\d+)_", path.name).group(1))
    if site not in _NREL_FAN_COEFFICIENTS:
        return None
    supply_columns = [f"SA_temp_duct{duct}_F" for duct in range(1, 5)]
    minutes = pd.read_csv(
        path,
        usecols=["local_datetime", "OA_temp_F", "ODU_pwr_kW", "fan_pwr_kW", "AHU_pwr_kW", "RA_temp_F", *supply_columns],
    )
    # The report's heating season. The timestamps sort as text.
    is_winter = (minutes["local_datetime"] >= "2021-10-01") & (minutes["local_datetime"] < "2022-03-31")
    minutes = minutes[is_winter].dropna(subset=["OA_temp_F", "ODU_pwr_kW", "fan_pwr_kW", "RA_temp_F"])

    supply_temp_c = calibrate.fahrenheit_to_celsius(minutes[supply_columns].mean(axis=1))
    return_temp_c = calibrate.fahrenheit_to_celsius(minutes["RA_temp_F"])
    air_density = 1.2 * np.exp(-_NREL_ELEVATIONS_FT[site] * 0.3048 / 8400) * 293 / (supply_temp_c + 273.15)
    airflow_m3_per_s = _NREL_FAN_COEFFICIENTS[site] * np.cbrt(minutes["fan_pwr_kW"].clip(lower=0)) * _M3_PER_S_PER_CFM
    measured_heat_btu_per_h = air_density * airflow_m3_per_s * 1.007 * (supply_temp_c - return_temp_c) * BTU_PER_KWH

    strip_kw = minutes["AHU_pwr_kW"] - minutes["fan_pwr_kW"]
    strip_kw = strip_kw.where(strip_kw > _AUXILIARY_ON_KW, 0)
    is_on = minutes["ODU_pwr_kW"] > _COMPRESSOR_ON_KW
    is_heating = is_on & (supply_temp_c > return_temp_c)
    is_defrosting = is_on & ~is_heating
    power_kw = minutes["ODU_pwr_kW"] + minutes["fan_pwr_kW"]
    minutes = minutes.assign(
        # Heat drawn from the house during defrosting counts against the heat delivered.
        heat_btu_per_h=(measured_heat_btu_per_h - strip_kw * BTU_PER_KWH).clip(lower=0).where(is_heating, 0)
        + measured_heat_btu_per_h.where(is_defrosting, 0),
        power_kw=power_kw,
        heating_power_kw=power_kw.where(is_heating, 0),
        defrost_power_kw=power_kw.where(is_defrosting, 0),
        off_power_kw=power_kw.where(~is_on, 0),
        defrost_heat_btu_per_h=-measured_heat_btu_per_h.where(is_defrosting, 0),
        auxiliary_kw=strip_kw,
        outdoor_temp_c=calibrate.fahrenheit_to_celsius(minutes["OA_temp_F"]),
    )
    value_columns = minutes.columns[minutes.columns.str.endswith(("_kw", "_btu_per_h", "_c"))]
    hours = minutes.groupby(minutes["local_datetime"].str[:13])[value_columns].mean()
    hours["heat_btu_per_h"] = hours["heat_btu_per_h"].clip(lower=0)
    totals = hours[value_columns.drop("outdoor_temp_c")].sum()
    totals = totals.rename(lambda c: c.replace("_btu_per_h", "_btu").replace("_kw", "_kwh"))
    name = f"NREL_{site:02d}"
    unit = {
        "unit": name,
        "home": name,
        "study": "nrel",
        "system_type": "ducted",
        "zones": 1,
        "peak_heat_btu_per_h": hours["heat_btu_per_h"].quantile(_PEAK_QUANTILE),
        **totals.drop("power_kwh").to_dict(),
    }
    return _group_hours(hours).assign(unit=name), unit


def extract_nrel(folder: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extracts winter performance from the NREL minute files.

    Args:
        folder: Folder with one file per home.

    Returns:
        The binned hours, and one row per home with its electricity split by operating mode.
    """
    with concurrent.futures.ProcessPoolExecutor(3) as executor:
        results = [result for result in executor.map(_read_nrel_file, sorted(folder.glob("*_MINUTE*.csv"))) if result]
    bins, units = zip(*results, strict=True)
    return pd.concat(bins), pd.DataFrame(units).sort_values("unit")


def _write(table: pd.DataFrame, name: str, comment: str) -> None:
    path = calibrate.DATA_DIR / name
    path.write_text("".join(f"# {line}\n" for line in comment.splitlines()) + table.to_csv(index=False), "utf-8")


def main() -> None:
    """Writes the tables from the two folders named on the command line."""
    cadmus_folder, nrel_folder = map(pathlib.Path, sys.argv[1:3])
    cadmus_bins, cadmus_units = extract_cadmus(cadmus_folder)
    nrel_bins, nrel_units = extract_nrel(nrel_folder)

    bins = pd.concat([cadmus_bins, nrel_bins]).round({"outdoor_temp_c": 2, "heat_btu_per_h": 0, "power_kw": 4})
    _write(
        bins[["unit", "hours", "outdoor_temp_c", "heat_btu_per_h", "power_kw"]],
        "field_hours.csv",
        "Winter performance of heat pumps in homes, averaged over hours with similar outdoor temperature and heat\n"
        "output. Written by model/extract_field_data.py, which names the sources and explains the selection. Power\n"
        "includes fans, defrosting and time spent off, but not resistance heat.",
    )
    operating_columns = [column for column in nrel_units.columns if column.endswith(("_kwh", "_btu"))]
    _write(
        pd.concat([cadmus_units, nrel_units[cadmus_units.columns]]).round({"peak_heat_btu_per_h": 0}),
        "field_units.csv",
        "Heat pumps in field_hours.csv. Written by model/extract_field_data.py. Peak heat is the hourly output\n"
        "exceeded in 0.5% of hours.",
    )
    _write(
        nrel_units[["unit", *operating_columns]].round(0).astype({column: int for column in operating_columns}),
        "field_electricity_split.csv",
        "Heat and electricity of eleven ducted homes over one winter, by operating mode. Written by\n"
        "model/extract_field_data.py. The auxiliary column is resistance heat, which heat_btu excludes. Heat drawn\n"
        "from the house to melt frost (defrost_heat_btu) has been subtracted from heat_btu.",
    )


if __name__ == "__main__":
    main()
