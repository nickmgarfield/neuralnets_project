"""Creates data/shocks.csv, the power outages and jumps in price that homes in each state have been through.

Usage: python -m studies.create_shocks path/to/eia_folder

The folder holds oil.xls, propane.xls and gas.xls of studies/create_fuel_prices.py, and three more files of the Energy
Information Administration:

  electricity_years.xlsx   https://www.eia.gov/electricity/data/state/avgprice_annual.xlsx
  electricity_months.xlsx  https://www.eia.gov/electricity/data/eia861m/xls/sales_revenue.xlsx
  outages.html             https://www.eia.gov/electricity/annual/html/epa_11_04.html
"""

import pathlib
import re
import sys

import numpy as np
import pandas as pd

from studies import DATA_DIR
from studies.create_fuel_prices import REGIONS, STATES, read_series

_FIRST_YEAR = 2000
_OUTAGE_YEARS = range(2025, 2014, -1)
_WINTER_MONTHS = (10, 11, 12, 1, 2, 3)
# A winter counts if it has this many prices, and an area if it has this many winters.
_MIN_PRICES, _MIN_WINTERS = 4, 15


def _average_winters(prices: pd.Series) -> pd.Series:
    """Averages the prices from October to March, by the year in which the winter ends."""
    winter = prices[prices.index.month.isin(_WINTER_MONTHS)].dropna()
    by_year = winter.groupby(winter.index.year + (winter.index.month >= 10))
    return by_year.mean()[by_year.count() >= _MIN_PRICES]


def _find_largest_rise(by_year: pd.Series) -> tuple[float, int]:
    """Finds the largest rise from one year to the next, as a share, and the year it led to."""
    by_year = by_year[by_year.index >= _FIRST_YEAR]
    rises = (by_year / by_year.shift() - 1)[np.diff(by_year.index, prepend=0) == 1].dropna()
    return round(float(rises.max()), 2), int(rises.idxmax())


def _load_electricity(folder: pathlib.Path) -> pd.DataFrame:
    """Loads the average price for homes by year and state. The yearly file ends early, so the monthly one follows it."""
    years = pd.read_excel(folder / "electricity_years.xlsx", skiprows=1)
    years = years[years["Industry Sector Category"] == "Total Electric Industry"]
    years = years.pivot(index="Year", columns="State", values="Residential").apply(pd.to_numeric, errors="coerce")
    months = pd.read_excel(folder / "electricity_months.xlsx", skiprows=3, header=None, usecols=[0, 2, 4, 5])
    months.columns = ["year", "state", "revenue", "sales"]
    months = months[months["state"].isin(STATES.values())]
    sums = months.astype({"year": int, "revenue": float, "sales": float}).groupby(["year", "state"]).sum()
    later = 100 * (sums["revenue"] / sums["sales"]).unstack()
    return pd.concat([years, later[later.index > years.index.max()]])


def _find_series(winters: pd.DataFrame, name: str, code: str) -> pd.Series:
    """Finds the winters of a state, or else of the smallest region that has enough of them."""
    labels = [label for label, codes in REGIONS.values() if code in codes.split()]
    columns = [name, *(column for label in labels for column in winters if re.search(rf"{label}\b", column)), "U.S."]
    return next(
        winters[column].dropna() for column in columns
        if column in winters and (winters[column].dropna().index >= _FIRST_YEAR).sum() >= _MIN_WINTERS
    )  # fmt: skip


def main() -> None:
    """Writes the table."""
    folder = pathlib.Path(sys.argv[1])
    winters = {fuel: read_series(folder / f"{fuel}.xls").apply(_average_winters) for fuel in ("oil", "propane", "gas")}
    electricity = _load_electricity(folder)

    outages = {}
    for row in re.findall(r"<tr.*?</tr>", (folder / "outages.html").read_text(errors="replace"), re.S):
        cells = [re.sub("<[^>]*>|&nbsp;", " ", cell).strip() for cell in re.findall(r"<td.*?</td>", row, re.S)]
        if cells and cells[0] in STATES:
            # Of the five blocks of columns the fourth has all utilities and all events.
            block = cells[1 + 3 * len(_OUTAGE_YEARS) :][: len(_OUTAGE_YEARS)]
            outages[cells[0]] = pd.to_numeric(pd.Series(block, index=_OUTAGE_YEARS), errors="coerce") / 60

    rows = []
    for name, code in STATES.items():
        row = {
            "state": code,
            "outage_hours": round(outages[name].mean(), 1),
            "worst_outage_hours": round(outages[name].max(), 1),
            "worst_outage_year": outages[name].idxmax(),
        }
        for fuel in ("electricity", "gas", "oil", "propane"):
            series = electricity[code] if fuel == "electricity" else _find_series(winters[fuel], name, code)
            row[f"{fuel}_rise"], row[f"{fuel}_rise_year"] = _find_largest_rise(series)
        rows.append(row)
    notes = [
        "Shocks to home heating in each state, from the Energy Information Administration.",
        f"outage_hours: hours without power of the average customer per year, {min(_OUTAGE_YEARS)} to {max(_OUTAGE_YEARS)}, storms included. "
        "https://www.eia.gov/electricity/annual/html/epa_11_04.html",
        f"rise: largest rise of the average home price from one year to the next since {_FIRST_YEAR}, as a share. Calendar years for "
        "electricity, winters for fuels, by the year they end in. States without a survey have the rise of their region.",
        "Created by studies/create_shocks.py",
    ]  # fmt: skip
    text = "".join(f"# {note}\n" for note in notes) + pd.DataFrame(rows).to_csv(index=False)
    (DATA_DIR / "shocks.csv").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
