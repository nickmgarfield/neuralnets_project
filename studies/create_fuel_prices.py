"""Creates data/fuel_prices.csv, the average price of energy for homes in each state.

Usage: python -m studies.create_fuel_prices path/to/eia_folder

The folder holds four files of the Energy Information Administration, all with prices for homes:

  oil.xls            https://www.eia.gov/dnav/pet/xls/PET_PRI_WFR_A_EPD2F_PRS_DPGAL_W.xls
  propane.xls        https://www.eia.gov/dnav/pet/xls/PET_PRI_WFR_A_EPLLPA_PRS_DPGAL_W.xls
  gas.xls            https://www.eia.gov/dnav/ng/xls/NG_PRI_SUM_A_EPG0_PRS_DMCF_M.xls
  electricity.xlsx   https://www.eia.gov/electricity/monthly/xls/table_5_06_b.xlsx

Reading the .xls files needs the package xlrd. The weekly surveys of oil and propane leave out many states. Those get the
average of the smallest surveyed region around them, and the file says which.
"""

import pathlib
import re
import sys

import pandas as pd

from studies import DATA_DIR

STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
    "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND",
    "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}  # fmt: skip
# The regions of the petroleum surveys, smallest first.
REGIONS = {
    "New England": ("PADD 1A", "CT ME MA NH RI VT"),
    "Central Atlantic": ("PADD 1B", "DE DC MD NJ NY PA"),
    "Lower Atlantic": ("PADD 1C", "FL GA NC SC VA WV"),
    "Midwest": ("PADD 2", "IL IN IA KS KY MI MN MO NE ND OH OK SD TN WI"),
    "Gulf Coast": ("PADD 3", "AL AR LA MS NM TX"),
    "Rocky Mountain": ("PADD 4", "CO ID MT UT WY"),
}
_THERMS_PER_THOUSAND_FT3 = 10.36
_WINTER_MONTHS = (11, 12, 1, 2, 3)


def read_series(path: pathlib.Path) -> pd.DataFrame:
    """Reads the prices by date. The columns are named by the area alone."""
    table = pd.read_excel(path, sheet_name="Data 1", skiprows=2, index_col=0)
    names = table.columns.str.replace(
        r"^Weekly |\s+(Weekly )?(No\. 2 Heating Oil|Propane|Price of Natural).*", "", regex=True
    )
    return table.set_axis(names.str.strip(), axis=1).apply(pd.to_numeric, errors="coerce")


def _find_price(prices: pd.Series, name: str, code: str) -> tuple[float, str]:
    """Finds the price in a state, or else in the smallest region that has one, and the name of that area."""
    if pd.notna(prices.get(name)):
        return prices[name], name
    for region, (label, codes) in REGIONS.items():
        columns = [column for column in prices.dropna().index if re.search(rf"{label}\b", column)]
        if code in codes.split() and columns:
            return prices[columns[0]], region
    return prices["U.S."], "United States"


def main() -> None:
    """Writes the table."""
    folder = pathlib.Path(sys.argv[1])
    oil, propane, gas = (read_series(folder / f"{name}.xls") for name in ("oil", "propane", "gas"))
    electricity = pd.read_excel(folder / "electricity.xlsx", skiprows=3, index_col=0).iloc[:, 0]
    electricity = pd.to_numeric(electricity, errors="coerce")
    # Summer bills are mostly fixed charges, so only the last full winter counts.
    last_march = max(date for date in gas.index if date.month == 3)
    winter = gas[(gas.index > last_march - pd.Timedelta(days=170)) & (gas.index <= last_march)]
    gas_prices = winter[winter.index.month.isin(_WINTER_MONTHS)].mean()

    rows = []
    for name, code in STATES.items():
        oil_price, oil_area = _find_price(oil.iloc[-1], name, code)
        propane_price, propane_area = _find_price(propane.iloc[-1], name, code)
        gas_price = gas_prices.get(name, float("nan")) / _THERMS_PER_THOUSAND_FT3
        rows.append(
            {
                "state": code,
                "electricity_kwh": round(electricity[name] / 100, 3),
                "oil_gallon": round(oil_price, 2),
                "oil_area": oil_area,
                "propane_gallon": round(propane_price, 2),
                "propane_area": propane_area,
                "gas_therm": round(gas_price if pd.notna(gas_price) else gas_prices["U.S."] / _THERMS_PER_THOUSAND_FT3, 2),
                "gas_area": name if pd.notna(gas_price) else "United States",
            }
        )  # fmt: skip
    notes = [
        "Average prices for homes, in dollars, from the Energy Information Administration.",
        f"electricity: {electricity.name}, all charges included. https://www.eia.gov/electricity/monthly/",
        f"oil: week of {oil.index[-1]:%Y-%m-%d}. https://www.eia.gov/petroleum/heatingoilpropane/",
        f"propane: week of {propane.index[-1]:%Y-%m-%d}. https://www.eia.gov/petroleum/heatingoilpropane/",
        f"gas: winter to {last_march:%Y-%m}, all charges included. https://www.eia.gov/dnav/ng/ng_pri_sum_dcu_nus_m.htm",
        "Created by studies/create_fuel_prices.py",
    ]
    path = DATA_DIR / "fuel_prices.csv"
    path.write_text("".join(f"# {note}\n" for note in notes) + pd.DataFrame(rows).to_csv(index=False))
    print(path.read_text())


if __name__ == "__main__":
    main()
