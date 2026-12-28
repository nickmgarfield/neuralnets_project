"""Creates data/grid_regions.csv and data/grid_emissions.csv, the greenhouse gases behind a kWh in each region.

Usage: python -m studies.create_grid_data path/to/folder

The folder holds two workbooks:

  cambium.xlsx  https://data.nlr.gov/system/files/289/1744314776-Cambium24_Workbook.xlsx
  egrid.xlsx    https://www.epa.gov/system/files/documents/2025-06/summary_tables_rev2.xlsx

A new heat pump runs for 15 years, and a grid builds power plants for a load that stays. The long-run marginal rate of
Cambium counts exactly those, so it answers "what does my choice change?". The average rate of eGRID answers "what do
the plants that run today emit?". The table has both.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

from studies import DATA_DIR

_LB_PER_KG = 2.20462
# Global warming potentials over 100 years, sixth assessment of the IPCC, as in Cambium.
_CH4, _N2O = 29.8, 273
_FIRST_YEAR, _LIFE_YEARS, _DISCOUNT_RATE = 2027, 15, 0.03
_SCENARIOS = 8
_FUELS = ("coal", "oil", "gas", "other_fossil", "nuclear", "hydro", "biomass", "wind", "solar", "geothermal", "other")


def _compute_marginal(row: pd.Series) -> np.ndarray:
    """Averages the rate over the life of a heat pump, for every scenario, in lb of CO2e per kWh."""
    # Six blocks (CO2, CH4 and N2O, when burning and before) of eight scenarios of six years.
    values = row.to_numpy(float)[14:302].reshape(6, _SCENARIOS, 6)
    kg_per_mwh = values[0] + values[3] + ((values[1] + values[4]) * _CH4 + (values[2] + values[5]) * _N2O) / 1000
    years = np.arange(_FIRST_YEAR, _FIRST_YEAR + _LIFE_YEARS)
    weights = (1 + _DISCOUNT_RATE) ** -(years - _FIRST_YEAR)
    by_year = np.array([np.interp(years, np.arange(2025, 2051, 5), scenario) for scenario in kg_per_mwh])
    return by_year @ weights / weights.sum() * _LB_PER_KG / 1000


def main() -> None:
    """Writes both tables."""
    folder = pathlib.Path(sys.argv[1])
    counties = pd.read_excel(folder / "cambium.xlsx", sheet_name="County Mapping", usecols="A:G")
    counties["county"] = counties["State FIPS"] * 1000 + counties["County FIPS"]
    counties = counties.rename(columns={"Cambium GEA": "region"}).sort_values("county")
    annual = pd.read_excel(folder / "cambium.xlsx", sheet_name="Data - Annual", skiprows=4, index_col=1)
    annual = annual[annual.index.isin(counties["region"])]
    annual = annual[~annual.index.duplicated()]

    rates = pd.read_excel(folder / "egrid.xlsx", sheet_name="Table 3", skiprows=4, header=None, index_col=1)
    mix = pd.read_excel(folder / "egrid.xlsx", sheet_name="Table 4", skiprows=3, header=None, index_col=1)
    is_state = mix.index.astype(str).str.fullmatch("[A-Z]{2}") & ~mix.index.isin(["US", "PR"])
    states = mix.loc[is_state, list(range(2, 15))].astype(float)
    generation = states[3]
    # eGRID has rates by state, but power crosses their borders. So states that share a region share a rate.
    region_of = counties.groupby("State Abbr")["region"].agg(lambda regions: regions.mode()[0])
    region_of = pd.concat([region_of, pd.Series({"AK": "Alaska", "HI": "Hawaii"})])

    rows = []
    for region in [*annual.index, "Alaska", "Hawaii"]:
        members = [state for state in states.index if region_of.get(state) == region]
        # A region without a state of its own takes the states that have counties in it.
        members = members or sorted(set(counties.loc[counties["region"] == region, "State Abbr"]) & set(states.index))
        weights = generation[members] / generation[members].sum()
        average = float(weights @ rates.loc[members, 5].astype(float)) / 1000
        shares = weights @ states.loc[members, list(range(4, 15))].to_numpy()
        marginal = _compute_marginal(annual.loc[region]) if region in annual.index else np.full(_SCENARIOS, np.nan)
        rows.append(
            {
                "region": region,
                "marginal": round(marginal[0], 3),
                "marginal_low": round(marginal.min(), 3),
                "marginal_high": round(marginal.max(), 3),
                "average": round(average, 3),
                "average_states": " ".join(members),
                **{fuel: round(share, 3) for fuel, share in zip(_FUELS, shares, strict=True)},
            }
        )
    notes = [
        "Greenhouse gases behind a kWh used at home, in lb of CO2e, and where the power comes from, as shares.",
        f"marginal: change caused by a load that stays from {_FIRST_YEAR} for {_LIFE_YEARS} years, with fuel supply. "
        "The low and high are the extremes of 8 scenarios. Cambium 2024, https://data.nlr.gov/submissions/289",
        "average: smokestacks of all power plants in 2023, in the states listed. eGRID2023, https://www.epa.gov/egrid",
        "Created by studies/create_grid_data.py",
    ]
    text = "".join(f"# {note}\n" for note in notes) + pd.DataFrame(rows).to_csv(index=False)
    (DATA_DIR / "grid_emissions.csv").write_text(text)
    counties[["county", "region"]].to_csv(DATA_DIR / "grid_regions.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
