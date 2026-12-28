"""Compares the cost, the greenhouse gases and the resilience of ways to heat a house.

Usage: python -m comparison.compare "address" [--year 1900] [--stories 2]

The web page of homescan shows the same comparison, with prices that can be changed.
"""

import argparse
import io
from typing import NamedTuple

import numpy as np
import pandas as pd

from comparison import carbon, installation, resilience
from comparison.demand import Demand, compute_demands, convert_typical_year
from comparison.systems import SYSTEMS
from model.building import Building
from studies import DATA_DIR

# The survey has no price for wood. This is a usual one for a cord of seasoned hardwood in New England.
_WOOD_CORD = 350.0
FUELS = ("electricity_kwh", "gas_therm", "oil_gallon", "propane_gallon", "wood_cord")
RANGE = ("low", "middle", "high")


class LocalPrices(NamedTuple):
    """Average prices for homes in a state.

    Attributes:
        dollars: Price of each unit of the bill, by the names in FUELS.
        areas: The larger region that a price comes from, where the state itself is not surveyed.
        notes: Origin and date of the prices.
    """

    dollars: dict[str, float]
    areas: dict[str, str]
    notes: list[str]


def load_state_codes() -> list[str]:
    """Loads the two letters of every state with prices."""
    return list(pd.read_csv(DATA_DIR / "fuel_prices.csv", comment="#")["state"])


def load_prices(state: str) -> LocalPrices:
    """Loads the average prices of a state, given its two letters."""
    text = (DATA_DIR / "fuel_prices.csv").read_text()
    notes = [line[2:] for line in text.splitlines() if line.startswith("#")]
    table = pd.read_csv(io.StringIO(text), comment="#", index_col="state")
    if state not in table.index:
        raise ValueError(f"There are no prices for {state}.")
    row = table.loc[state]
    areas = {
        fuel: row[area]
        for fuel, area in (("oil_gallon", "oil_area"), ("propane_gallon", "propane_area"), ("gas_therm", "gas_area"))
        if row[area] in ("United States", "New England", "Central Atlantic", "Lower Atlantic", "Midwest", "Gulf Coast", "Rocky Mountain")
    }  # fmt: skip
    dollars = {fuel: float(row[fuel]) for fuel in FUELS if fuel in row} | {"wood_cord": _WOOD_CORD}
    return LocalPrices(dollars, areas, notes)


def compute_cost(amounts: dict[str, float], dollars: dict[str, float]) -> float:
    """Computes the cost of energy in dollars."""
    return sum(amount * dollars[fuel] for fuel, amount in amounts.items())


def describe_systems(demands: dict[str, Demand], state: str) -> list[dict]:
    """Describes the equipment of each system and what it would use in a year.

    Args:
        demands: Heat needed by the house if it loses little, a middling amount or much, by the names in RANGE.
        state: Two letters.
    """
    by_day = demands["middle"].heat_btu_per_h.reshape(-1, 24).sum(axis=1)
    midwinter_share = np.sort(by_day)[-30:].sum() / max(by_day.sum(), 1.0)
    described = []
    for system in SYSTEMS:
        uses = {name: system.run(demand, 50) for name, demand in demands.items()}
        use = uses["middle"]
        entry = {
            "key": system.key,
            "name": system.name,
            "size": use.size,
            "backup_share": use.backup_share,
            "amounts": {name: use.amounts for name, use in uses.items()},
            "installation": installation.estimate(system.key, use.quantity, use.pieces, state)._asdict(),
            "refrigerant_lb": carbon.compute_refrigerant(use.refrigerant_tons),
            "cold_night_kw": use.cold_night_kw,
            "stored_days": resilience.compute_stored_days(use.amounts, midwinter_share),
        }
        if system.has_spread:
            entry["good_install"] = system.run(demands["middle"], 75).amounts
            entry["poor_install"] = system.run(demands["middle"], 25).amounts
        described.append(entry)
    return described


def compare(
    buildings: dict[str, Building],
    typical_year: pd.DataFrame,
    latitude: float,
    longitude: float,
    state: str,
    county: str = "",
):
    """Compares all systems for one house.

    Args:
        buildings: Likely versions of the house that lose little, a middling amount or much heat, by the names in RANGE.
        typical_year: Weather file of ResStock for the county.
        latitude: Latitude in degrees.
        longitude: Longitude in degrees.
        state: Two letters.
        county: Five-digit federal code.

    Returns:
        A dictionary that can be written as JSON, for the web page.
    """
    weather = convert_typical_year(typical_year, latitude, longitude)
    demands = dict(zip(buildings, compute_demands(list(buildings.values()), weather, latitude, longitude), strict=True))
    prices = load_prices(state)
    factors = carbon.load_factors(county, state)
    hours = resilience.compute_hours_of_safety(buildings["middle"], weather, latitude, longitude)
    return {
        "state": state,
        "heat_btu": {name: demand.total_btu for name, demand in demands.items()},
        "design_temp_f": demands["middle"].design_temp_f,
        "design_heat_btu_per_h": demands["middle"].design_heat_btu_per_h,
        "average_winter_temp_f": float(np.mean(weather["temp"][weather.index.month.isin((12, 1, 2))])),
        "systems": describe_systems(demands, state),
        "prices": prices._asdict(),
        "carbon": factors._asdict(),
        "shocks": resilience.load_shocks(state)._asdict(),
        "hours_of_safety": {str(limit): count for limit, count in hours.items()},
        "generator_kw": resilience.GENERATOR_KW,
        "source_variety": resilience.compute_variety(factors.sources),
    }


def main() -> None:
    """Prints the comparison for an address."""
    from homescan import scan  # Only this program needs to look up addresses.

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address")
    parser.add_argument("--year", type=int, help="year built")
    options = parser.parse_args()
    result = scan.scan(options.address, Building(zones=(), year_built=options.year))["heating"]
    if result is None:
        raise SystemExit("There is no weather file for this county.")
    dollars = result["prices"]["dollars"]
    heat = result["heat_btu"]
    print(
        f"Heat needed in a year: {heat['middle'] / 1e6:.0f} million Btu ({heat['low'] / 1e6:.0f} to {heat['high'] / 1e6:.0f})"
    )
    rows = [
        (
            entry["name"],
            *(compute_cost(entry["amounts"][name], dollars) for name in ("middle", "low", "high")),
            entry["installation"]["middle"],
            (compute_cost(entry["amounts"]["middle"], result["carbon"]["fuels"]) + entry["refrigerant_lb"]) / 2000,
        )
        for entry in result["systems"]
    ]
    for name, middle, low, high, installed, tons in sorted(rows, key=lambda row: row[1]):
        print(
            f"{name:22} ${middle:6,.0f} a year (${low:,.0f} to ${high:,.0f})   ${installed:7,.0f} to install   {tons:4.1f} tons CO2e"
        )


if __name__ == "__main__":
    main()
