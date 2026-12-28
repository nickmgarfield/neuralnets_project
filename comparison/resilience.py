"""How well each way to heat a house stands up to a power outage, a jump in prices and a shortage.

No published index rates home heating for all three, so this one is new. It follows usual practice for composite
indicators: few parts, each with a physical meaning, scaled to 0 to 100, weighed equally, shown side by side with the
total, and tested for other weights. The web page does the scaling, in static/resilience.js, because the prices can be
changed there. This module supplies what is measured:

  Outage    Hours that the house stays above 50 F and 40 F when the heat fails in the coldest spell of a typical year, as
            in "Hours of Safety in Cold Weather" by RMI, 2020 (https://rmi.org/resources/hours-of-safety-in-cold-weather/).
            Power that each system draws on a very cold night, to compare with a generator.
  Prices    The largest jump of each fuel since 2000 in this state.
  Shortage  Days of heat stored at the house in midwinter, or the variety of sources behind the grid.
"""

import io
from typing import NamedTuple

import numpy as np
import pandas as pd

from model import house
from model.building import Building
from model.parallel import run_all
from studies import DATA_DIR

# Portable generator of Barnhart and Sheikh, "Resilience, Emissions and Costs of Various Residential Space Heating
# Technologies", ACEEE 2022. https://www.aceee.org/wp-content/uploads/2026/10/resilience-emissions-and-costs-of-various-residential.pdf
GENERATOR_KW = 4.5
SAFE_TEMPS_F = (50, 40)
_LONGEST_HOURS = 168
_COLD_SPELL_HOURS = 72
_WARM_UP_HOURS = 24 * 10

# ASSUMED: full tanks of usual size, which hold 80% to 90% of their name. Wood is stacked for the whole winter.
_FULL_TANKS = {"oil_gallon": 240.0, "propane_gallon": 2 * 120 * 0.8}
_ALL_WINTER_DAYS = 180.0

_SHOCK_COLUMNS = {
    "electricity_kwh": "electricity_rise",
    "gas_therm": "gas_rise",
    "oil_gallon": "oil_rise",
    "propane_gallon": "propane_rise",
}


class Shocks(NamedTuple):
    """What homes in a state have been through.

    Attributes:
        outage_hours: Hours without power in an average year.
        worst_outage_hours: Hours without power in the worst year.
        worst_outage_year: That year.
        rises: Largest rise of the price of each unit on the bill from one year to the next, as a share.
        rise_years: The year that each rise led to.
        notes: Origin of the numbers.
    """

    outage_hours: float
    worst_outage_hours: float
    worst_outage_year: int
    rises: dict[str, float]
    rise_years: dict[str, int]
    notes: list[str]


def load_shocks(state: str) -> Shocks:
    """Loads the shocks of a state, given its two letters."""
    text = (DATA_DIR / "shocks.csv").read_text()
    row = pd.read_csv(io.StringIO(text), comment="#", index_col="state").loc[state]
    rises = {fuel: float(row[column]) for fuel, column in _SHOCK_COLUMNS.items()}
    # ASSUMED: nobody records the price of firewood, so it rises as much as the median of the others.
    rises["wood_cord"] = float(np.median(list(rises.values())))
    return Shocks(
        outage_hours=float(row["outage_hours"]),
        worst_outage_hours=float(row["worst_outage_hours"]),
        worst_outage_year=int(row["worst_outage_year"]),
        rises=rises,
        rise_years={fuel: int(row[f"{column}_year"]) for fuel, column in _SHOCK_COLUMNS.items()},
        notes=[line[2:] for line in text.splitlines() if line.startswith("#")],
    )


def _find_coldest_spell(temps_f: np.ndarray) -> int:
    """Finds the first hour of the coldest three days that have warm-up before them and enough weather after them."""
    totals = np.convolve(temps_f, np.ones(_COLD_SPELL_HOURS), "valid")
    first, last = _WARM_UP_HOURS, len(temps_f) - _LONGEST_HOURS - 1
    return first + int(np.argmin(totals[first : last + 1]))


def _simulate_outage(zone, air_changes_at_50_pa: float, site: house.Site, warm_up_hours: int) -> list[float]:
    simulation = house.ZoneSimulation(zone, air_changes_at_50_pa, site)
    for _ in range(warm_up_hours):
        simulation.step()
    temps_f = [simulation.room_temp_f]
    while temps_f[-1] >= min(SAFE_TEMPS_F) and len(temps_f) <= _LONGEST_HOURS:
        simulation.step(heat_btu_per_h=0.0)
        temps_f.append(simulation.room_temp_f)
    return temps_f


def compute_hours_of_safety(
    building: Building, weather: pd.DataFrame, latitude: float, longitude: float
) -> dict[int, int]:
    """Simulates an outage in the coldest spell of a typical year.

    Nobody is home and nothing runs, so the house gets no heat but the sun's. The largest zone counts, because that is
    where people would stay.

    Returns:
        Hours until the rooms are colder than each of the temperatures in SAFE_TEMPS_F, 168 at most.
    """
    start = _find_coldest_spell(weather["temp"].to_numpy())
    spell = weather.iloc[start - _WARM_UP_HOURS : start + _LONGEST_HOURS + 1]
    site = house.create_site(spell, latitude, longitude)
    zone = max(building.zones, key=lambda zone: zone.floor_area_ft2)
    ((temps_f),) = run_all(_simulate_outage, [(zone, building.compute_air_changes(zone), site, _WARM_UP_HOURS)])
    return {
        limit: next((hour for hour, temp_f in enumerate(temps_f) if temp_f < limit), _LONGEST_HOURS)
        for limit in SAFE_TEMPS_F
    }


def compute_stored_days(amounts: dict[str, float], midwinter_share: float) -> float:
    """Computes how many midwinter days of heat are stored at the house.

    Args:
        amounts: Energy that the system uses in a year, in the units on the bill.
        midwinter_share: Share of the year's heat that is needed in the coldest 30 days.
    """
    if "wood_cord" in amounts:
        return _ALL_WINTER_DAYS
    for fuel, tank in _FULL_TANKS.items():
        if amounts.get(fuel, 0) > 0:
            return min(_ALL_WINTER_DAYS, tank / (amounts[fuel] * midwinter_share / 30))
    return 0.0


def compute_variety(sources: dict[str, float]) -> float:
    """Computes the chance that two kWh come from different sources: 0 for a single one. Also known as Simpson's index."""
    return 1 - sum(share**2 for share in sources.values())
