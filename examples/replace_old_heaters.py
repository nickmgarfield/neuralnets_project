"""Compares the cost and emissions of three heating systems in an old house from 2020 to 2035.

Usage: python examples/replace_old_heaters.py

In 2020, three ductless heat pumps ($16,000) and a wood stove ($4,000) replaced old kerosene and electric space heaters.
The program compares that choice with two alternatives:

- keeping the kerosene heaters, at no upfront cost
- installing a propane boiler, a common choice where there is no natural gas

Each winter through 2025-26 uses the actual energy prices in Maine. Later prices rise by a fixed percentage a year. The
program also repeats the calculation with only the prices known in 2020, to compare the forecast with what happened.

The house is the one in examples/renovate_old_house.py, as it is today.

Limitations:

- Every winter has the same weather.
- Maintenance, repairs, interest and rebates are left out.
- The electric grid stays as clean as it was in 2023.
"""

import numpy as np

import birches
from birches import EnergySource, HeatPumpSystemType, StoveType
from birches.common.units import BTU_PER_KWH

# Hours per year in each 5 F bin of outdoor temperature, by the center of the bin. Same as in
# examples/compare_heaters.py.
OUTDOOR_TEMPS_F = np.arange(-7.5, 60, 5)
HOURS = np.array([1, 21, 26, 89, 240, 452, 543, 413, 642, 773, 644, 507, 788, 752])
# Design load of the house at this outdoor temperature, from examples/renovate_old_house.py.
DESIGN_LOAD_BTU_PER_H, DESIGN_TEMP_F = 49_800, 5
ROOM_TEMP_F = 68
# ASSUMED: balance point. In warmer weather, heat from the sun, people and appliances is enough.
BALANCE_TEMP_F = 60

# Winters are named by the year they end in. The first with the new heating system is 2020-21.
FIRST_WINTER, LAST_KNOWN_WINTER, LAST_WINTER = 2021, 2026, 2035
# Average prices for homes in Maine from October to March, from the US Energy Information Administration. Electricity
# per kWh is revenue divided by sales in form EIA-861M (https://www.eia.gov/electricity/data/eia861m/). Heating oil and
# propane per gallon are from the weekly survey (https://www.eia.gov/petroleum/heatingoilpropane/).
WINTERS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
ELECTRICITY_PRICES = (0.173, 0.165, 0.195, 0.248, 0.268, 0.263, 0.294)
OIL_PRICES = (2.63, 2.18, 3.51, 4.60, 3.89, 3.43, 3.73)
PROPANE_PRICES = (2.47, 2.73, 3.34, 3.32, 3.13, 3.37, 3.29)
# ASSUMED: how much more kerosene costs than heating oil, per gallon. The state's survey had a difference of $0.42 in
# February 2014 and $1.00 in late 2026 (https://www.maine.gov/energy/heating-fuel-prices).
KEROSENE_PREMIUM = 0.80
# ASSUMED: price of a cord of split hardwood, delivered, rising evenly from 2020 to 2026.
WOOD_PRICES = tuple(np.linspace(250, 350, len(WINTERS)).round())
# ASSUMED: yearly price increase after the last known winter.
YEARLY_RISE = 0.02

FUELS = {fuel.source: fuel for fuel in (birches.KEROSENE, birches.PROPANE, birches.WOOD)}
# Installed costs. ASSUMED: the propane boiler, including its tank, piping and radiators.
INSTALL_COSTS = {"Heat pumps and wood stove": 16_000 + 4_000, "Kerosene heaters": 0, "Propane boiler": 15_000}

# ASSUMED: two kerosene heaters of this size with an efficiency of 87%. Electric space heaters met this fraction of the
# load, in rooms without a kerosene heater.
KEROSENE_HEATERS = birches.HeaterGroup(birches.Furnace(30_000, 0.87, fuel=birches.KEROSENE), 2)
SPACE_HEATER_SHARE = 0.15
# ASSUMED: size of the heat pumps. Electric space heaters cover any load above their capacity.
HEAT_PUMPS = birches.HeaterGroup(birches.HeatPump(22_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE), 3)
# ASSUMED: the stove runs during the coldest hours of the year, at this burn rate in lb of dry wood per hour.
STOVE = birches.WoodStove.from_type(StoveType.NONCATALYTIC)
CORDS_A_YEAR = 2
STOVE_BURN_RATE_LB_PER_H = 3
PROPANE_BOILER = birches.CondensingBoiler(85_000, fuel=birches.PROPANE)


def compute_load() -> np.ndarray:
    """Computes the heating load at each outdoor temperature.

    Returns:
        np.ndarray: Heating load in Btu/h at each of OUTDOOR_TEMPS_F.
    """
    return DESIGN_LOAD_BTU_PER_H * (BALANCE_TEMP_F - OUTDOOR_TEMPS_F) / (ROOM_TEMP_F - DESIGN_TEMP_F)


def _run(heater: birches.Heater, load: np.ndarray, hours: np.ndarray) -> tuple[float, float]:
    """Returns the fuel in Btu and the electricity in kWh that a heater uses over the given hours."""
    result = heater.run_at_load(load, outdoor_temp_f=OUTDOOR_TEMPS_F)
    # Electric space heaters cover any load above the heater's capacity.
    electricity_kw = result.power_kw + result.unmet_load_btu_per_h / BTU_PER_KWH
    return float(hours @ result.fuel_btu_per_h), float(hours @ electricity_kw)


def compute_yearly_use() -> dict[str, dict[EnergySource, float]]:
    """Computes the yearly energy use of each heating system.

    Returns:
        dict[str, dict[EnergySource, float]]: Energy use in kWh, gallons and cords, by heating system.
    """
    load = compute_load()
    kerosene_btu, electricity_kwh = _run(KEROSENE_HEATERS, (1 - SPACE_HEATER_SHARE) * load, HOURS)
    electricity_kwh += HOURS @ (SPACE_HEATER_SHARE * load) / BTU_PER_KWH
    old = {
        EnergySource.ELECTRICITY: electricity_kwh,
        EnergySource.KEROSENE: kerosene_btu / birches.KEROSENE.btu_per_unit,
    }

    # The stove burns its wood in the coldest hours, and the heat pumps cover the rest of the load.
    fire = STOVE.run_at_burn_rate(STOVE_BURN_RATE_LB_PER_H)
    fire_hours = CORDS_A_YEAR * birches.WOOD.btu_per_unit / float(fire.fuel_btu_per_h)
    hours_before = np.concatenate([[0], np.cumsum(HOURS)[:-1]])
    stove_hours = np.clip(fire_hours - hours_before, 0, HOURS)
    beside_stove = np.maximum(load - float(fire.heat_btu_per_h), 0)
    electricity_kwh = _run(HEAT_PUMPS, beside_stove, stove_hours)[1] + _run(HEAT_PUMPS, load, HOURS - stove_hours)[1]
    new = {EnergySource.ELECTRICITY: electricity_kwh, EnergySource.WOOD: float(CORDS_A_YEAR)}

    propane_btu, electricity_kwh = _run(PROPANE_BOILER, load, HOURS)
    boiler = {
        EnergySource.ELECTRICITY: electricity_kwh,
        EnergySource.PROPANE: propane_btu / birches.PROPANE.btu_per_unit,
    }
    return dict(zip(INSTALL_COSTS, (new, old, boiler), strict=True))


def list_prices(last_known_winter: int = LAST_KNOWN_WINTER) -> dict[EnergySource, np.ndarray]:
    """Lists the price of each energy source in every winter from FIRST_WINTER to LAST_WINTER.

    Args:
        last_known_winter (int): The last winter to use actual prices for. After it, prices rise by YEARLY_RISE a year.
            Pass 2020 to get the forecast someone would have made when the heating system was replaced.

    Returns:
        dict[EnergySource, np.ndarray]: Price per kWh, gallon or cord in each winter.

    Raises:
        ValueError: last_known_winter is not in WINTERS.
    """
    if last_known_winter not in WINTERS:
        raise ValueError(f"last_known_winter must be one of {WINTERS}, not {last_known_winter}.")
    known = {
        EnergySource.ELECTRICITY: np.array(ELECTRICITY_PRICES),
        EnergySource.KEROSENE: np.array(OIL_PRICES) + KEROSENE_PREMIUM,
        EnergySource.PROPANE: np.array(PROPANE_PRICES),
        EnergySource.WOOD: np.array(WOOD_PRICES),
    }
    winters = np.arange(FIRST_WINTER, LAST_WINTER + 1)
    last = WINTERS.index(last_known_winter)
    years_after = np.maximum(winters - last_known_winter, 0)
    return {
        source: prices[np.minimum(winters - WINTERS[0], last)] * (1 + YEARLY_RISE) ** years_after
        for source, prices in known.items()
    }


def compute_yearly_emissions(use: dict[EnergySource, float]) -> float:
    """Computes the emissions of a year of heating.

    Args:
        use (dict[EnergySource, float]): Yearly energy use in kWh, gallons and cords.

    Returns:
        float: Emissions in lb of CO2 equivalent.
    """
    emissions_lb = 0.0
    for source, amount in use.items():
        if source is EnergySource.ELECTRICITY:
            emissions_lb += float(birches.compute_emissions(source, 0.0, amount))
        else:
            emissions_lb += float(birches.compute_emissions(source, amount * FUELS[source].btu_per_unit))
    return emissions_lb


def replace_old_heaters(last_known_winter: int = LAST_KNOWN_WINTER) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Computes the cumulative cost and emissions of each heating system.

    Args:
        last_known_winter (int): The last winter to use actual prices for. See list_prices().

    Returns:
        dict[str, tuple[np.ndarray, np.ndarray]]: By heating system, the dollars spent (including installation) and the
        lb of CO2 equivalent emitted by the end of each winter from FIRST_WINTER to LAST_WINTER.
    """
    prices = list_prices(last_known_winter)
    winter_count = LAST_WINTER - FIRST_WINTER + 1
    totals = {}
    for name, use in compute_yearly_use().items():
        yearly_cost = sum(amount * prices[source] for source, amount in use.items())
        emissions_lb = compute_yearly_emissions(use) * np.arange(1, winter_count + 1)
        totals[name] = INSTALL_COSTS[name] + np.cumsum(yearly_cost), emissions_lb
    return totals


def main() -> None:
    """Prints the yearly energy use, the cost and emissions, and the payback of the new heating system."""
    use = compute_yearly_use()
    totals, expected = replace_old_heaters(), replace_old_heaters(WINTERS[0])
    today, end = LAST_KNOWN_WINTER - FIRST_WINTER, LAST_WINTER - FIRST_WINTER
    units = {EnergySource.ELECTRICITY: "kWh", EnergySource.WOOD: "cords"}
    print("Energy use per year:")
    for name, amounts in use.items():
        parts = [
            f"{amount:,.0f} {units.get(source, 'gallons of ' + source.value)}" for source, amount in amounts.items()
        ]
        print(f"{name:<27}{' and '.join(parts)}")
    print()
    print(f"{'':<27}{f'cost by {LAST_KNOWN_WINTER}':>14}{'(2020 forecast)':>17}", end="")
    print(f"{f'cost by {LAST_WINTER}':>15}{'CO2e/year':>12}")
    for name, (dollars, emissions_lb) in totals.items():
        print(
            f"{name:<27}{f'${round(dollars[today], -2):,.0f}':>14}{f'${round(expected[name][0][today], -2):,.0f}':>17}",
            end="",
        )
        print(f"{f'${round(dollars[end], -2):,.0f}':>15}{emissions_lb[0] / 2000:7.1f} tons")
    print()
    new, old = (totals[name][0] for name in ("Heat pumps and wood stove", "Kerosene heaters"))
    winters = np.arange(FIRST_WINTER, LAST_WINTER + 1)
    paid = winters[new < old]
    if not len(paid):
        print(f"Payback compared with the kerosene heaters: after {LAST_WINTER}")
    else:
        print(f"Payback compared with the kerosene heaters: winter of {paid[0] - 1}-{paid[0] % 100}")
    saved = round(old[end] - new[end], -2)
    saved_tons = (totals["Kerosene heaters"][1][end] - totals["Heat pumps and wood stove"][1][end]) / 2000
    print(f"Savings by {LAST_WINTER}: ${saved:,.0f} and {saved_tons:.0f} tons of CO2e")


if __name__ == "__main__":
    main()
