"""Compares the yearly energy cost and emissions of seven ways to heat a house.

Usage: python examples/compare_heaters.py

The heating systems are ductless and central heat pumps, an oil boiler, natural gas and propane boilers, a wood stove
and electric baseboards. The house is an average one in Maine. To compare them in another house, change the constants at
the top of the file.

Costs cover energy only, not equipment, installation or maintenance. Electricity is counted at the average emissions of
the New England grid.
"""

import numpy as np

import birches
from birches import EnergySource, HeatPumpSystemType, StoveType
from birches.common.units import BTU_PER_KWH

# Hours per year in each 5 F bin of outdoor temperature, by the center of the bin. Counted from
# data/augusta_weather.csv, recorded at the Augusta, Maine airport from July 2024 to June 2025. Warmer hours need no
# heating.
OUTDOOR_TEMPS_F = np.arange(-7.5, 60, 5)
HOURS = np.array([1, 21, 26, 89, 240, 452, 543, 413, 642, 773, 644, 507, 788, 752])

# Heating load at this outdoor temperature. Average of homes in a study of heat pumps in Maine,
# https://www.efficiencymaine.com/docs/Efficiency_Maine_Whole_Home_Heat_Pump_Study_2026.pdf
DESIGN_LOAD_BTU_PER_H, DESIGN_TEMP_F = 25_700, 5
# ASSUMED: balance point. In warmer weather, heat from the sun, people and appliances is enough.
BALANCE_TEMP_F = 60

# Price per kWh, gallon, therm or cord. Averages for homes in Maine from the US Energy Information Administration: oil
# and propane in the week of December 21, 2026 (https://www.eia.gov/petroleum/heatingoilpropane/), electricity from
# January to October 2026 (https://www.eia.gov/electricity/monthly/), and natural gas through the winter ending March
# 2026 (https://www.eia.gov/dnav/ng/ng_pri_sum_dcu_nus_m.htm).
# ASSUMED: the price of wood.
PRICES = {
    EnergySource.ELECTRICITY: 0.303,
    EnergySource.OIL: 4.71,
    EnergySource.PROPANE: 3.61,
    EnergySource.NATURAL_GAS: 1.69,
    EnergySource.WOOD: 350,
}
FUELS = {fuel.source: fuel for fuel in (birches.OIL, birches.PROPANE, birches.NATURAL_GAS, birches.WOOD)}

# ASSUMED: equipment sizes, about what an installer would choose for this house.
HEATERS = {
    "Ductless heat pumps": birches.HeaterGroup(birches.HeatPump(22_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE), 2),
    "Central heat pump": birches.HeatPump(41_000, HeatPumpSystemType.DUCTED),
    "Natural gas boiler": birches.CondensingBoiler(60_000, fuel=birches.NATURAL_GAS),
    "Propane boiler": birches.CondensingBoiler(60_000, fuel=birches.PROPANE),
    "Oil boiler": birches.OilBoiler(85_000),
    "Electric baseboards": birches.ElectricHeater(60_000),
}
# ASSUMED: typical burn rate of the stove, in lb of dry wood per hour.
STOVE_BURN_RATE_LB_PER_H = 3


def compute_load() -> np.ndarray:
    """Computes the heating load at each outdoor temperature.

    Returns:
        np.ndarray: Heating load in Btu/h at each of OUTDOOR_TEMPS_F.
    """
    return DESIGN_LOAD_BTU_PER_H * (BALANCE_TEMP_F - OUTDOOR_TEMPS_F) / (BALANCE_TEMP_F - DESIGN_TEMP_F)


def compute_bill(source: EnergySource, fuel_btu: float, electricity_kwh: float) -> tuple[float, float]:
    """Computes the cost and emissions of a year's energy use.

    Args:
        source (EnergySource): What the heater runs on.
        fuel_btu (float): Fuel used.
        electricity_kwh (float): Electricity used, including pumps and fans.

    Returns:
        tuple[float, float]: Cost in dollars, and emissions in lb of CO2 equivalent.
    """
    dollars = electricity_kwh * PRICES[EnergySource.ELECTRICITY]
    if source in FUELS:
        dollars += fuel_btu / FUELS[source].btu_per_unit * PRICES[source]
    return dollars, float(birches.compute_emissions(source, fuel_btu, electricity_kwh))


def compare_heaters() -> dict[str, tuple[float, float]]:
    """Computes the yearly energy cost and emissions of every heating system.

    Returns:
        dict[str, tuple[float, float]]: Cost in dollars and emissions in lb of CO2 equivalent, by heating system.
    """
    load = compute_load()
    bills = {}
    for name, heater in HEATERS.items():
        result = heater.run_at_load(load, outdoor_temp_f=OUTDOOR_TEMPS_F)
        # Electric baseboards cover any load above the heater's capacity.
        electricity_kw = result.power_kw + result.unmet_load_btu_per_h / BTU_PER_KWH
        bills[name] = compute_bill(heater.energy_source, HOURS @ result.fuel_btu_per_h, HOURS @ electricity_kw)
    # A stove runs at a burn rate and not at a load, so compute the wood from its efficiency.
    stove = birches.WoodStove.from_type(StoveType.NONCATALYTIC)
    efficiency = float(stove.run_at_burn_rate(STOVE_BURN_RATE_LB_PER_H).efficiency)
    bills["Wood stove"] = compute_bill(EnergySource.WOOD, HOURS @ load / efficiency, 0.0)
    return bills


def main() -> None:
    """Prints the cost and emissions of each heating system, cheapest first."""
    print(f"Heating load: {HOURS @ compute_load() / 1e6:.0f} million Btu a year")
    print()
    print(f"{'':<22}{'energy cost':>12}{'lb of CO2e':>13}")
    for name, (dollars, emissions_lb) in sorted(compare_heaters().items(), key=lambda item: item[1]):
        print(f"{name:<22}{f'${dollars:,.0f}':>12}{emissions_lb:13,.0f}")


if __name__ == "__main__":
    main()
