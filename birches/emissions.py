"""Greenhouse gas emissions from heating.

Emissions cover the CO2, methane and nitrous oxide from burning fuel and from generating electricity, added up as pounds
of CO2 equivalent over 100 years. They leave out upstream emissions, such as gas leaks and oil refining. See
docs/emissions-model.md.

Typical usage example:

  point = OilBoiler(100_000).run_at_load(load_btu_per_h=25_000, outdoor_temp_f=20)
  lb_per_h = compute_emissions(EnergySource.OIL, point.fuel_btu_per_h, point.power_kw)

Scientists disagree on how to count the CO2 from burning wood. WoodCarbon has the three published methods.
"""

import enum
from typing import NamedTuple

import numpy as np

from birches.common.arrays import Numbers
from birches.common.checks import check_not_negative
from birches.common.units import BTU_PER_MMBTU, LB_PER_KG
from birches.heater import EnergySource

_G_PER_KG = 1000

# 100-year global warming potentials from the IPCC Fifth Assessment Report, as used in the EPA Emission Factors Hub
# (2025), https://www.epa.gov/system/files/documents/2025-01/ghg-emission-factors-hub-2025.pdf.
_METHANE_WARMING = 28
_NITROUS_OXIDE_WARMING = 265


class _FuelGases(NamedTuple):
    """Emissions per million Btu of fuel, based on its higher heating value."""

    carbon_dioxide_kg: float
    methane_g: float
    nitrous_oxide_g: float


# CO2 is from Table 1 of the Emission Factors Hub. Methane and nitrous oxide are the residential values in Table A-66 of
# the Inventory of US Greenhouse Gas Emissions and Sinks 1990-2022, Annex 3,
# https://www.epa.gov/system/files/documents/2024-04/us-ghg-inventory-2024-annex-3-additional-source-or-sink-categories-part-a.pdf,
# in g per GJ of lower heating value. They are converted the way that report does it: 1.0551 GJ per million Btu, and a
# lower heating value of 0.95 times the higher one for oil, kerosene and propane, and 0.90 times for gas and wood.
_FUEL_GASES = {
    EnergySource.OIL: _FuelGases(73.96, methane_g=10.0, nitrous_oxide_g=0.60),
    EnergySource.KEROSENE: _FuelGases(75.20, methane_g=10.0, nitrous_oxide_g=0.60),
    EnergySource.PROPANE: _FuelGases(62.87, methane_g=10.0, nitrous_oxide_g=0.60),
    EnergySource.NATURAL_GAS: _FuelGases(53.06, methane_g=4.75, nitrous_oxide_g=0.095),
    EnergySource.WOOD: _FuelGases(93.80, methane_g=285.0, nitrous_oxide_g=3.8),
}

# Emissions per kWh used in New England, from Table 6 of the Emission Factors Hub (eGRID2023) plus its 4.2% for line
# losses. Use the average for a yearly carbon footprint. Use the marginal rate to estimate what using one more or one
# less kWh changes this year.
NEW_ENGLAND_GRID_LB_PER_KWH = 0.565
NEW_ENGLAND_MARGINAL_GRID_LB_PER_KWH = 0.928

# 100-year warming from wood CO2 relative to fossil CO2, by the number of years the forest takes to grow back. Cherubini
# et al. (2011), https://doi.org/10.1111/j.1757-1707.2011.01102.x.
_REGROWTH_YEARS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
_REGROWTH_WARMING = (0.00, 0.04, 0.08, 0.12, 0.16, 0.21, 0.25, 0.30, 0.34, 0.39, 0.43)

# Massachusetts stands are commonly harvested at 70 years. Manomet Center for Conservation Sciences (2010), Biomass
# Sustainability and Carbon Policy Study.
TYPICAL_REGROWTH_YEARS = 70


class WoodCarbon(enum.Enum):
    """Methods of counting the CO2 from burning wood. All of them count the methane and nitrous oxide in full.

    Attributes:
        NEUTRAL: Counts none of it, as the IPCC guidelines (2006) do for national inventories, which count the lost
            forest instead.
        REGROWTH: Counts the fraction that warms the climate before the forest grows back. Cherubini et al. (2011).
        STACK: Counts all of it, like a fossil fuel. Searchinger et al. (2009), https://doi.org/10.1126/science.1178797,
            argue for this unless the wood is known to be additional growth.
    """

    NEUTRAL = "neutral"
    REGROWTH = "regrowth"
    STACK = "stack"


def compute_wood_carbon_share(wood_carbon: WoodCarbon, regrowth_years: float = TYPICAL_REGROWTH_YEARS) -> float:
    """Computes the fraction of wood CO2 that a counting method includes.

    Args:
        wood_carbon (WoodCarbon): Counting method.
        regrowth_years (float): Years the forest takes to grow back, from 1 to 100. Used only by WoodCarbon.REGROWTH.

    Returns:
        float: Fraction of the CO2 to count, from 0 to 1.

    Raises:
        ValueError: regrowth_years is not between 1 and 100.
    """
    if not _REGROWTH_YEARS[0] <= regrowth_years <= _REGROWTH_YEARS[-1]:
        raise ValueError("regrowth_years must be between 1 and 100.")
    return {
        WoodCarbon.NEUTRAL: 0.0,
        WoodCarbon.REGROWTH: float(np.interp(regrowth_years, _REGROWTH_YEARS, _REGROWTH_WARMING)),
        WoodCarbon.STACK: 1.0,
    }[wood_carbon]


def compute_emissions(
    energy_source: EnergySource,
    fuel_btu: Numbers,
    electricity_kwh: Numbers = 0.0,
    *,
    grid_lb_per_kwh: float = NEW_ENGLAND_GRID_LB_PER_KWH,
    wood_carbon: WoodCarbon = WoodCarbon.REGROWTH,
    regrowth_years: float = TYPICAL_REGROWTH_YEARS,
) -> np.ndarray:
    """Computes the greenhouse gas emissions of a heater, in pounds of CO2 equivalent.

    Args:
        energy_source (EnergySource): What the heater runs on.
        fuel_btu (float | np.ndarray): Energy in the fuel burned, based on its higher heating value. 0 for electric
            heat.
        electricity_kwh (float | np.ndarray): Electricity used, including pumps and fans.
        grid_lb_per_kwh (float): Emissions of the electric grid per kWh used. The default is the New England average.
        wood_carbon (WoodCarbon): How to count the CO2 from burning wood.
        regrowth_years (float): Years the forest takes to grow back. Used only by WoodCarbon.REGROWTH.

    Returns:
        np.ndarray: Emissions in lb of CO2 equivalent. If you pass Btu/h and kW, the result is in lb per hour.

    Raises:
        ValueError: An energy amount is below zero, or fuel_btu is given for an electric heater.

    Example:
        >>> round(float(compute_emissions(EnergySource.OIL, fuel_btu=1_000_000)))
        164
    """
    fuel_btu, electricity_kwh = np.asarray(fuel_btu, dtype=float), np.asarray(electricity_kwh, dtype=float)
    if np.any(fuel_btu < 0) or np.any(electricity_kwh < 0):
        raise ValueError("fuel_btu and electricity_kwh must not be negative.")
    check_not_negative(grid_lb_per_kwh=grid_lb_per_kwh)
    from_electricity = electricity_kwh * grid_lb_per_kwh
    if energy_source is EnergySource.ELECTRICITY:
        if np.any(fuel_btu > 0):
            raise ValueError("fuel_btu must be 0 for an electric heater.")
        return fuel_btu + from_electricity
    gases = _FUEL_GASES[energy_source]
    is_wood = energy_source is EnergySource.WOOD
    carbon_share = compute_wood_carbon_share(wood_carbon, regrowth_years) if is_wood else 1.0
    other_gases_kg = (gases.methane_g * _METHANE_WARMING + gases.nitrous_oxide_g * _NITROUS_OXIDE_WARMING) / _G_PER_KG
    lb_per_mmbtu = (gases.carbon_dioxide_kg * carbon_share + other_gases_kg) * LB_PER_KG
    return fuel_btu / BTU_PER_MMBTU * lb_per_mmbtu + from_electricity
