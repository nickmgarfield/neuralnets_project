"""Heating fuels, and the heat they lose up the flue.

The flue loss of a gaseous fuel follows from the temperature and oxygen content of its flue gas. It includes the latent
heat of water vapor, because US efficiency ratings are based on the higher heating value of the fuel. See
docs/duct-propane-model.md.

Typical usage example:

  efficiency = 1 - compute_flue_loss(PROPANE, flue_temp_f=350, oxygen_fraction=0.08)
  gallons = 2_000_000 / OIL.btu_per_unit
"""

import dataclasses

import numpy as np

from birches.common import psychrometrics
from birches.common.arrays import Numbers
from birches.common.checks import check_positive
from birches.common.units import ATMOSPHERE_PSI
from birches.heater import RATING_ROOM_TEMP_F, EnergySource

# Average molar heat capacities between room and flue temperature, and latent heat of water at 77 F, in Btu per lb-mol.
# From the NIST Chemistry WebBook, https://webbook.nist.gov/chemistry/.
_CARBON_DIOXIDE_CAPACITY = 9.79
_WATER_VAPOR_CAPACITY = 8.19
_NITROGEN_CAPACITY = 7.05
_OXYGEN_CAPACITY = 7.28
_WATER_LATENT_HEAT = 18_917

# Mol of nitrogen and argon per mol of oxygen in air.
_NITROGEN_PER_OXYGEN = 3.773
# ASSUMED: relative humidity of the combustion air in winter.
_ROOM_HUMIDITY = 0.35


@dataclasses.dataclass(frozen=True)
class GasComposition:
    """Chemical composition of a gaseous fuel, which determines its flue loss.

    Attributes:
        carbon: Carbon atoms per molecule.
        hydrogen: Hydrogen atoms per molecule.
        heating_value_btu_per_lb_mol: Higher heating value.
    """

    carbon: float
    hydrogen: float
    heating_value_btu_per_lb_mol: float

    def __post_init__(self) -> None:
        check_positive(
            carbon=self.carbon, hydrogen=self.hydrogen, heating_value_btu_per_lb_mol=self.heating_value_btu_per_lb_mol
        )


@dataclasses.dataclass(frozen=True)
class Fuel:
    """A heating fuel and its energy content.

    The library defines OIL, KEROSENE, PROPANE, NATURAL_GAS and WOOD.

    Attributes:
        source: Energy source, for computing emissions.
        unit: Unit it is sold in, such as "gallon".
        btu_per_unit: Higher heating value per unit.
        gas: Chemical composition, needed only to compute the flue loss of a gaseous fuel.
    """

    source: EnergySource
    unit: str
    btu_per_unit: float
    gas: GasComposition | None = None

    def __post_init__(self) -> None:
        check_positive(btu_per_unit=self.btu_per_unit)


# Energy per gallon and per therm from https://www.eia.gov/energyexplained/units-and-calculators/. Heats of combustion
# from the NIST Chemistry WebBook.
OIL = Fuel(EnergySource.OIL, "gallon", 138_500)
KEROSENE = Fuel(EnergySource.KEROSENE, "gallon", 135_000)
PROPANE = Fuel(EnergySource.PROPANE, "gallon", 91_452, GasComposition(3.0, 8.0, heating_value_btu_per_lb_mol=954_100))
# Mostly methane, with a little ethane.
NATURAL_GAS = Fuel(
    EnergySource.NATURAL_GAS, "therm", 100_000, GasComposition(1.03, 4.02, heating_value_btu_per_lb_mol=390_400)
)
# Mixed hardwood, as state energy offices count it.
WOOD = Fuel(EnergySource.WOOD, "cord", 22_000_000)


def _get_composition(fuel: Fuel) -> GasComposition:
    if fuel.gas is None:
        raise ValueError(
            f"The flue loss can only be computed for gaseous fuels such as propane, not for {fuel.source.value}."
        )
    return fuel.gas


def _compute_flue_moles(
    gas: GasComposition, oxygen_fraction: Numbers, room_temp_f: Numbers, room_humidity: Numbers
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Computes the mol of oxygen, nitrogen, water from combustion and water from humid air, per mol of fuel."""
    oxygen_fraction = np.asarray(oxygen_fraction, dtype=float)
    if np.any(oxygen_fraction < 0) or np.any(oxygen_fraction >= 0.2):
        raise ValueError("oxygen_fraction must be at least 0 and below 0.2.")
    oxygen_needed = gas.carbon + gas.hydrogen / 4
    oxygen_left = (
        oxygen_fraction
        * (gas.carbon + _NITROGEN_PER_OXYGEN * oxygen_needed)
        / (1 - oxygen_fraction * (1 + _NITROGEN_PER_OXYGEN))
    )
    oxygen_supplied = oxygen_needed + oxygen_left
    vapor_fraction = (
        np.asarray(room_humidity) * psychrometrics.compute_saturation_pressure(room_temp_f) / ATMOSPHERE_PSI
    )
    air_water = vapor_fraction * (1 + _NITROGEN_PER_OXYGEN) * oxygen_supplied
    return oxygen_left, _NITROGEN_PER_OXYGEN * oxygen_supplied, gas.hydrogen / 2, air_water


def compute_dew_point(
    fuel: Fuel,
    oxygen_fraction: Numbers,
    room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    room_humidity: Numbers = _ROOM_HUMIDITY,
) -> np.ndarray:
    """Computes the dew point of the flue gas, below which its water vapor condenses.

    Args:
        fuel (Fuel): PROPANE, NATURAL_GAS or another gaseous fuel.
        oxygen_fraction (float | np.ndarray): Oxygen in the dry flue gas, by volume.
        room_temp_f (float | np.ndarray): Temperature of the combustion air.
        room_humidity (float | np.ndarray): Relative humidity of the combustion air, as a fraction.

    Returns:
        np.ndarray: Dew point in F.

    Raises:
        ValueError: The fuel has no gas composition, or the oxygen fraction is below zero or as high as in air.
    """
    gas = _get_composition(fuel)
    oxygen, nitrogen, fuel_water, air_water = _compute_flue_moles(gas, oxygen_fraction, room_temp_f, room_humidity)
    water = fuel_water + air_water
    vapor_share = water / (water + gas.carbon + oxygen + nitrogen)
    return psychrometrics.compute_dew_point(ATMOSPHERE_PSI * vapor_share)


def compute_flue_loss(
    fuel: Fuel,
    flue_temp_f: Numbers,
    oxygen_fraction: Numbers,
    room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    room_humidity: Numbers = _ROOM_HUMIDITY,
) -> np.ndarray:
    """Computes the flue loss: the fraction of the fuel's energy that leaves with the flue gas.

    Args:
        fuel (Fuel): PROPANE, NATURAL_GAS or another gaseous fuel.
        flue_temp_f (float | np.ndarray): Temperature of the flue gas leaving the heat exchanger.
        oxygen_fraction (float | np.ndarray): Oxygen in the dry flue gas, by volume. A service technician measures this.
        room_temp_f (float | np.ndarray): Temperature of the combustion air.
        room_humidity (float | np.ndarray): Relative humidity of the combustion air, as a fraction.

    Returns:
        np.ndarray: Flue loss as a fraction of the higher heating value. Flue gas below its dew point is treated as
        saturated, with the excess water condensed.

    Raises:
        ValueError: The fuel has no gas composition, or the oxygen fraction is below zero or as high as in air.

    Example:
        >>> round(float(compute_flue_loss(PROPANE, flue_temp_f=350, oxygen_fraction=0.08)), 2)
        0.17
    """
    flue_temp_f = np.asarray(flue_temp_f, dtype=float)
    gas = _get_composition(fuel)
    oxygen, nitrogen, fuel_water, air_water = _compute_flue_moles(gas, oxygen_fraction, room_temp_f, room_humidity)
    dry_gas = gas.carbon + oxygen + nitrogen
    # Above 195 F the flue gas is always far from saturated.
    saturation_psi = psychrometrics.compute_saturation_pressure(np.minimum(flue_temp_f, 195.0))
    vapor = np.minimum(fuel_water + air_water, dry_gas * saturation_psi / (ATMOSPHERE_PSI - saturation_psi))
    capacity = (
        gas.carbon * _CARBON_DIOXIDE_CAPACITY
        + oxygen * _OXYGEN_CAPACITY
        + nitrogen * _NITROGEN_CAPACITY
        + vapor * _WATER_VAPOR_CAPACITY
    )
    heat_btu_per_lb_mol = capacity * (flue_temp_f - room_temp_f) + (vapor - air_water) * _WATER_LATENT_HEAT
    return heat_btu_per_lb_mol / gas.heating_value_btu_per_lb_mol
