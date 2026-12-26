"""Heat lost up the flue when a gaseous fuel burns, from the temperature and oxygen content of the flue gas.

The heat of the water vapor in the flue gas is included, because efficiencies here use the higher heating value of the
fuel, as US ratings do. The method and its accuracy are described in docs/ducts-and-propane.md.

Typical usage example:

  efficiency = 1 - compute_flue_loss(PROPANE, flue_temp_c=180.0, oxygen_fraction=0.08)
"""

import dataclasses

import numpy as np

# Average heat capacities between room and flue temperature, and latent heat of water at 25 C, in kJ per mol
# as in the source. Only their ratio to the heating value of the fuel matters.
# From the NIST Chemistry WebBook, https://webbook.nist.gov/chemistry/.
_CARBON_DIOXIDE_CAPACITY = 0.0410
_WATER_VAPOR_CAPACITY = 0.0343
_NITROGEN_CAPACITY = 0.0295
_OXYGEN_CAPACITY = 0.0305
_WATER_LATENT_HEAT = 44.0

# Nitrogen and argon per mol of oxygen in air.
_NITROGEN_PER_OXYGEN = 3.773
_ATMOSPHERE_KPA = 101.325


@dataclasses.dataclass(frozen=True)
class Fuel:
    """A gaseous fuel.

    Attributes:
        carbon: Carbon atoms per molecule.
        hydrogen: Hydrogen atoms per molecule.
        heating_value_kj_per_mol: Higher heating value.
    """

    carbon: float
    hydrogen: float
    heating_value_kj_per_mol: float


# Heat of combustion from the NIST Chemistry WebBook.
PROPANE = Fuel(carbon=3.0, hydrogen=8.0, heating_value_kj_per_mol=2219.2)
# Mostly methane, with a little ethane.
NATURAL_GAS = Fuel(carbon=1.03, hydrogen=4.02, heating_value_kj_per_mol=908.0)

# Propane contains 91,452 Btu per US gallon (https://www.eia.gov/energyexplained/units-and-calculators/).
BTU_PER_GALLON_PROPANE = 91_452


def _compute_saturation_pressure(temp_c) -> np.ndarray:
    """Computes the vapor pressure of water in kPa with the Magnus formula."""
    temp_c = np.asarray(temp_c, dtype=float)
    return 0.61094 * np.exp(17.625 * temp_c / (temp_c + 243.04))


def _compute_flue_moles(fuel: Fuel, oxygen_fraction, room_temp_c, room_humidity) -> tuple:
    """Computes oxygen, nitrogen, water from combustion and water from the air, in mol per mol of fuel."""
    oxygen_fraction = np.asarray(oxygen_fraction, dtype=float)
    oxygen_needed = fuel.carbon + fuel.hydrogen / 4
    oxygen_left = (
        oxygen_fraction
        * (fuel.carbon + _NITROGEN_PER_OXYGEN * oxygen_needed)
        / (1 - oxygen_fraction * (1 + _NITROGEN_PER_OXYGEN))
    )
    oxygen_supplied = oxygen_needed + oxygen_left
    vapor_fraction = room_humidity * _compute_saturation_pressure(room_temp_c) / _ATMOSPHERE_KPA
    air_water = vapor_fraction * (1 + _NITROGEN_PER_OXYGEN) * oxygen_supplied
    return oxygen_left, _NITROGEN_PER_OXYGEN * oxygen_supplied, fuel.hydrogen / 2, air_water


def compute_dew_point(fuel: Fuel, oxygen_fraction, room_temp_c=21.0, room_humidity=0.35) -> np.ndarray:
    """Computes the temperature in C below which water condenses from the flue gas.

    Args:
        fuel: The fuel burned.
        oxygen_fraction: Oxygen in the dry flue gas, by volume.
        room_temp_c: Temperature of the air supplied to the burner.
        room_humidity: Relative humidity of that air, as a fraction.
    """
    oxygen, nitrogen, fuel_water, air_water = _compute_flue_moles(fuel, oxygen_fraction, room_temp_c, room_humidity)
    water = fuel_water + air_water
    pressure_kpa = _ATMOSPHERE_KPA * water / (water + fuel.carbon + oxygen + nitrogen)
    exponent = np.log(pressure_kpa / 0.61094)
    return 243.04 * exponent / (17.625 - exponent)


def compute_flue_loss(fuel: Fuel, flue_temp_c, oxygen_fraction, room_temp_c=21.0, room_humidity=0.35) -> np.ndarray:
    """Computes the fraction of the fuel's energy that leaves with the flue gas.

    Gas below its dew point is assumed to be saturated, with the rest of its water condensed.

    Args:
        fuel: The fuel burned.
        flue_temp_c: Temperature of the gas as it leaves the heat exchanger.
        oxygen_fraction: Oxygen in the dry flue gas, by volume. Service technicians measure this.
        room_temp_c: Temperature of the air supplied to the burner.
        room_humidity: Relative humidity of that air, as a fraction.

    Raises:
        ValueError: The oxygen fraction is negative or not below that of air.
    """
    if np.any(np.asarray(oxygen_fraction) < 0) or np.any(np.asarray(oxygen_fraction) >= 0.2):
        raise ValueError("oxygen_fraction must be at least 0 and below 0.2.")
    flue_temp_c = np.asarray(flue_temp_c, dtype=float)
    oxygen, nitrogen, fuel_water, air_water = _compute_flue_moles(fuel, oxygen_fraction, room_temp_c, room_humidity)
    dry_gas = fuel.carbon + oxygen + nitrogen
    # Above 90 C the gas is always far from saturated.
    saturation_kpa = _compute_saturation_pressure(np.minimum(flue_temp_c, 90.0))
    vapor = np.minimum(fuel_water + air_water, dry_gas * saturation_kpa / (_ATMOSPHERE_KPA - saturation_kpa))
    capacity = (
        fuel.carbon * _CARBON_DIOXIDE_CAPACITY
        + oxygen * _OXYGEN_CAPACITY
        + nitrogen * _NITROGEN_CAPACITY
        + vapor * _WATER_VAPOR_CAPACITY
    )
    heat_kj = capacity * (flue_temp_c - room_temp_c) + (vapor - air_water) * _WATER_LATENT_HEAT
    return heat_kj / fuel.heating_value_kj_per_mol
