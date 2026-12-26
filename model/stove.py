"""Performance model of a wood stove.

The model follows the energy in the wood: some leaves unburned, some as water vapor, some as hot flue gas, and the rest
heats the room. The method, its accuracy and its limits are described in docs/wood-stove-model.md. Efficiencies use the
higher heating value of the wood.

Typical usage example:

  stove = WoodStove.from_type(StoveType.NONCATALYTIC)
  stove.run_at_burn_rate(dry_burn_rate_kg_h=1.5, wood_moisture=0.20)

  # A particular stove, from the test runs in its certification report.
  stove = WoodStove.from_certification(
      dry_burn_rates_kg_h=[0.82, 0.95, 3.79],
      air_fuel_ratios=[12.79, 12.63, 6.66],
      combustion_efficiencies=[0.960, 0.944, 0.938],
  )
"""

import dataclasses
import enum
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from model.units import BTU_PER_KJ, BTU_PER_KWH

WOOD_HEATING_VALUE_BTU_PER_KG = 19_800 * BTU_PER_KJ  # Higher heating value of dry wood, 8,510 Btu/lb.
WATER_FROM_HYDROGEN_KG_PER_KG = 0.54  # Burning the 6% of dry wood that is hydrogen.
_LATENT_HEAT_BTU_PER_KG = 2440 * BTU_PER_KJ
_DRY_FLUE_GAS_CAPACITY_BTU_PER_KG_K = 1.05 * BTU_PER_KJ
_WATER_VAPOR_CAPACITY_BTU_PER_KG_K = 1.9 * BTU_PER_KJ

# Heat transfer from fire to room, Btu/h per K = coefficient * (flue gas flow in g/s) ** exponent. Divide by 1.8 for
# Btu/h per F. One curve fits all stoves tested. This constant and those of the stove types come from
# `python -m model.validate_stove`.
CONDUCTANCE_COEFFICIENT = 21.26
CONDUCTANCE_EXPONENT = 0.476

# Burn rate over which the smoldering loss falls by a factor of e. The tests of a single type do not determine it well,
# so all types share it.
SMOLDER_BURN_RATE_KG_H = 1.0

DEFAULT_ROOM_TEMP_C = 21.0

# Heat radiated and convected by the outside of a stove.
_SURFACE_EMISSIVITY = 0.9
_STEFAN_BOLTZMANN_BTU_PER_H_PER_M2_K4 = 5.67e-11 * BTU_PER_KWH
# Natural convection from large surfaces, 1.5 * dT^(4/3) W/m2.
_CONVECTION_BTU_PER_H_PER_M2_K43 = 1.5e-3 * BTU_PER_KWH
_KELVIN = 273.15


class StoveType(enum.Enum):
    """How the stove burns its smoke."""

    CONVENTIONAL = "conventional"  # Airtight stove from before emission limits.
    NONCATALYTIC = "noncatalytic"
    CATALYTIC = "catalytic"
    OPEN_FIREPLACE = "open_fireplace"  # Fireplace stove burning with its doors open.


class StoveOperatingPoint(NamedTuple):
    """Performance at a steady burn rate. Losses are shares of the energy in the wood."""

    heat_btu_per_h: np.ndarray
    fuel_btu_per_h: np.ndarray
    efficiency: np.ndarray
    chemical_loss: np.ndarray
    latent_loss: np.ndarray
    sensible_loss: np.ndarray
    flue_temp_c: np.ndarray
    flue_flow_kg_h: np.ndarray


@dataclasses.dataclass(frozen=True)
class WoodStove:
    """A wood stove burning at a steady rate.

    Attributes:
        flue_leak_g_s: Flue gas flow that does not depend on the burn rate.
        flue_gas_kg_per_kg: Flue gas added per kg of dry wood.
        clean_chemical_loss: Unburned share of the wood's energy at a high burn rate.
        smolder_chemical_loss: Additional unburned share as the burn rate approaches zero.
    """

    flue_leak_g_s: float
    flue_gas_kg_per_kg: float
    clean_chemical_loss: float
    smolder_chemical_loss: float

    @classmethod
    def from_type(cls, stove_type: StoveType) -> "WoodStove":
        """Creates a typical stove of the given type."""
        return cls(*STOVE_CONSTANTS[stove_type])

    @classmethod
    def from_certification(
        cls,
        dry_burn_rates_kg_h: Sequence[float],
        air_fuel_ratios: Sequence[float],
        combustion_efficiencies: Sequence[float],
    ) -> "WoodStove":
        """Creates a stove from its certification report, which US manufacturers must publish.

        Args:
            dry_burn_rates_kg_h: Burn rate of each test run. At least two must differ.
            air_fuel_ratios: Mass of air per mass of dry wood in each run.
            combustion_efficiencies: Combustion efficiency of each run, on the higher heating value.

        Returns:
            A stove whose airflow is a straight line through the runs and whose chemical loss is their average.
        """
        burn_rates = np.asarray(dry_burn_rates_kg_h, dtype=float)
        flue_gas_kg_per_kg = np.asarray(air_fuel_ratios, dtype=float) + 1  # The wood itself becomes gas.
        slope, leak = np.polyfit(burn_rates, flue_gas_kg_per_kg * burn_rates / 3.6, 1)
        chemical_loss = 1 - float(np.mean(combustion_efficiencies))
        return cls(float(leak), float(slope) * 3.6, chemical_loss, 0.0)

    def run_at_burn_rate(
        self, dry_burn_rate_kg_h, wood_moisture: float = 0.18, room_temp_c: float = DEFAULT_ROOM_TEMP_C
    ) -> StoveOperatingPoint:
        """Computes performance at a steady burn rate.

        Args:
            dry_burn_rate_kg_h: Wood burned per hour, without its water. Must be positive.
            wood_moisture: Share of the wood's total weight that is water.
            room_temp_c: Room temperature.

        Returns:
            Performance averaged over a load of wood.
        """
        burn_rate = np.asarray(dry_burn_rate_kg_h, dtype=float)
        if np.any(burn_rate <= 0):
            raise ValueError("dry_burn_rate_kg_h must be positive.")
        if not 0 <= wood_moisture < 1:
            raise ValueError("wood_moisture must be at least 0 and below 1.")
        chemical_loss = self.clean_chemical_loss + self.smolder_chemical_loss * np.exp(
            -burn_rate / SMOLDER_BURN_RATE_KG_H
        )
        latent_loss = compute_latent_loss(wood_moisture)
        flue_flow_g_s = self.flue_leak_g_s + self.flue_gas_kg_per_kg * burn_rate / 3.6
        flue_capacity_btu_per_h_per_k = compute_flue_capacity(burn_rate, flue_flow_g_s, wood_moisture)

        # The stove acts as a heat exchanger between the flue gas and a room at constant temperature.
        transfer_units = compute_conductance(flue_flow_g_s) / flue_capacity_btu_per_h_per_k
        sensible_heat = 1 - chemical_loss - latent_loss
        sensible_loss = sensible_heat * np.exp(-transfer_units)
        efficiency = sensible_heat - sensible_loss
        fuel_btu_per_h = burn_rate * WOOD_HEATING_VALUE_BTU_PER_KG
        return StoveOperatingPoint(
            heat_btu_per_h=efficiency * fuel_btu_per_h,
            fuel_btu_per_h=fuel_btu_per_h,
            efficiency=efficiency,
            chemical_loss=chemical_loss,
            latent_loss=np.broadcast_to(latent_loss, burn_rate.shape),
            sensible_loss=sensible_loss,
            flue_temp_c=room_temp_c + sensible_loss * fuel_btu_per_h / flue_capacity_btu_per_h_per_k,
            flue_flow_kg_h=flue_flow_g_s * 3.6,
        )


# Constants of WoodStove by type, in the order of its attributes.
STOVE_CONSTANTS = {
    StoveType.CONVENTIONAL: (2.45, 4.71, 0.119, 0.311),
    StoveType.NONCATALYTIC: (0.0, 12.33, 0.037, 0.402),
    StoveType.CATALYTIC: (2.39, 4.10, 0.058, 0.0),
    StoveType.OPEN_FIREPLACE: (29.17, 6.65, 0.090, 0.0),
}

# Efficiency measured in occupied homes over that of this model at the same burn rate, from four conventional and five
# certified (noncatalytic and catalytic) stoves. See `python -m model.validate_stove`.
CONVENTIONAL_HOME_FACTOR = 0.84
CERTIFIED_HOME_FACTOR = 0.91


def compute_latent_loss(wood_moisture) -> np.ndarray:
    """Computes the share of the wood's energy that leaves as water vapor."""
    water_kg_per_kg = WATER_FROM_HYDROGEN_KG_PER_KG + np.divide(wood_moisture, 1 - np.asarray(wood_moisture))
    return water_kg_per_kg * _LATENT_HEAT_BTU_PER_KG / WOOD_HEATING_VALUE_BTU_PER_KG


def compute_flue_capacity(dry_burn_rate_kg_h, flue_flow_g_s, wood_moisture) -> np.ndarray:
    """Computes the heat capacity flow of the flue gas and its water vapor, in Btu/h per K."""
    water_kg_per_kg = WATER_FROM_HYDROGEN_KG_PER_KG + np.divide(wood_moisture, 1 - np.asarray(wood_moisture))
    return (
        flue_flow_g_s * 3.6 * _DRY_FLUE_GAS_CAPACITY_BTU_PER_KG_K
        + dry_burn_rate_kg_h * water_kg_per_kg * _WATER_VAPOR_CAPACITY_BTU_PER_KG_K
    )


def compute_conductance(flue_flow_g_s) -> np.ndarray:
    """Computes the heat transfer from the fire to the room per degree, in Btu/h per K."""
    return CONDUCTANCE_COEFFICIENT * np.power(flue_flow_g_s, CONDUCTANCE_EXPONENT)


def compute_surface_heat_flux(surface_temp_c, room_temp_c=DEFAULT_ROOM_TEMP_C) -> np.ndarray:
    """Computes the heat that a hot surface gives a room, by radiation and natural convection.

    Args:
        surface_temp_c: Average surface temperature.
        room_temp_c: Room temperature.

    Returns:
        Heat per area, in Btu/h per m2.
    """
    surface_k = np.asarray(surface_temp_c, dtype=float) + _KELVIN
    room_k = np.asarray(room_temp_c, dtype=float) + _KELVIN
    radiation = _SURFACE_EMISSIVITY * _STEFAN_BOLTZMANN_BTU_PER_H_PER_M2_K4 * (surface_k**4 - room_k**4)
    return radiation + _CONVECTION_BTU_PER_H_PER_M2_K43 * np.maximum(surface_k - room_k, 0.0) ** (4 / 3)
