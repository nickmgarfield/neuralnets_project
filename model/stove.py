"""Performance model of a wood stove.

The model follows the energy in the wood: some leaves unburned, some as water vapor, some as hot flue gas, and the rest
heats the room. The method, its accuracy and its limits are described in docs/wood-stove-model.md. Efficiencies use the
higher heating value of the wood.

Typical usage example:

  stove = WoodStove.from_type(StoveType.NONCATALYTIC)
  stove.run_at_burn_rate(dry_burn_rate_kg_h=1.5, wood_moisture=0.20)

  # Match the efficiency on a stove's label.
  rated_stove = stove.match_rating(rated_efficiency=0.77)

  # An evening of four loads, each 3 kg of wood including its water.
  body = StoveBody(mass_kg=177.0, surface_area_m2=1.4)
  fire = simulate_fire(rated_stove, body, load_masses_kg=[3.0] * 4, load_interval_h=1.5)
"""

import dataclasses
import enum
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

WOOD_HEATING_VALUE_KWH_PER_KG = 5.5  # Higher heating value of dry wood, 19.8 MJ/kg (8,540 Btu/lb).
WATER_FROM_HYDROGEN_KG_PER_KG = 0.54  # Burning the 6% of dry wood that is hydrogen.
_LATENT_HEAT_KWH_PER_KG = 2.44 / 3.6
_DRY_FLUE_GAS_CAPACITY_KWH_PER_KG_K = 1.05 / 3600
_WATER_VAPOR_CAPACITY_KWH_PER_KG_K = 1.9 / 3600

# Heat transfer from fire to room, W/K = coefficient * (flue gas flow in g/s) ** exponent. One curve fits all stoves
# tested. This constant and those of the stove types come from `python -m model.validate_stove`.
CONDUCTANCE_COEFFICIENT = 6.23
CONDUCTANCE_EXPONENT = 0.476

# Burn rate over which the smoldering loss falls by a factor of e. The tests of a single type do not determine it well,
# so all types share it.
SMOLDER_BURN_RATE_KG_H = 1.0

DEFAULT_ROOM_TEMP_C = 21.0

# Heat radiated and convected by the outside of a stove.
_SURFACE_EMISSIVITY = 0.9
_STEFAN_BOLTZMANN_KW_PER_M2_K4 = 5.67e-11
_CONVECTION_KW_PER_M2_K43 = 1.5e-3  # Natural convection from large surfaces, 1.5 * dT^(4/3) W/m2.
_KELVIN = 273.15

_CAST_IRON_CAPACITY_KWH_PER_KG_K = 0.46 / 3600
# Share of a load still unburned = (1 - elapsed share of the burn) ** exponent.
BURN_SHAPE_EXPONENT = 2.8
_STEPS_PER_HOUR = 60


class StoveType(enum.Enum):
    """How the stove burns its smoke."""

    CONVENTIONAL = "conventional"  # Airtight stove from before emission limits.
    NONCATALYTIC = "noncatalytic"
    CATALYTIC = "catalytic"
    OPEN_FIREPLACE = "open_fireplace"  # Fireplace stove burning with its doors open.


class StoveOperatingPoint(NamedTuple):
    """Performance at a steady burn rate. Losses are shares of the energy in the wood."""

    heat_kw: np.ndarray
    fuel_kw: np.ndarray
    efficiency: np.ndarray
    chemical_loss: np.ndarray
    latent_loss: np.ndarray
    sensible_loss: np.ndarray
    flue_temp_c: np.ndarray
    flue_flow_kg_h: np.ndarray


class Fire(NamedTuple):
    """Course of a fire, from lighting until the stove has cooled."""

    time_h: np.ndarray
    heat_kw: np.ndarray
    surface_temp_c: np.ndarray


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

    def match_rating(self, rated_efficiency: float, rated_burn_rates_kg_h: Sequence[float] = (1.0, 3.0)) -> "WoodStove":
        """Scales the chemical loss so that the average efficiency equals a rating.

        Args:
            rated_efficiency: Efficiency on the label, on the higher heating value.
            rated_burn_rates_kg_h: Dry burn rates that the rating averages.

        Returns:
            The adjusted stove.

        Raises:
            ValueError: The stove could not reach the rating even with complete combustion.
        """
        points = self.run_at_burn_rate(np.asarray(rated_burn_rates_kg_h, dtype=float))
        # Efficiency falls in proportion to the chemical loss, so the scale follows from two averages.
        transfer_efficiency = points.efficiency / (1 - points.chemical_loss - points.latent_loss)
        clean_efficiency = np.mean((1 - points.latent_loss) * transfer_efficiency)
        scale = (clean_efficiency - rated_efficiency) / np.mean(points.chemical_loss * transfer_efficiency)
        if scale < 0:
            raise ValueError("The rating exceeds the efficiency of complete combustion.")
        return dataclasses.replace(
            self,
            clean_chemical_loss=self.clean_chemical_loss * scale,
            smolder_chemical_loss=self.smolder_chemical_loss * scale,
        )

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
        flue_capacity_kw_per_k = compute_flue_capacity(burn_rate, flue_flow_g_s, wood_moisture)

        # The stove acts as a heat exchanger between the flue gas and a room at constant temperature.
        transfer_units = compute_conductance(flue_flow_g_s) / flue_capacity_kw_per_k
        sensible_heat = 1 - chemical_loss - latent_loss
        sensible_loss = sensible_heat * np.exp(-transfer_units)
        efficiency = sensible_heat - sensible_loss
        fuel_kw = burn_rate * WOOD_HEATING_VALUE_KWH_PER_KG
        return StoveOperatingPoint(
            heat_kw=efficiency * fuel_kw,
            fuel_kw=fuel_kw,
            efficiency=efficiency,
            chemical_loss=chemical_loss,
            latent_loss=np.broadcast_to(latent_loss, burn_rate.shape),
            sensible_loss=sensible_loss,
            flue_temp_c=room_temp_c + sensible_loss * fuel_kw / flue_capacity_kw_per_k,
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
    return water_kg_per_kg * _LATENT_HEAT_KWH_PER_KG / WOOD_HEATING_VALUE_KWH_PER_KG


def compute_flue_capacity(dry_burn_rate_kg_h, flue_flow_g_s, wood_moisture) -> np.ndarray:
    """Computes the heat capacity flow of the flue gas and its water vapor, in kW/K."""
    water_kg_per_kg = WATER_FROM_HYDROGEN_KG_PER_KG + np.divide(wood_moisture, 1 - np.asarray(wood_moisture))
    return (
        flue_flow_g_s * 3.6 * _DRY_FLUE_GAS_CAPACITY_KWH_PER_KG_K
        + dry_burn_rate_kg_h * water_kg_per_kg * _WATER_VAPOR_CAPACITY_KWH_PER_KG_K
    )


def compute_conductance(flue_flow_g_s) -> np.ndarray:
    """Computes the heat transfer from the fire to the room per degree, in kW/K."""
    return CONDUCTANCE_COEFFICIENT * np.power(flue_flow_g_s, CONDUCTANCE_EXPONENT) / 1000


def compute_surface_heat_flux(surface_temp_c, room_temp_c=DEFAULT_ROOM_TEMP_C) -> np.ndarray:
    """Computes the heat that a hot surface gives a room, by radiation and natural convection.

    Args:
        surface_temp_c: Average surface temperature.
        room_temp_c: Room temperature.

    Returns:
        Heat per area, in kW/m2.
    """
    surface_k = np.asarray(surface_temp_c, dtype=float) + _KELVIN
    room_k = np.asarray(room_temp_c, dtype=float) + _KELVIN
    radiation = _SURFACE_EMISSIVITY * _STEFAN_BOLTZMANN_KW_PER_M2_K4 * (surface_k**4 - room_k**4)
    return radiation + _CONVECTION_KW_PER_M2_K43 * np.maximum(surface_k - room_k, 0.0) ** (4 / 3)


@dataclasses.dataclass(frozen=True)
class StoveBody:
    """The parts of a stove that store and release heat.

    Attributes:
        mass_kg: Weight of the stove.
        surface_area_m2: Hot outside area, without shielded faces.
    """

    mass_kg: float
    surface_area_m2: float


def simulate_fire(
    stove: WoodStove,
    body: StoveBody,
    load_masses_kg: Sequence[float],
    load_interval_h: float,
    wood_moisture: float = 0.18,
    room_temp_c: float = DEFAULT_ROOM_TEMP_C,
    cooling_h: float = 6.0,
) -> Fire:
    """Simulates a fire that is fed at regular intervals from a cold start.

    Each load burns out in one interval, fastest at first. Its heat warms the stove, which warms the room.

    Args:
        stove: The stove.
        body: Its mass and surface.
        load_masses_kg: Weight of each load, including the water in it.
        load_interval_h: Time between loads.
        wood_moisture: Share of the wood's total weight that is water.
        room_temp_c: Room temperature.
        cooling_h: Time to simulate after the last load has burned out.

    Returns:
        The course of the fire at one-minute steps.
    """
    steps_per_load = round(load_interval_h * _STEPS_PER_HOUR)
    remaining = (1 - np.arange(steps_per_load + 1) / steps_per_load) ** BURN_SHAPE_EXPONENT
    burned_per_step = -np.diff(remaining)
    fire_heat_kwh = [np.zeros(0)]
    for load_mass_kg in load_masses_kg:
        dry_mass_kg = load_mass_kg * (1 - wood_moisture)
        point = stove.run_at_burn_rate(dry_mass_kg / load_interval_h, wood_moisture, room_temp_c)
        fire_heat_kwh.append(point.heat_kw * load_interval_h * burned_per_step)
    fire_heat_kwh = np.concatenate([*fire_heat_kwh, np.zeros(round(cooling_h * _STEPS_PER_HOUR))])

    capacity_kwh_per_k = body.mass_kg * _CAST_IRON_CAPACITY_KWH_PER_KG_K
    surface_temp_c = np.empty(len(fire_heat_kwh) + 1)
    surface_temp_c[0] = room_temp_c
    heat_kw = np.empty(len(fire_heat_kwh))
    for step, heat_in_kwh in enumerate(fire_heat_kwh):
        heat_kw[step] = compute_surface_heat_flux(surface_temp_c[step], room_temp_c) * body.surface_area_m2
        stored_kwh = heat_in_kwh - heat_kw[step] / _STEPS_PER_HOUR
        surface_temp_c[step + 1] = surface_temp_c[step] + stored_kwh / capacity_kwh_per_k
    return Fire(np.arange(len(heat_kw)) / _STEPS_PER_HOUR, heat_kw, surface_temp_c[1:])
