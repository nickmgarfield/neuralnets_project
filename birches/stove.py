"""Wood stoves.

The model tracks where the energy in the wood goes: some leaves unburned, some as water vapor, some as hot flue gas, and
the rest heats the room. See docs/wood-stove-model.md.

Typical usage example:

  stove = WoodStove.from_type(StoveType.NONCATALYTIC)
  stove.run_at_burn_rate(dry_burn_rate_lb_per_h=3.0, wood_moisture=0.20)

  # A specific stove, from the test runs in its certification report.
  stove = WoodStove.from_certification(
      dry_burn_rates_lb_per_h=[1.8, 2.1, 8.4],
      air_fuel_ratios=[12.79, 12.63, 6.66],
      combustion_efficiencies=[0.960, 0.944, 0.938],
  )

Stoves in homes are less efficient than in laboratory tests, and the field factor corrects for this. Efficiencies are
based on the higher heating value of the wood.

You set a burn rate, not a heating load, so stoves don't follow the Heater interface.
"""

import dataclasses
import enum
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy import optimize

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_finite, check_not_negative, check_positive, check_share
from birches.common.units import FAHRENHEIT_TO_RANKINE
from birches.heater import RATING_ROOM_TEMP_F, EnergySource

WOOD_HEATING_VALUE_BTU_PER_LB = 8_510  # Higher heating value of dry wood.
WATER_FROM_HYDROGEN_LB_PER_LB = 0.54  # Dry wood is 6% hydrogen.
_LATENT_HEAT_BTU_PER_LB = 1_049
_DRY_FLUE_GAS_CAPACITY_BTU_PER_LB_F = 0.251
_WATER_VAPOR_CAPACITY_BTU_PER_LB_F = 0.454

# Heat transfer from the fire to the room, in Btu/h per F = coefficient * (flue gas flow in lb/h) ** exponent. One curve
# fits every stove tested. These constants and those of the stove types come from `python -m studies.validate_stove`.
CONDUCTANCE_COEFFICIENT = 4.409
CONDUCTANCE_EXPONENT = 0.476

# The smoldering loss falls by a factor of e over this burn rate. All stove types share the value, because there are too
# few tests of any one type to fit it separately.
SMOLDER_BURN_RATE_LB_PER_H = 2.2

# Radiation and convection from the outside of a stove.
_SURFACE_EMISSIVITY = 0.9
_STEFAN_BOLTZMANN_BTU_PER_H_PER_FT2_R4 = 1.714e-9
# Natural convection from large surfaces, in Btu/h per ft2 = coefficient * (temperature difference in F) ** (4/3).
_CONVECTION_COEFFICIENT = 0.217


class StoveType(enum.Enum):
    """Types of wood stove, by how they burn off their smoke."""

    CONVENTIONAL = "conventional"  # Airtight, from before emission limits.
    NONCATALYTIC = "noncatalytic"
    CATALYTIC = "catalytic"
    OPEN_FIREPLACE = "open_fireplace"  # Stove with its doors open.


class StoveOperatingPoint(NamedTuple):
    """Heat output and losses of a wood stove at a steady burn rate. Losses are fractions of the energy in the wood.

    The losses are those of a laboratory test. With a field factor below 1, the efficiency and the losses add up to less
    than 1, because field tests measured the lower efficiency but not where the rest of the heat went.

    Attributes:
        heat_btu_per_h: Heat delivered to the room.
        fuel_btu_per_h: Energy in the wood burned, based on its higher heating value.
        chemical_loss: Energy lost as unburned smoke and gases.
        latent_loss: Energy lost as water vapor, both from moisture in the wood and from combustion.
        sensible_loss: Energy lost as hot flue gas.
        flue_temp_f: Temperature of the gas entering the flue.
        flue_flow_lb_per_h: Flow of dry flue gas.
    """

    heat_btu_per_h: np.ndarray
    fuel_btu_per_h: np.ndarray
    chemical_loss: np.ndarray
    latent_loss: np.ndarray
    sensible_loss: np.ndarray
    flue_temp_f: np.ndarray
    flue_flow_lb_per_h: np.ndarray

    @property
    def efficiency(self) -> np.ndarray:
        """Heat delivered to the room divided by the energy in the wood."""
        return np.asarray(self.heat_btu_per_h / self.fuel_btu_per_h)


# Field factors: efficiency measured in occupied homes divided by laboratory efficiency at the same burn rate. From four
# conventional and five certified (noncatalytic and catalytic) stoves. See `python -m studies.validate_stove`.
CONVENTIONAL_FIELD_FACTOR = 0.84
CERTIFIED_FIELD_FACTOR = 0.91
# ASSUMED: same as a conventional stove. No fireplaces were measured in homes.
_FIREPLACE_FIELD_FACTOR = CONVENTIONAL_FIELD_FACTOR


@dataclasses.dataclass(frozen=True)
class WoodStove:
    """A wood stove. Create one with from_type() or from_certification().

    Attributes:
        flue_leak_lb_per_h: Flue gas flow that stays the same at any burn rate.
        flue_gas_lb_per_lb: Additional flue gas per pound of dry wood burned.
        clean_chemical_loss: Chemical loss at a high burn rate, as a fraction of the energy in the wood.
        smolder_chemical_loss: Additional chemical loss as the burn rate approaches zero.
        field_factor: Efficiency in the home divided by laboratory efficiency, at the same burn rate. 1 gives laboratory
            performance.

    Example:
        >>> stove = WoodStove.from_type(StoveType.NONCATALYTIC)
        >>> round(float(stove.run_at_burn_rate(4, wood_moisture=0.2).efficiency), 2)
        0.63
    """

    flue_leak_lb_per_h: float
    flue_gas_lb_per_lb: float
    clean_chemical_loss: float
    smolder_chemical_loss: float
    field_factor: float

    def __post_init__(self) -> None:
        check_positive(field_factor=self.field_factor)
        check_not_negative(flue_leak_lb_per_h=self.flue_leak_lb_per_h, flue_gas_lb_per_lb=self.flue_gas_lb_per_lb)
        if self.flue_leak_lb_per_h + self.flue_gas_lb_per_lb == 0:
            raise ValueError("flue_leak_lb_per_h and flue_gas_lb_per_lb must not both be 0.")
        check_share(clean_chemical_loss=self.clean_chemical_loss, smolder_chemical_loss=self.smolder_chemical_loss)
        if self.clean_chemical_loss + self.smolder_chemical_loss >= 1:
            raise ValueError("clean_chemical_loss plus smolder_chemical_loss must be below 1.")

    @classmethod
    def from_type(cls, stove_type: StoveType, *, field_factor: float | None = None) -> "WoodStove":
        """Creates a typical stove of the given type.

        Args:
            stove_type (StoveType): Type of stove.
            field_factor (float | None): Efficiency in the home divided by laboratory efficiency. None uses the average
                for the type. 1 gives laboratory performance.

        Returns:
            WoodStove: The average of the tested stoves of that type.
        """
        stove = TYPICAL_STOVES[stove_type]
        return stove if field_factor is None else dataclasses.replace(stove, field_factor=field_factor)

    @classmethod
    def from_certification(
        cls,
        dry_burn_rates_lb_per_h: Sequence[float],
        air_fuel_ratios: Sequence[float],
        combustion_efficiencies: Sequence[float],
        *,
        field_factor: float = CERTIFIED_FIELD_FACTOR,
    ) -> "WoodStove":
        """Creates a stove from its EPA certification report, which US manufacturers must publish.

        Args:
            dry_burn_rates_lb_per_h (Sequence[float]): Burn rate of each test run. At least two must differ.
            air_fuel_ratios (Sequence[float]): Mass of air per mass of dry wood in each run.
            combustion_efficiencies (Sequence[float]): Combustion efficiency of each run as a fraction, based on the
                higher heating value.
            field_factor (float): Efficiency in the home divided by laboratory efficiency. The default is the average of
                certified stoves. 1 gives laboratory performance.

        Returns:
            WoodStove: A stove with its airflow fitted to the runs by a straight line, and the average chemical loss of
            the runs.

        Raises:
            ValueError: The lists differ in length, a value is physically impossible, or all runs have the same burn
                rate.
        """
        burn_rates, air_ratios, efficiencies = (
            np.asarray(values, dtype=float)
            for values in (dry_burn_rates_lb_per_h, air_fuel_ratios, combustion_efficiencies)
        )
        if not burn_rates.shape == air_ratios.shape == efficiencies.shape or burn_rates.ndim != 1:
            raise ValueError("Each run needs a burn rate, an air-fuel ratio and a combustion efficiency.")
        check_positive(dry_burn_rates_lb_per_h=burn_rates, air_fuel_ratios=air_ratios)
        if not np.all((efficiencies > 0) & (efficiencies <= 1)):
            raise ValueError("combustion_efficiencies must be fractions above 0 and at most 1, such as 0.95.")
        if len(set(burn_rates)) < 2:
            raise ValueError("At least two runs with different burn rates are needed.")
        flue_flows_lb_per_h = (air_ratios + 1) * burn_rates  # The wood itself also turns into flue gas.
        line = np.column_stack([np.ones_like(burn_rates), burn_rates])
        leak, slope = optimize.nnls(line, flue_flows_lb_per_h)[0]
        return cls(float(leak), float(slope), 1 - float(np.mean(efficiencies)), 0.0, field_factor)

    @property
    def energy_source(self) -> EnergySource:
        """What the stove runs on."""
        return EnergySource.WOOD

    def run_at_burn_rate(
        self,
        dry_burn_rate_lb_per_h: Numbers,
        *,
        wood_moisture: Numbers = 0.18,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    ) -> StoveOperatingPoint:
        """Computes the heat output and losses at a steady burn rate.

        Args:
            dry_burn_rate_lb_per_h (float | np.ndarray): Wood burned per hour, not counting its moisture.
            wood_moisture (float | np.ndarray): Moisture content: weight of water divided by the total weight of the
                wood.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            StoveOperatingPoint: Averages over a load of wood, with the field factor applied to the heat output.

        Raises:
            ValueError: A burn rate is zero or below, or the wood is too wet to burn.
        """
        check_finite(room_temp_f=room_temp_f)
        burn_rate, moisture, room_temp_f = broadcast_floats(dry_burn_rate_lb_per_h, wood_moisture, room_temp_f)
        if np.any(burn_rate <= 0):
            raise ValueError("dry_burn_rate_lb_per_h must be positive.")
        if not np.all((moisture >= 0) & (moisture < 1)):
            raise ValueError("wood_moisture must be at least 0 and below 1.")
        chemical_loss = self.clean_chemical_loss + self.smolder_chemical_loss * np.exp(
            -burn_rate / SMOLDER_BURN_RATE_LB_PER_H
        )
        latent_loss = compute_latent_loss(moisture)
        if np.any(is_too_wet := chemical_loss + latent_loss >= 1):
            raise ValueError(f"Wood with a moisture content of {moisture[is_too_wet].min():.0%} is too wet to burn.")
        flue_flow_lb_per_h = self.flue_leak_lb_per_h + self.flue_gas_lb_per_lb * burn_rate
        flue_capacity_btu_per_h_per_f = compute_flue_capacity(burn_rate, flue_flow_lb_per_h, moisture)

        # The stove is modeled as a heat exchanger between the flue gas and a room at constant temperature.
        transfer_units = compute_conductance(flue_flow_lb_per_h) / flue_capacity_btu_per_h_per_f
        sensible_heat = 1 - chemical_loss - latent_loss
        sensible_loss = sensible_heat * np.exp(-transfer_units)
        efficiency = sensible_heat - sensible_loss
        fuel_btu_per_h = burn_rate * WOOD_HEATING_VALUE_BTU_PER_LB
        flue_temp_f = room_temp_f + sensible_loss * fuel_btu_per_h / flue_capacity_btu_per_h_per_f
        return StoveOperatingPoint(
            heat_btu_per_h=np.asarray(self.field_factor * (efficiency * fuel_btu_per_h)),
            fuel_btu_per_h=np.asarray(fuel_btu_per_h),
            chemical_loss=np.asarray(chemical_loss),
            latent_loss=np.asarray(latent_loss),
            sensible_loss=np.asarray(sensible_loss),
            flue_temp_f=np.asarray(flue_temp_f),
            flue_flow_lb_per_h=np.asarray(flue_flow_lb_per_h),
        )


# Typical stoves, from `python -m studies.validate_stove`.
TYPICAL_STOVES = {
    StoveType.CONVENTIONAL: WoodStove(
        flue_leak_lb_per_h=19.46,
        flue_gas_lb_per_lb=4.71,
        clean_chemical_loss=0.119,
        smolder_chemical_loss=0.311,
        field_factor=CONVENTIONAL_FIELD_FACTOR,
    ),
    StoveType.NONCATALYTIC: WoodStove(
        flue_leak_lb_per_h=0.0,
        flue_gas_lb_per_lb=12.33,
        clean_chemical_loss=0.037,
        smolder_chemical_loss=0.403,
        field_factor=CERTIFIED_FIELD_FACTOR,
    ),
    StoveType.CATALYTIC: WoodStove(
        flue_leak_lb_per_h=19.00,
        flue_gas_lb_per_lb=4.10,
        clean_chemical_loss=0.058,
        smolder_chemical_loss=0.0,
        field_factor=CERTIFIED_FIELD_FACTOR,
    ),
    StoveType.OPEN_FIREPLACE: WoodStove(
        flue_leak_lb_per_h=231.5,
        flue_gas_lb_per_lb=6.65,
        clean_chemical_loss=0.090,
        smolder_chemical_loss=0.0,
        field_factor=_FIREPLACE_FIELD_FACTOR,
    ),
}


def _compute_flue_water(wood_moisture: Numbers) -> np.ndarray:
    """Computes the water in the flue gas per lb of dry wood, from the wood's moisture and from combustion."""
    return WATER_FROM_HYDROGEN_LB_PER_LB + np.divide(wood_moisture, 1 - np.asarray(wood_moisture))


def compute_latent_loss(wood_moisture: Numbers) -> np.ndarray:
    """Computes the fraction of the wood's energy lost as water vapor.

    Args:
        wood_moisture (float | np.ndarray): Moisture content: weight of water divided by the total weight of the wood.

    Returns:
        np.ndarray: Latent loss as a fraction of the higher heating value.
    """
    return _compute_flue_water(wood_moisture) * _LATENT_HEAT_BTU_PER_LB / WOOD_HEATING_VALUE_BTU_PER_LB


def compute_flue_capacity(
    dry_burn_rate_lb_per_h: Numbers, flue_flow_lb_per_h: Numbers, wood_moisture: Numbers
) -> np.ndarray:
    """Computes the heat capacity rate of the flue gas, including its water vapor.

    Args:
        dry_burn_rate_lb_per_h (float | np.ndarray): Wood burned per hour, not counting its moisture.
        flue_flow_lb_per_h (float | np.ndarray): Flow of dry flue gas.
        wood_moisture (float | np.ndarray): Moisture content: weight of water divided by the total weight of the wood.

    Returns:
        np.ndarray: Heat capacity rate in Btu/h per F.
    """
    return (
        np.asarray(flue_flow_lb_per_h) * _DRY_FLUE_GAS_CAPACITY_BTU_PER_LB_F
        + np.asarray(dry_burn_rate_lb_per_h) * _compute_flue_water(wood_moisture) * _WATER_VAPOR_CAPACITY_BTU_PER_LB_F
    )


def compute_conductance(flue_flow_lb_per_h: Numbers) -> np.ndarray:
    """Computes the thermal conductance from the fire to the room.

    Args:
        flue_flow_lb_per_h (float | np.ndarray): Flow of dry flue gas.

    Returns:
        np.ndarray: Conductance in Btu/h per F.
    """
    return CONDUCTANCE_COEFFICIENT * np.power(flue_flow_lb_per_h, CONDUCTANCE_EXPONENT)


def compute_surface_heat_flux(surface_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F) -> np.ndarray:
    """Computes the heat flux from a hot surface to a room by radiation and natural convection.

    Args:
        surface_temp_f (float | np.ndarray): Average surface temperature.
        room_temp_f (float | np.ndarray): Room temperature.

    Returns:
        np.ndarray: Heat flux in Btu/h per ft2.
    """
    surface_r = np.asarray(surface_temp_f, dtype=float) + FAHRENHEIT_TO_RANKINE
    room_r = np.asarray(room_temp_f, dtype=float) + FAHRENHEIT_TO_RANKINE
    radiation = _SURFACE_EMISSIVITY * _STEFAN_BOLTZMANN_BTU_PER_H_PER_FT2_R4 * (surface_r**4 - room_r**4)
    return radiation + _CONVECTION_COEFFICIENT * np.maximum(surface_r - room_r, 0.0) ** (4 / 3)
