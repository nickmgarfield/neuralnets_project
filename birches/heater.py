"""The interface shared by all heating equipment.

Every heater in the library answers the same three questions: how much heat it can deliver (compute_max_heat), what it
uses to meet a heating load (run_at_load), and how much power it draws while running (compute_running_power). Code that
compares heaters therefore works with any of them.

Typical usage example:

  heaters = {"boiler": OilBoiler(100_000), "baseboards": HeaterGroup(ElectricHeater(5_000), count=6)}
  for name, heater in heaters.items():
      result = heater.run_at_load(load_btu_per_h=25_000, outdoor_temp_f=20)
      print(name, heater.energy_source, result.energy_btu_per_h)

Wood stoves are the exception. You set a burn rate, not a load, so they have run_at_burn_rate() instead. See
birches/stove.py.
"""

import dataclasses
import enum
from collections.abc import Sequence
from typing import NamedTuple, Protocol

import numpy as np

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_positive
from birches.common.units import BTU_PER_KWH

# Standard indoor temperature for equipment ratings.
RATING_ROOM_TEMP_F = 70.0


class EnergySource(enum.Enum):
    """What a heater runs on. Fuel-burning equipment also uses some electricity."""

    ELECTRICITY = "electricity"
    OIL = "oil"
    KEROSENE = "kerosene"
    PROPANE = "propane"
    NATURAL_GAS = "natural_gas"
    WOOD = "wood"


class OperatingPoint(NamedTuple):
    """Heat output and energy use of a heater at given conditions, averaged over its on and off cycles.

    Attributes:
        heat_btu_per_h: Heat delivered to the rooms.
        power_kw: Average electricity use.
        fuel_btu_per_h: Energy in the fuel burned. 0 for electric heaters.
        unmet_load_btu_per_h: Part of the heating load beyond the heater's capacity.
    """

    heat_btu_per_h: np.ndarray
    power_kw: np.ndarray
    fuel_btu_per_h: np.ndarray
    unmet_load_btu_per_h: np.ndarray

    @classmethod
    def from_values(
        cls, *, heat_btu_per_h: Numbers, power_kw: Numbers, fuel_btu_per_h: Numbers, unmet_load_btu_per_h: Numbers
    ) -> "OperatingPoint":
        """Creates an operating point from numbers or arrays, which are broadcast to one shape.

        Args:
            heat_btu_per_h (float | np.ndarray): Heat delivered to the rooms.
            power_kw (float | np.ndarray): Average electricity use.
            fuel_btu_per_h (float | np.ndarray): Energy in the fuel burned.
            unmet_load_btu_per_h (float | np.ndarray): Part of the heating load beyond the heater's capacity.

        Returns:
            OperatingPoint: The same values, all as arrays.
        """
        return cls(*broadcast_floats(heat_btu_per_h, power_kw, fuel_btu_per_h, unmet_load_btu_per_h))

    @property
    def energy_btu_per_h(self) -> np.ndarray:
        """Total energy use: electricity plus fuel."""
        return np.asarray(self.fuel_btu_per_h + self.power_kw * BTU_PER_KWH)

    @property
    def efficiency(self) -> np.ndarray:
        """Heat delivered divided by total energy use, electricity included.

        This is the number to use when comparing different kinds of equipment. It is above 1 for a heat pump, and NaN
        when the heater uses no energy.
        """
        return _divide(self.heat_btu_per_h, self.energy_btu_per_h)

    @property
    def fuel_efficiency(self) -> np.ndarray:
        """Heat delivered divided by fuel energy, ignoring electricity. This is how boilers and furnaces are rated.

        NaN for equipment that burns no fuel.
        """
        return _divide(self.heat_btu_per_h, self.fuel_btu_per_h)

    @property
    def cop(self) -> np.ndarray:
        """Coefficient of performance: heat delivered divided by electricity used, in the same units.

        NaN for equipment that burns fuel, and when no electricity is used.
        """
        return _divide(self.heat_btu_per_h, np.where(self.fuel_btu_per_h > 0, np.nan, self.power_kw * BTU_PER_KWH))


class Heater(Protocol):
    """The methods that every heater has.

    Arguments can be numbers or arrays, which are broadcast together. If an input is NaN, such as a missing hour of
    weather, the result for that hour is NaN too.
    """

    @property
    def energy_source(self) -> EnergySource:
        """What the heater runs on."""

    def compute_max_heat(self, outdoor_temp_f: Numbers, *, room_temp_f: Numbers = RATING_ROOM_TEMP_F) -> np.ndarray:
        """Computes the heating capacity: the most heat the heater can deliver to the rooms.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Heating capacity in Btu/h.
        """

    def run_at_load(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> OperatingPoint:
        """Computes the heat output and energy use at a given heating load.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            OperatingPoint: Averages over the heater's on and off cycles. Any load above capacity is reported as unmet.

        Raises:
            ValueError: A load is below zero.
        """

    def compute_running_power(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> np.ndarray:
        """Computes the power draw while the heater is running, for sizing a generator or battery.

        This is higher than the average power from run_at_load() whenever the heater cycles on and off. A boiler that
        runs half the time draws its full 300 W while it runs, but averages 150 W.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Power draw in kW. Excludes the brief surge when a motor starts.

        Raises:
            ValueError: A load is below zero.
        """


@dataclasses.dataclass(frozen=True)
class HeaterGroup:
    """Several identical heaters that split the load equally. The group can be used anywhere a single heater can.

    Attributes:
        unit: One of the heaters.
        count: Number of heaters. Fractions are allowed: a count of 1.5 behaves like one heater 1.5 times the size.

    Example:
        >>> from birches import ElectricHeater
        >>> pair = HeaterGroup(ElectricHeater(5_000), count=2)
        >>> float(pair.compute_max_heat(outdoor_temp_f=17))
        10000.0
    """

    unit: Heater
    count: float

    def __post_init__(self) -> None:
        check_positive(count=self.count)

    @property
    def energy_source(self) -> EnergySource:
        """What the heaters run on."""
        return self.unit.energy_source

    def compute_max_heat(self, outdoor_temp_f: Numbers, *, room_temp_f: Numbers = RATING_ROOM_TEMP_F) -> np.ndarray:
        """Computes the combined heating capacity of the group.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Heating capacity in Btu/h.
        """
        return np.asarray(self.count * self.unit.compute_max_heat(outdoor_temp_f, room_temp_f=room_temp_f))

    def run_at_load(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> OperatingPoint:
        """Computes the heat output and energy use of the whole group at a given heating load.

        Args:
            load_btu_per_h (float | np.ndarray): Total heating load on the group.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            OperatingPoint: Totals for the group.
        """
        one = self.unit.run_at_load(
            np.asarray(load_btu_per_h, dtype=float) / self.count, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f
        )
        return OperatingPoint(*(np.asarray(self.count * value) for value in one))

    def compute_running_power(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> np.ndarray:
        """Computes the power draw of the group while all its heaters are running.

        Args:
            load_btu_per_h (float | np.ndarray): Total heating load on the group.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Power draw in kW.
        """
        one = self.unit.compute_running_power(
            np.asarray(load_btu_per_h, dtype=float) / self.count, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f
        )
        return np.asarray(self.count * one)


class ZoneHeater(NamedTuple):
    """A heater and the zones it heats, for HouseSimulation.

    Attributes:
        heater: The heater.
        zones: Indices of the zones in Building.zones.
    """

    heater: Heater
    zones: Sequence[int]


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divides where the denominator is positive, and returns NaN elsewhere."""
    numerator, denominator = broadcast_floats(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)
