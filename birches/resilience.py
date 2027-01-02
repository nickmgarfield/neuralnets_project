"""Heating during a power outage, on a generator, on a battery, or with no power at all.

  HeaterOnBackup         A heater running on a generator or battery.
  compute_holding_temp   The indoor temperature a house settles at in a long outage.
  compute_supply_hours   How long a battery lasts.
  compute_hours_above    How long a simulated house stays above a given temperature.

Typical usage example:

  boiler = HeaterOnBackup(OilBoiler(85_000), max_power_kw=1.0)
  heat_pump = HeaterOnBackup(HeatPump(41_000, HeatPumpSystemType.DUCTED), max_power_kw=1.0)
  for heater in (boiler, heat_pump):
      print(compute_holding_temp(heater, heat_loss_btu_per_h_per_f=467, outdoor_temp_f=5))

Nearly all heating equipment needs electricity: a few kW for a heat pump, and a few hundred watts for the burner, pump
or fan of a boiler or furnace. A wood stove needs none, so include its heat as a gain in compute_holding_temp().

Limits of the model:

- Motors draw several times their running power for a moment when they start. This surge can trip a generator or
inverter, and it is not modeled.
- HouseSimulation estimates how fast a house cools down, but that rate has not been checked against measurements. See
docs/house-model.md.
"""

import dataclasses
from collections.abc import Callable

import numpy as np

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_finite, check_not_negative, check_positive
from birches.heater import RATING_ROOM_TEMP_F, EnergySource, Heater, OperatingPoint

# Typical thermostat setting. Same as HELD_ROOM_TEMP_F in birches.house.zone_simulation, which can't be imported here
# because it needs OCHRE.
USUAL_SETTING_F = 68.0
# Freezing point of water. Pipes in exterior walls and basements are colder than the rooms, so they freeze sooner.
FREEZING_TEMP_F = 32.0

# _search_highest() divides the range into this many parts, this many times, which narrows it to a millionth of its
# width. Each pass calls the heater model once, for all parts at the same time.
_SEARCH_PARTS = 16
_SEARCH_ROUNDS = 5


@dataclasses.dataclass(frozen=True)
class HeaterOnBackup:
    """A heater running on a generator or battery with limited power.

    It delivers as much heat as the available power allows. It follows the Heater interface, so it works anywhere a
    heater does.

    Attributes:
        heater: The heater.
        max_power_kw: Power available to the heater, after everything else on the generator or battery. 0 means no
            backup power.

    Example:
        >>> from birches import ElectricHeater
        >>> baseboards = HeaterOnBackup(ElectricHeater(40_000), max_power_kw=2.0)
        >>> round(float(baseboards.compute_max_heat(outdoor_temp_f=5)))
        6824
    """

    heater: Heater
    max_power_kw: float

    def __post_init__(self) -> None:
        check_not_negative(max_power_kw=self.max_power_kw)

    @property
    def energy_source(self) -> EnergySource:
        """What the heater runs on."""
        return self.heater.energy_source

    def compute_max_heat(self, outdoor_temp_f: Numbers, *, room_temp_f: Numbers = RATING_ROOM_TEMP_F) -> np.ndarray:
        """Computes the heating capacity with the available power.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Heating capacity in Btu/h. 0 if there is too little power to run the heater.
        """
        outdoor_temp_f, room_temp_f = broadcast_floats(outdoor_temp_f, room_temp_f)
        most = self.heater.compute_max_heat(outdoor_temp_f, room_temp_f=room_temp_f)

        def compute_power(load_btu_per_h: np.ndarray) -> np.ndarray:
            return self.heater.compute_running_power(
                load_btu_per_h, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f
            )

        # Keep NaN inputs as NaN.
        is_known = np.isfinite(most)
        high = np.where(is_known, most, 0.0)
        if np.all(compute_power(high)[is_known] <= self.max_power_kw):
            return np.asarray(most)
        # Power draw never falls as the load rises, so there is a single highest load that the power supply can handle.
        # For a burner with one firing rate, that load is zero if the supply is too small.
        heat = _search_highest(lambda load: compute_power(load) <= self.max_power_kw, np.zeros_like(high), high)
        return np.asarray(np.where(is_known, heat, np.nan))

    def run_at_load(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> OperatingPoint:
        """Computes the heat output and energy use at a given heating load, with the available power.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            OperatingPoint: Averages over the heater's on and off cycles. Any load the heater can't meet is reported as
            unmet. If there is too little power to run the heater, it is off and uses no energy.

        Raises:
            ValueError: A load is below zero.
        """
        load, outdoor_temp_f, room_temp_f = broadcast_floats(load_btu_per_h, outdoor_temp_f, room_temp_f)
        if np.any(load < 0):
            raise ValueError("Loads must not be negative.")
        most = self.compute_max_heat(outdoor_temp_f, room_temp_f=room_temp_f)
        heat = np.minimum(load, most)
        gap = np.where(np.isnan(heat), np.nan, 0.0)
        heat = np.where(np.isnan(heat), 0.0, heat)
        point = self.heater.run_at_load(heat, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f)
        # A heater with no load still draws standby power, unless the supply can't provide even that.
        is_off = self.heater.compute_running_power(heat, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f) > (
            self.max_power_kw
        )
        delivered = np.where(is_off, 0.0, point.heat_btu_per_h) + gap
        return OperatingPoint.from_values(
            heat_btu_per_h=delivered,
            power_kw=np.where(is_off, 0.0, point.power_kw) + gap,
            fuel_btu_per_h=np.where(is_off, 0.0, point.fuel_btu_per_h) + gap,
            unmet_load_btu_per_h=load - delivered,
        )

    def compute_running_power(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> np.ndarray:
        """Computes the power draw on the generator or battery while the heater is running.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Power draw in kW, at most max_power_kw.

        Raises:
            ValueError: A load is below zero.
        """
        point = self.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f)
        running_kw = self.heater.compute_running_power(
            np.where(np.isnan(point.heat_btu_per_h), 0.0, point.heat_btu_per_h),
            outdoor_temp_f=outdoor_temp_f,
            room_temp_f=room_temp_f,
        )
        return np.asarray(np.where(running_kw > self.max_power_kw, 0.0, running_kw) + 0.0 * point.power_kw)


def compute_holding_temp(
    heater: Heater | None,
    *,
    heat_loss_btu_per_h_per_f: Numbers,
    outdoor_temp_f: Numbers,
    setting_f: Numbers = USUAL_SETTING_F,
    gains_btu_per_h: Numbers = 0.0,
) -> np.ndarray:
    """Computes the indoor temperature a house settles at if the outdoor temperature stays constant.

    At that temperature, the heat loss of the house equals the heat it receives. Cooling down to it takes hours or days,
    so a house stays warmer than this in a short outage.

    Args:
        heater (Heater | None): The heater, such as a HeaterOnBackup. None for no heater.
        heat_loss_btu_per_h_per_f (float | np.ndarray): Heat loss coefficient (UA) of the house. You can estimate it as
            the design load divided by the design temperature difference.
        outdoor_temp_f (float | np.ndarray): Outdoor temperature.
        setting_f (float | np.ndarray): Thermostat setting.
        gains_btu_per_h (float | np.ndarray): Heat from other sources, such as people, sun or a wood stove.

    Returns:
        np.ndarray: Indoor temperature in F. NaN where an outdoor temperature is missing.

    Raises:
        ValueError: The heat loss is zero or below, the gains are below zero, or a thermostat setting is missing.

    Example:
        >>> from birches import ElectricHeater
        >>> baseboards = HeaterOnBackup(ElectricHeater(40_000), max_power_kw=2.0)
        >>> round(float(compute_holding_temp(baseboards, heat_loss_btu_per_h_per_f=400, outdoor_temp_f=5)), 1)
        22.1
    """
    check_positive(heat_loss_btu_per_h_per_f=heat_loss_btu_per_h_per_f)
    check_not_negative(gains_btu_per_h=gains_btu_per_h)
    check_finite(setting_f=setting_f)
    loss_per_f, outdoor_temp_f, setting_f, gains = broadcast_floats(
        heat_loss_btu_per_h_per_f, outdoor_temp_f, setting_f, gains_btu_per_h
    )
    is_known = np.isfinite(outdoor_temp_f)
    outdoors = np.where(is_known, outdoor_temp_f, 0.0)

    def compute_surplus(room_temp_f: np.ndarray) -> np.ndarray:
        heat = 0.0 if heater is None else heater.compute_max_heat(outdoors, room_temp_f=room_temp_f)
        return np.asarray(heat + gains - loss_per_f * (room_temp_f - outdoors))

    # With no heater, the rooms settle at the outdoor temperature plus whatever the gains add.
    room_temp_f = _search_highest(
        lambda temp_f: compute_surplus(temp_f) >= 0, np.minimum(outdoors, setting_f), setting_f
    )
    return np.asarray(np.where(is_known, room_temp_f, np.nan))


def compute_supply_hours(power_kw: Numbers, energy_kwh: float) -> float:
    """Computes how long a battery can run a heater.

    It works for a generator too, if you convert its fuel to kWh of electricity.

    Args:
        power_kw (float | np.ndarray): Average power use: one number for a steady load, or one value per hour of the
            outage, such as OperatingPoint.power_kw.
        energy_kwh (float): Energy available to the heater.

    Returns:
        float: Hours until the battery is empty. Infinite if it outlasts the hours given, or if a steady load is 0.

    Raises:
        ValueError: A value is below zero or missing, or power_kw has more than one dimension.

    Example:
        >>> compute_supply_hours(0.25, energy_kwh=13.5)
        54.0
    """
    check_not_negative(power_kw=power_kw, energy_kwh=energy_kwh)
    power = np.asarray(power_kw, dtype=float)
    if power.ndim == 0:
        return float(energy_kwh / power) if power > 0 else float("inf")
    if power.ndim != 1:
        raise ValueError(f"power_kw needs one value for each hour, but its shape is {power.shape}.")
    used_kwh = np.cumsum(power)
    if not used_kwh.size or used_kwh[-1] <= energy_kwh:
        return float("inf")
    hour = int(np.argmax(used_kwh > energy_kwh))
    left_kwh = energy_kwh - (used_kwh[hour - 1] if hour else 0.0)
    return float(hour + left_kwh / power[hour])


def compute_hours_above(room_temp_f: Numbers, threshold_f: float = FREEZING_TEMP_F) -> np.ndarray:
    """Computes how many hours a house stays above a given temperature.

    Args:
        room_temp_f (float | np.ndarray): Room temperature at the end of each hour, such as HouseResult.room_temp_f. One
            row per zone if there are several.
        threshold_f (float): The temperature to stay above. The default is the freezing point of water, but pipes in
            exterior walls freeze before the rooms get that cold.

    Returns:
        np.ndarray: Full hours until the temperature first drops to the threshold, one value per row. Infinite if it
        never does.

    Raises:
        ValueError: A temperature is missing.

    Example:
        >>> float(compute_hours_above([60, 50, 41, 39, 42], threshold_f=40))
        3.0
    """
    check_finite(room_temp_f=room_temp_f, threshold_f=threshold_f)
    is_cold = np.atleast_1d(np.asarray(room_temp_f, dtype=float)) <= threshold_f
    return np.asarray(np.where(is_cold.any(axis=-1), is_cold.argmax(axis=-1), np.inf), dtype=float)


def _search_highest(is_within: Callable[[np.ndarray], np.ndarray], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Finds the highest value in a range that passes a test.

    Args:
        is_within (Callable[[np.ndarray], np.ndarray]): The test. Every value below the answer must pass, and every
            value above it must fail. The input has one extra leading axis.
        low (np.ndarray): Lower bounds, which pass.
        high (np.ndarray): Upper bounds, in the same shape.

    Returns:
        np.ndarray: The highest passing values, slightly below the exact answer. If the upper bound passes, it is
        returned.
    """
    low, top = np.array(low, dtype=float), high
    fractions = np.linspace(0, 1, _SEARCH_PARTS + 1).reshape(-1, *[1] * low.ndim)
    for _ in range(_SEARCH_ROUNDS):
        steps = low + (high - low) * fractions
        passes = is_within(steps)
        first_failure = np.where(passes.all(axis=0), _SEARCH_PARTS + 1, passes.argmin(axis=0))
        low = np.take_along_axis(steps, np.clip(first_failure - 1, 0, None)[None], axis=0)[0]
        high = np.take_along_axis(steps, np.clip(first_failure, None, _SEARCH_PARTS)[None], axis=0)[0]
    return np.where(is_within(top[None])[0], top, low)
