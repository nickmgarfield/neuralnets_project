"""Variable-speed air-source heat pumps.

HeatPump predicts heating capacity, electricity use and COP from the outdoor temperature and the heating load. It works
from the size and the type of system, and gets more accurate if you calibrate it to the numbers on the unit's data
sheet. See docs/heat-pump-model.md, and docs/installed-heat-pump-model.md for performance in homes.

Typical usage example:

  heat_pump = HeatPump(20_000, HeatPumpSystemType.DUCTED)
  heat_pump = heat_pump.calibrate_to_tests(
      outdoor_temp_f=[47, 17, 47], heat_btu_per_h=[20_000, 16_000, 5_000], cop=[3.4, 2.5, 4.6],
      max_heat_outdoor_temp_f=[47, 17, 5], max_heat_btu_per_h=[20_000, 16_000, 14_000],
  )
  heat_pump.compute_max_heat(outdoor_temp_f=-5)
  heat_pump.run_at_load(load_btu_per_h=10_000, outdoor_temp_f=10)
  heat_pump.run_at_speed(speed=0.5, outdoor_temp_f=10)

Arguments can be numbers or arrays, which are broadcast together.
"""

import dataclasses
import warnings

import numpy as np
from scipy import optimize

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import (
    CalibrationWarning,
    check_convergence,
    check_finite,
    check_not_negative,
    check_positive,
    warn_of_poor_fit,
)
from birches.common.units import AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM, BTU_PER_KWH, FAHRENHEIT_TO_RANKINE
from birches.heat_pump import cycle
from birches.heat_pump.field_factors import HeatPumpSystemType, compute_field_factor, compute_temperature_factor
from birches.heater import RATING_ROOM_TEMP_F, EnergySource, OperatingPoint

NOMINAL_OUTDOOR_TEMP_F = 47.0

# Medians of 13 lab-tested units, from `python -m studies.calibrate_heat_pump`.
GENERIC_CONSTANTS = cycle.HeatPumpConstants(
    indoor_coil_conductance=0.07371,
    outdoor_coil_conductance=0.1161,
    work_factor=2.034,
    standby_power=0.0121,
    work_loss=0.7600,
    flow_loss=0.4833,
)
# Standard deviation of the logarithm of each constant across those units. This is what makes it possible to calibrate a
# unit from only a few tests.
GENERIC_LOG_SPREAD = np.array([0.12, 0.59, 0.19, 0.55, 0.63, 0.91])

# Median full airflow of the same units.
_TYPICAL_AIRFLOW_CFM_PER_BTU_PER_H = 342 / 12_000

# Automatic fan curve: airflow against heat output, both as fractions of the maximum. Medians of the lab tests.
_AUTO_FAN_HEAT_FRACTIONS = (0.4, 0.7)
_AUTO_FAN_AIRFLOW_FRACTIONS = (0.65, 1.0)

# Top compressor speed relative to nominal speed. Median of 251 products, from `python -m studies.makers`. Products vary
# widely, so use calibrate_max_heat() if you have a data sheet.
_TYPICAL_TOP_SPEED_TEMPS_F = (5.0, 17.0, 47.0)
_TYPICAL_TOP_SPEED_FRACTIONS = (1.25, 1.17, 1.0)

# Performance with frost and defrosting, relative to a clean coil. The values at 34 F are rounded from 22 tests in humid
# air (https://doi.org/10.2172/1905425). The value at 14 F is the average COP loss at seven homes
# (https://docs.nlr.gov/docs/fy15osti/63913.pdf), applied to heat output as well.
_FROST_TEMPS_F = (14.0, 34.0, 39.0)
_FROST_COP_FACTORS = (0.973, 0.95, 1.0)
_FROST_HEAT_FACTORS = (0.973, 0.96, 1.0)

# Fractional loss of COP from cycling, as the run time approaches zero. Midpoint of two measurements
# (https://doi.org/10.2172/1219231).
_CYCLING_LOSS = 0.36

# Standby power of the electronics and the crankcase heater while the unit delivers no heat. At about 30 F, twelve
# ducted units drew 0 to 80 W, with a median of about 39 W (read from Figure 56 of
# https://docs.nlr.gov/docs/fy23osti/84745.pdf). The ten ductless units in data/field_hours.csv that were idle for at
# least 50 hours drew a median of 32 W. Federal rules allow new units 33 W on average (10 CFR 430.32).
TYPICAL_IDLE_POWER_KW = 0.040

# Expected calibration errors, as standard deviations of the logarithm. The errors follow a Student's t distribution,
# which gives outliers less weight.
_COP_ERROR_SCALE = 0.04
_SPEED_ERROR_SCALE = 0.05
_ERROR_DEGREES_OF_FREEDOM = 9
# Every fit to laboratory tests took at most 22 evaluations.
_MAX_FIT_EVALUATIONS = 100

# Upper limit on heat output, relative to nominal heat. Typical units reach 1.6 in hot weather.
_MAX_HEAT_FRACTION = 3.0
_HEAT_BISECTION_STEPS = 22


@dataclasses.dataclass(frozen=True)
class HeatPump:
    """A variable-speed air-source heat pump, with one outdoor unit.

    You only need the nominal heat output and the type of system. If you have a data sheet, calibrate_to_tests() makes
    the model more accurate.

    run_at_load() and compute_running_power() give performance in a home, by applying the field factor to laboratory
    performance. run_at_speed() and compute_steady_cop() always give laboratory performance, for comparison with a data
    sheet.

    Attributes:
        nominal_heat_btu_per_h: Maximum heat output at 47 F. Data sheets call this the maximum capacity. It is not the
            rated capacity, which is usually lower.
        system_type: Ducted, ductless single-zone or ductless multi-zone. None gives laboratory performance.
        field_factor: COP in the home divided by laboratory COP, at about 25 F outdoors. None uses the median for the
            system type. See compute_field_factor() for better and worse installations.
        min_heat_fraction: Lowest heat output the unit can hold without cycling, as a fraction of nominal heat.
        constants: Physical constants, usually set by calibrate_to_tests().
        full_airflow_cfm: Highest indoor airflow. None uses a typical value for the size of the unit.
        nominal_speed: Compressor speed at nominal heat, in any unit. The default of 1 makes all speeds relative.
        top_speed_temps_f: Outdoor temperatures that go with top_speed_fractions, in increasing order.
        top_speed_fractions: Top compressor speed at each of those temperatures, as a fraction of nominal speed.
            Interpolated in between and constant beyond. Usually set by calibrate_max_heat().
        shutoff_temp_f: Outdoor temperature below which the unit turns off.
        has_frost_losses: Whether to include the losses from frost and defrosting.
        idle_power_kw: Standby power while the compressor is off.

    Example:
        >>> heat_pump = HeatPump(24_000, HeatPumpSystemType.DUCTED)
        >>> result = heat_pump.run_at_load(12_000, outdoor_temp_f=[17, 47])
        >>> result.cop.round(1).tolist()
        [2.1, 2.8]
    """

    nominal_heat_btu_per_h: float
    system_type: HeatPumpSystemType | None
    _: dataclasses.KW_ONLY
    field_factor: float | None = None
    min_heat_fraction: float = 0.13
    constants: cycle.HeatPumpConstants = GENERIC_CONSTANTS
    full_airflow_cfm: float | None = None
    nominal_speed: float = 1.0
    top_speed_temps_f: tuple[float, ...] = _TYPICAL_TOP_SPEED_TEMPS_F
    top_speed_fractions: tuple[float, ...] = _TYPICAL_TOP_SPEED_FRACTIONS
    shutoff_temp_f: float = -13.0
    has_frost_losses: bool = True
    idle_power_kw: float = TYPICAL_IDLE_POWER_KW

    def __post_init__(self) -> None:
        check_positive(
            nominal_heat_btu_per_h=self.nominal_heat_btu_per_h,
            field_factor=self.field_factor,
            full_airflow_cfm=self.full_airflow_cfm,
            nominal_speed=self.nominal_speed,
            top_speed_fractions=self.top_speed_fractions,
            indoor_coil_conductance=self.constants.indoor_coil_conductance,
            outdoor_coil_conductance=self.constants.outdoor_coil_conductance,
            work_factor=self.constants.work_factor,
        )
        check_not_negative(
            idle_power_kw=self.idle_power_kw,
            standby_power=self.constants.standby_power,
            work_loss=self.constants.work_loss,
            flow_loss=self.constants.flow_loss,
        )
        check_finite(top_speed_temps_f=self.top_speed_temps_f)
        if not (self.system_type is None or isinstance(self.system_type, HeatPumpSystemType)):
            raise ValueError("system_type must be a HeatPumpSystemType, or None for laboratory performance.")
        if self.system_type is None and self.field_factor is not None:
            raise ValueError("Set system_type along with field_factor. system_type=None gives laboratory performance.")
        if not 0 < self.min_heat_fraction <= 1:
            raise ValueError("min_heat_fraction must be above 0 and at most 1.")
        if len(self.top_speed_temps_f) != len(self.top_speed_fractions) or not self.top_speed_temps_f:
            raise ValueError("top_speed_temps_f and top_speed_fractions must have the same length, of at least one.")
        if np.any(np.diff(self.top_speed_temps_f) <= 0):
            raise ValueError("top_speed_temps_f must be increasing.")

    @property
    def energy_source(self) -> EnergySource:
        """What the heat pump runs on."""
        return EnergySource.ELECTRICITY

    def run_at_load(
        self,
        load_btu_per_h: Numbers,
        *,
        outdoor_temp_f: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
    ) -> OperatingPoint:
        """Computes the heat output and electricity use at a given heating load.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load on the heat pump. Use np.inf to run it at full capacity.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.

        Returns:
            OperatingPoint: Averages that include frost, cycling losses, standby power and the field factor, but not
            backup resistance heat. Any load above capacity is reported as unmet.

        Raises:
            ValueError: A load is below zero.
        """
        load_btu_per_h, outdoor_temp_f, room_temp_f = broadcast_floats(load_btu_per_h, outdoor_temp_f, room_temp_f)
        if np.any(load_btu_per_h < 0):
            raise ValueError("load_btu_per_h must not be negative.")

        max_heat_btu_per_h = self.compute_max_heat(outdoor_temp_f, room_temp_f=room_temp_f)
        heat_btu_per_h = np.minimum(load_btu_per_h, max_heat_btu_per_h)

        # Below its minimum output, the unit cycles: it runs at the minimum for part of the time.
        lowest_heat_btu_per_h = self.min_heat_fraction * self.nominal_heat_btu_per_h
        min_heat_btu_per_h = np.where(
            max_heat_btu_per_h == 0, lowest_heat_btu_per_h, np.minimum(lowest_heat_btu_per_h, max_heat_btu_per_h)
        )
        running_heat_btu_per_h = np.maximum(heat_btu_per_h, min_heat_btu_per_h)
        running_time_fraction = np.minimum(heat_btu_per_h / min_heat_btu_per_h, 1.0)

        cop = self.compute_steady_cop(
            running_heat_btu_per_h,
            outdoor_temp_f=outdoor_temp_f,
            room_temp_f=room_temp_f,
            airflow_fraction=airflow_fraction,
        )
        if self.has_frost_losses:
            cop *= np.interp(outdoor_temp_f, _FROST_TEMPS_F, _FROST_COP_FACTORS)
        running_power_kw = np.where(heat_btu_per_h == 0, 0.0, heat_btu_per_h / (cop * BTU_PER_KWH))
        # The cycling loss was measured over whole cycles, so it already includes standby power. Only the larger of the
        # two counts.
        idle_time_fraction = 1 - running_time_fraction
        power_kw = np.maximum(
            running_power_kw / (1 - _CYCLING_LOSS * idle_time_fraction),
            running_power_kw + self.idle_power_kw * idle_time_fraction,
        )
        return OperatingPoint.from_values(
            heat_btu_per_h=heat_btu_per_h,
            power_kw=power_kw / self._compute_cop_factor(outdoor_temp_f),
            fuel_btu_per_h=np.zeros_like(heat_btu_per_h),
            unmet_load_btu_per_h=load_btu_per_h - heat_btu_per_h,
        )

    def compute_running_power(
        self, load_btu_per_h: Numbers, *, outdoor_temp_f: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> np.ndarray:
        """Computes the power draw while the compressor is running.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load on the heat pump.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.

        Returns:
            np.ndarray: Power draw in kW. At loads so low that the unit cycles, this is the draw at its minimum output.
            With no load, or below the shutoff temperature, it is the standby power.

        Raises:
            ValueError: A load is below zero.
        """
        load_btu_per_h, outdoor_temp_f, room_temp_f = broadcast_floats(load_btu_per_h, outdoor_temp_f, room_temp_f)
        if np.any(load_btu_per_h < 0):
            raise ValueError("load_btu_per_h must not be negative.")
        lowest_heat_btu_per_h = self.min_heat_fraction * self.nominal_heat_btu_per_h
        running = self.run_at_load(
            np.maximum(load_btu_per_h, lowest_heat_btu_per_h), outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f
        )
        is_idle = (load_btu_per_h == 0) | (running.heat_btu_per_h == 0)
        idle_power_kw = self.idle_power_kw / self._compute_cop_factor(outdoor_temp_f) + 0.0 * running.power_kw
        return np.asarray(np.where(is_idle, idle_power_kw, running.power_kw))

    def run_at_speed(
        self,
        speed: Numbers,
        *,
        outdoor_temp_f: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
    ) -> OperatingPoint:
        """Computes the laboratory heat output and electricity use at a fixed compressor speed.

        Args:
            speed (float | np.ndarray): Compressor speed, in the same unit as nominal_speed.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.

        Returns:
            OperatingPoint: Steady-state performance with a clean coil, without the field factor. The unmet load is
            always 0.

        Raises:
            ValueError: A speed is zero or below, or so high that the heat output would exceed three times the nominal
                heat.
        """
        speed, outdoor_temp_f, room_temp_f = broadcast_floats(speed, outdoor_temp_f, room_temp_f)
        if np.any(speed <= 0):
            raise ValueError("speed must be positive.")

        if np.any(speed > self._compute_highest_speed(outdoor_temp_f, room_temp_f, airflow_fraction)):
            raise ValueError(
                f"A speed is out of range: it would give more than {_MAX_HEAT_FRACTION:.0f} times the nominal heat. "
                f"Speeds are relative to a nominal speed of {self.nominal_speed:g}."
            )

        # Required speed always rises with heat output, so bisect on heat output.
        lower_heat_fraction = np.zeros_like(speed)
        upper_heat_fraction = np.full_like(speed, _MAX_HEAT_FRACTION)
        for _ in range(_HEAT_BISECTION_STEPS):
            middle = (lower_heat_fraction + upper_heat_fraction) / 2
            speed_needed = self.compute_required_speed(
                middle * self.nominal_heat_btu_per_h,
                outdoor_temp_f=outdoor_temp_f,
                room_temp_f=room_temp_f,
                airflow_fraction=airflow_fraction,
            )
            is_too_slow = speed_needed < speed
            lower_heat_fraction = np.where(is_too_slow, middle, lower_heat_fraction)
            upper_heat_fraction = np.where(is_too_slow, upper_heat_fraction, middle)

        heat_fraction = np.where(
            np.isnan(speed_needed + speed), np.nan, (lower_heat_fraction + upper_heat_fraction) / 2
        )
        power_fraction = self._solve_cycle(heat_fraction, outdoor_temp_f, room_temp_f, airflow_fraction).power_fraction
        return OperatingPoint.from_values(
            heat_btu_per_h=heat_fraction * self.nominal_heat_btu_per_h,
            power_kw=power_fraction * self.nominal_heat_btu_per_h / BTU_PER_KWH,
            fuel_btu_per_h=np.zeros_like(heat_fraction),
            unmet_load_btu_per_h=np.zeros_like(heat_fraction),
        )

    def compute_max_heat(self, outdoor_temp_f: Numbers, *, room_temp_f: Numbers = RATING_ROOM_TEMP_F) -> np.ndarray:
        """Computes the heating capacity, including frost losses.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.

        Returns:
            np.ndarray: Heating capacity in Btu/h. 0 below the shutoff temperature, and at most three times the nominal
            heat.
        """
        outdoor_temp_f = np.asarray(outdoor_temp_f, dtype=float)
        top_speed = self.nominal_speed * np.interp(outdoor_temp_f, self.top_speed_temps_f, self.top_speed_fractions)
        top_speed = np.minimum(top_speed, self._compute_highest_speed(outdoor_temp_f, room_temp_f))
        max_heat_btu_per_h = self.run_at_speed(
            top_speed, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f
        ).heat_btu_per_h
        if self.has_frost_losses:
            max_heat_btu_per_h = max_heat_btu_per_h * np.interp(outdoor_temp_f, _FROST_TEMPS_F, _FROST_HEAT_FACTORS)
        return np.where(outdoor_temp_f < self.shutoff_temp_f, 0.0, max_heat_btu_per_h)

    def compute_steady_cop(
        self,
        heat_btu_per_h: Numbers,
        *,
        outdoor_temp_f: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
    ) -> np.ndarray:
        """Computes the steady-state COP, which is what a laboratory measures.

        It leaves out frost, cycling losses, the field factor and the limit on capacity. For performance in use, take
        the COP from run_at_load().

        Args:
            heat_btu_per_h (float | np.ndarray): Heat output.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.

        Returns:
            np.ndarray: Steady-state COP.
        """
        heat_fraction = np.asarray(heat_btu_per_h, dtype=float) / self.nominal_heat_btu_per_h
        return (
            heat_fraction
            / self._solve_cycle(heat_fraction, outdoor_temp_f, room_temp_f, airflow_fraction).power_fraction
        )

    def compute_required_speed(
        self,
        heat_btu_per_h: Numbers,
        *,
        outdoor_temp_f: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
    ) -> np.ndarray:
        """Computes the compressor speed needed for a steady heat output.

        Args:
            heat_btu_per_h (float | np.ndarray): Heat output.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.

        Returns:
            np.ndarray: Compressor speed, in the same unit as nominal_speed.
        """
        heat_fraction = np.asarray(heat_btu_per_h, dtype=float) / self.nominal_heat_btu_per_h
        displacement = self._solve_cycle(heat_fraction, outdoor_temp_f, room_temp_f, airflow_fraction).displacement
        return displacement / self._compute_nominal_displacement() * self.nominal_speed

    def calibrate_max_heat(
        self, *, outdoor_temp_f: Numbers, max_heat_btu_per_h: Numbers, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> "HeatPump":
        """Sets the heating capacity from the maximum outputs on a data sheet.

        Each output is converted to a top compressor speed, which is interpolated between the given temperatures and
        held constant beyond them. The conversion depends on the physical constants, so if you also have test data, pass
        everything to calibrate_to_tests() in one call.

        Args:
            outdoor_temp_f (np.ndarray): Outdoor temperatures, in any order.
            max_heat_btu_per_h (np.ndarray): Maximum heat output at each temperature. Data sheets give steady output
                without frost, so compute_max_heat() may return up to 4% less in cold, humid weather.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.

        Returns:
            HeatPump: A copy of this heat pump with the new capacity.

        Raises:
            ValueError: A heat output is zero or below, or above three times the nominal heat, or a temperature is
                repeated.
        """
        outdoor_temps_f = np.atleast_1d(np.asarray(outdoor_temp_f, dtype=float))
        max_heats_btu_per_h = np.atleast_1d(np.asarray(max_heat_btu_per_h, dtype=float))
        if outdoor_temps_f.shape != max_heats_btu_per_h.shape:
            raise ValueError("outdoor_temp_f and max_heat_btu_per_h must have the same length.")
        check_finite(outdoor_temp_f=outdoor_temps_f, room_temp_f=room_temp_f)
        self._check_heat(max_heat_btu_per_h=max_heats_btu_per_h)
        if len(set(outdoor_temps_f)) < len(outdoor_temps_f):
            raise ValueError("outdoor_temp_f must not repeat a temperature.")
        order = np.argsort(outdoor_temps_f)
        outdoor_temps_f = outdoor_temps_f[order]
        room_temps_f = np.broadcast_to(np.asarray(room_temp_f, dtype=float), order.shape)[order]
        top_speeds = self.compute_required_speed(
            max_heats_btu_per_h[order], outdoor_temp_f=outdoor_temps_f, room_temp_f=room_temps_f
        )
        return dataclasses.replace(
            self,
            top_speed_temps_f=tuple(outdoor_temps_f.tolist()),
            top_speed_fractions=tuple((top_speeds / self.nominal_speed).tolist()),
        )

    def compute_test_errors(
        self,
        *,
        outdoor_temp_f: Numbers,
        heat_btu_per_h: Numbers,
        cop: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
    ) -> np.ndarray:
        """Computes the error of the model on measured COPs: predicted divided by measured, minus 1.

        After calibration, expect errors of a few percent.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature in each test.
            heat_btu_per_h (float | np.ndarray): Heat output in each test.
            cop (float | np.ndarray): Measured COP in each test.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.

        Returns:
            np.ndarray: Error of each test as a fraction. Positive means the model overestimates the COP.
        """
        predicted_cop = self.compute_steady_cop(
            heat_btu_per_h, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f, airflow_fraction=airflow_fraction
        )
        return predicted_cop / np.asarray(cop, dtype=float) - 1

    def calibrate_to_tests(
        self,
        *,
        outdoor_temp_f: Numbers,
        heat_btu_per_h: Numbers,
        cop: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
        airflow_fraction: Numbers | None = None,
        speed: Numbers | None = None,
        prior_constants: cycle.HeatPumpConstants = GENERIC_CONSTANTS,
        prior_log_spread: Numbers = GENERIC_LOG_SPREAD,
        max_heat_outdoor_temp_f: Numbers | None = None,
        max_heat_btu_per_h: Numbers | None = None,
    ) -> "HeatPump":
        """Fits the model to laboratory test data, such as the performance table on a data sheet.

        Three tests can be enough, because each constant starts from the typical heat pump and moves only as far as the
        data justify. Use steady-state tests without frost, and cover a range of loads and temperatures.

        Args:
            outdoor_temp_f (np.ndarray): Outdoor temperature in each test.
            heat_btu_per_h (np.ndarray): Heat output in each test.
            cop (np.ndarray): Measured COP in each test.
            room_temp_f (float | np.ndarray): Temperature of the air entering the indoor unit.
            airflow_fraction (float | np.ndarray | None): Indoor airflow as a fraction of full airflow. None uses the
                automatic fan curve.
            speed (np.ndarray | None): Compressor speed in each test, in any unit, if it was measured. Use NaN for tests
                without a speed. Speeds improve the fit and set nominal_speed.
            prior_constants (HeatPumpConstants): Constants of the typical heat pump, where the fit starts.
            prior_log_spread (np.ndarray): Standard deviation of the logarithm of each constant across heat pumps.
            max_heat_outdoor_temp_f (np.ndarray | None): Outdoor temperatures of the maximum heat outputs. None leaves
                the capacity unchanged.
            max_heat_btu_per_h (np.ndarray | None): Maximum heat output at each of those temperatures, in a 70 F room.
                See calibrate_max_heat().

        Returns:
            HeatPump: A copy of this heat pump, fitted to the tests. It keeps the system type and field factor.

        Raises:
            ValueError: A test is physically impossible: a heat output or COP is zero or below, a heat output is above
                three times the nominal heat, or a COP is above the Carnot limit.
            RuntimeError: The fit did not converge.

        Warns:
            CalibrationWarning: The fitted model still misses the tests by a lot, uses less electricity than an ideal
                compressor, or keeps a capacity from an earlier calibration that no longer applies.
        """
        if (max_heat_outdoor_temp_f is None) != (max_heat_btu_per_h is None):
            raise ValueError("Give max_heat_outdoor_temp_f and max_heat_btu_per_h together.")
        outdoor_temp_f, heat_btu_per_h, cop, room_temp_f = broadcast_floats(
            np.atleast_1d(outdoor_temp_f), heat_btu_per_h, cop, room_temp_f
        )
        check_finite(outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f)
        check_positive(cop=cop)
        self._check_heat(heat_btu_per_h=heat_btu_per_h)
        # Carnot limit between the two air temperatures.
        if np.any(cop * (room_temp_f - outdoor_temp_f) >= room_temp_f + FAHRENHEIT_TO_RANKINE):
            raise ValueError("A COP is above the Carnot limit for its temperatures. Check that it is not a percentage.")
        speed = np.broadcast_to(np.asarray(np.nan if speed is None else speed, dtype=float), heat_btu_per_h.shape)
        if np.any(speed <= 0):
            raise ValueError("speed must be positive, or NaN where it is unknown.")
        has_speed = np.isfinite(speed)
        heat_fraction = heat_btu_per_h / self.nominal_heat_btu_per_h
        prior_log_constants = np.log(prior_constants)
        prior_log_spread = np.asarray(prior_log_spread)

        def compute_errors(log_constants: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            """Returns the log errors in COP and speed, and the nominal speed."""
            candidate = dataclasses.replace(self, constants=cycle.HeatPumpConstants(*np.exp(log_constants)))
            result = candidate._solve_cycle(heat_fraction, outdoor_temp_f, room_temp_f, airflow_fraction)
            cop_errors = np.log(heat_fraction / result.power_fraction / cop)
            if not has_speed.any():
                return cop_errors, np.array([]), self.nominal_speed
            speed_fractions = result.displacement / candidate._compute_nominal_displacement()
            # The nominal speed that best matches the measured speeds.
            log_speed_ratios = np.log(speed_fractions[has_speed] / speed[has_speed])
            typical_log_ratio = np.median(log_speed_ratios)
            return (cop_errors, log_speed_ratios - typical_log_ratio, float(np.exp(-typical_log_ratio)))

        def compute_residuals(log_constants: np.ndarray) -> np.ndarray:
            cop_errors, speed_errors, _ = compute_errors(log_constants)
            scaled_errors = np.concatenate([cop_errors / _COP_ERROR_SCALE, speed_errors / _SPEED_ERROR_SCALE])
            prior_errors = (log_constants - prior_log_constants) / prior_log_spread
            return np.concatenate([_reduce_outliers(scaled_errors), prior_errors])

        solution = optimize.least_squares(
            compute_residuals,
            prior_log_constants,
            x_scale=np.maximum(prior_log_spread, 0.05),
            max_nfev=_MAX_FIT_EVALUATIONS,
            ftol=1e-5,
            xtol=1e-4,
        )
        check_convergence(solution)
        _, _, nominal_speed = compute_errors(solution.x)
        calibrated = dataclasses.replace(
            self, constants=cycle.HeatPumpConstants(*np.exp(solution.x).tolist()), nominal_speed=nominal_speed
        )
        warn_of_poor_fit(
            calibrated.compute_test_errors(
                outdoor_temp_f=outdoor_temp_f,
                heat_btu_per_h=heat_btu_per_h,
                cop=cop,
                room_temp_f=room_temp_f,
                airflow_fraction=airflow_fraction,
            )
        )
        if calibrated.constants.work_factor < 1:
            warnings.warn(
                "To match the tests, the compressor would need less electricity than an ideal one. The COPs are "
                "probably too high.",
                CalibrationWarning,
                stacklevel=2,
            )
        if max_heat_outdoor_temp_f is not None and max_heat_btu_per_h is not None:
            return calibrated.calibrate_max_heat(
                outdoor_temp_f=max_heat_outdoor_temp_f, max_heat_btu_per_h=max_heat_btu_per_h
            )
        if self.top_speed_fractions != _TYPICAL_TOP_SPEED_FRACTIONS:
            warnings.warn(
                "The maximum heat of this heat pump was set before its constants, which have now changed it. Give the "
                "maximum heat outputs to calibrate_to_tests() too.",
                CalibrationWarning,
                stacklevel=2,
            )
        return calibrated

    def _compute_cop_factor(self, outdoor_temp_f: Numbers) -> np.ndarray:
        """Computes the field factor at any outdoor temperature. 1 for laboratory performance."""
        if self.system_type is None:
            return np.asarray(1.0)
        field_factor = compute_field_factor(self.system_type) if self.field_factor is None else self.field_factor
        return field_factor * compute_temperature_factor(outdoor_temp_f)

    def _compute_highest_speed(
        self, outdoor_temp_f: Numbers, room_temp_f: Numbers, airflow_fraction: Numbers | None = None
    ) -> np.ndarray:
        """Computes the compressor speed at the highest heat output the model covers."""
        highest_heat_btu_per_h = _MAX_HEAT_FRACTION * self.nominal_heat_btu_per_h
        return self.compute_required_speed(
            highest_heat_btu_per_h,
            outdoor_temp_f=outdoor_temp_f,
            room_temp_f=room_temp_f,
            airflow_fraction=airflow_fraction,
        )

    def _check_heat(self, **heats_btu_per_h: np.ndarray) -> None:
        """Checks measured heat outputs. The usual mistakes are wrong units and a nominal heat that is too low."""
        check_positive(**heats_btu_per_h)
        for name, heat_btu_per_h in heats_btu_per_h.items():
            if np.any(heat_btu_per_h > _MAX_HEAT_FRACTION * self.nominal_heat_btu_per_h):
                raise ValueError(
                    f"{name} is more than {_MAX_HEAT_FRACTION:.0f} times the nominal heat of "
                    f"{self.nominal_heat_btu_per_h:,.0f} Btu/h. Check nominal_heat_btu_per_h and the units."
                )

    def _solve_cycle(
        self, heat_fraction: Numbers, outdoor_temp_f: Numbers, room_temp_f: Numbers, airflow_fraction: Numbers | None
    ) -> cycle.CycleResult:
        """Solves the cycle for a heat output given as a fraction of nominal heat."""
        if airflow_fraction is None:
            airflow_fraction = np.interp(heat_fraction, _AUTO_FAN_HEAT_FRACTIONS, _AUTO_FAN_AIRFLOW_FRACTIONS)
        airflow_fraction = np.asarray(airflow_fraction, dtype=float)
        if self.full_airflow_cfm is None:
            airflow_per_btu_per_h = _TYPICAL_AIRFLOW_CFM_PER_BTU_PER_H
        else:
            airflow_per_btu_per_h = self.full_airflow_cfm / self.nominal_heat_btu_per_h
        return cycle.solve_cycle(
            self.constants,
            heat_fraction=np.asarray(heat_fraction, dtype=float),
            outdoor_temp_f=np.asarray(outdoor_temp_f, dtype=float),
            room_temp_f=np.asarray(room_temp_f, dtype=float),
            airflow_fraction=airflow_fraction,
            air_capacity_rate=(AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM * airflow_per_btu_per_h * airflow_fraction),
        )

    def _compute_nominal_displacement(self) -> np.ndarray:
        """Returns the compressor displacement at nominal heat."""
        return self._solve_cycle(
            np.array(1.0), NOMINAL_OUTDOOR_TEMP_F, RATING_ROOM_TEMP_F, airflow_fraction=1.0
        ).displacement


def _reduce_outliers(scaled_errors: np.ndarray) -> np.ndarray:
    """Shrinks large errors, so that their squares sum to a Student's t likelihood."""
    return np.sign(scaled_errors) * np.sqrt(
        _ERROR_DEGREES_OF_FREEDOM * np.log1p(scaled_errors**2 / _ERROR_DEGREES_OF_FREEDOM)
    )
