"""Heating performance of a variable-speed air-source heat pump.

Predicts heat output, electricity use and COP (heat divided by electricity in
the same unit) from
outdoor temperature and either heating load or compressor speed. The method, its
accuracy and its limits are described in docs/heat-pump-model.md.

Typical usage example:

  heat_pump = HeatPump(nominal_heat_btu_per_h=20_000)
  heat_pump = heat_pump.calibrate_to_tests(
      outdoor_temp_c=[8.3, -8.3, 8.3], heat_btu_per_h=[20_000, 16_000, 5_000], cop=[3.4, 2.5, 4.6]
  )
  heat_pump = heat_pump.calibrate_max_heat(
      outdoor_temp_c=[8.3, -8.3, -15.0], max_heat_btu_per_h=[20_000, 16_000, 14_000]
  )
  heat_pump.compute_max_heat(outdoor_temp_c=-20.0)
  heat_pump.run_at_load(load_btu_per_h=10_000, outdoor_temp_c=-12.0)
  heat_pump.run_at_speed(speed=0.5, outdoor_temp_c=-12.0)

Numeric arguments may be scalars or arrays, and are broadcast together.
"""

import dataclasses
from typing import NamedTuple

import numpy as np
from scipy import optimize

from model import cycle
from model.units import BTU_PER_KWH

NOMINAL_OUTDOOR_TEMP_C = 8.3
DEFAULT_INDOOR_TEMP_C = 21.0

# Median of 13 lab-tested units, from `python -m model.calibrate`.
GENERIC_CONSTANTS = cycle.UnitConstants(
    indoor_coil_conductance=0.1333,
    outdoor_coil_conductance=0.2086,
    work_factor=2.034,
    standby_power=0.0121,
    work_loss=0.7599,
    flow_loss=0.4836,
)
# How much the logarithm of each constant varies between those units. This is
# what lets a unit be calibrated from only a few tests.
GENERIC_LOG_SPREAD = np.array([0.12, 0.59, 0.19, 0.55, 0.63, 0.91])

# Median full airflow of the same units, equal to 342 cfm per 12,000 Btu/h.
_TYPICAL_AIRFLOW_M3_PER_H_PER_BTU_PER_H = 0.048357
# Density times specific heat of standard air, in Btu/h per K for each m3/h.
_AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H = 1.1441

# Automatic fan: airflow against heat output, both as fractions of the maximum.
# Medians of the lab tests.
_AUTO_FAN_HEAT_FRACTIONS = (0.4, 0.7)
_AUTO_FAN_AIRFLOW_FRACTIONS = (0.65, 1.0)

# Top compressor speed relative to nominal speed. Median of 251 products, from
# `python -m model.makers`. Products differ widely, so prefer
# calibrate_max_heat().
_TYPICAL_TOP_SPEED_TEMPS_C = (-15.0, -8.33, 8.3)
_TYPICAL_TOP_SPEED_FRACTIONS = (1.25, 1.17, 1.0)

# Performance with frost and defrosting, relative to a clean coil. The values at
# 1 C are rounded from 22 tests in damp air (https://doi.org/10.2172/1905425). The
# value at -10 C is an average COP loss at seven homes
# (https://docs.nlr.gov/docs/fy15osti/63913.pdf), also applied to heat.
_FROST_TEMPS_C = (-10.0, 1.0, 4.0)
_FROST_COP_FACTORS = (0.973, 0.95, 1.0)
_FROST_HEAT_FACTORS = (0.973, 0.96, 1.0)

# Fractional COP loss as the running time approaches zero, for a unit cycling on
# and off. Midpoint of two measurements (https://doi.org/10.2172/1219231).
_CYCLING_LOSS = 0.36

# Expected calibration errors, as standard deviations of the logarithm. The
# errors follow a Student's t distribution so that outliers carry less weight.
_COP_ERROR_SCALE = 0.04
_SPEED_ERROR_SCALE = 0.05
_ERROR_DEGREES_OF_FREEDOM = 9

_MAX_HEAT_FRACTION = 3.0
_HEAT_BISECTION_STEPS = 22


class OperatingPoint(NamedTuple):
    """Performance under given conditions.

    Attributes:
        heat_btu_per_h: Heat delivered.
        power_kw: Electricity used.
        cop: Heat delivered divided by electricity used, in the same unit. NaN when off.
        unmet_load_btu_per_h: Load beyond what the heat pump can deliver.
    """

    heat_btu_per_h: np.ndarray
    power_kw: np.ndarray
    cop: np.ndarray
    unmet_load_btu_per_h: np.ndarray


@dataclasses.dataclass(frozen=True)
class HeatPump:
    """One outdoor unit and the indoor unit connected to it.

    Attributes:
        nominal_heat_btu_per_h: Maximum heat output at 8.3 C (47 F). Data sheets call
            this the maximum capacity, as distinct from the rated capacity.
        min_heat_fraction: Lowest continuous heat output, as a fraction of
            nominal heat. The unit cycles on and off below this.
        constants: Physical constants, usually set by calibrate_to_tests().
        full_airflow_m3_per_h: Highest indoor airflow. None assumes a typical
            value for the size of the unit.
        nominal_speed: Compressor speed that delivers the nominal heat. Any unit
            will do. The default of 1 makes all speeds relative.
        top_speed_temps_c: Outdoor temperatures for top_speed_fractions, in
            increasing order.
        top_speed_fractions: Fastest the compressor runs at those temperatures,
            as fractions of nominal speed. Interpolated between temperatures and
            constant beyond them. Usually set by calibrate_max_heat().
        shutoff_temp_c: Outdoor temperature below which the unit turns off.
        has_frost_losses: Whether to include losses from frost and defrosting.
    """

    nominal_heat_btu_per_h: float
    min_heat_fraction: float = 0.13
    constants: cycle.UnitConstants = GENERIC_CONSTANTS
    full_airflow_m3_per_h: float | None = None
    nominal_speed: float = 1.0
    top_speed_temps_c: tuple[float, ...] = _TYPICAL_TOP_SPEED_TEMPS_C
    top_speed_fractions: tuple[float, ...] = _TYPICAL_TOP_SPEED_FRACTIONS
    shutoff_temp_c: float = -25.0
    has_frost_losses: bool = True

    def __post_init__(self):
        if self.nominal_heat_btu_per_h <= 0:
            raise ValueError("nominal_heat_btu_per_h must be positive.")
        if not 0 < self.min_heat_fraction <= 1:
            raise ValueError("min_heat_fraction must be above 0 and at most 1.")
        if self.full_airflow_m3_per_h is not None and self.full_airflow_m3_per_h <= 0:
            raise ValueError("full_airflow_m3_per_h must be positive.")
        if self.nominal_speed <= 0 or min(self.top_speed_fractions) <= 0:
            raise ValueError("Compressor speeds must be positive.")
        if len(self.top_speed_temps_c) != len(self.top_speed_fractions):
            raise ValueError("top_speed_temps_c and top_speed_fractions must have the same length.")
        if np.any(np.diff(self.top_speed_temps_c) <= 0):
            raise ValueError("top_speed_temps_c must be increasing.")

    def run_at_load(
        self, load_btu_per_h, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C, airflow_fraction=None
    ) -> OperatingPoint:
        """Computes performance while meeting a heating load.

        Args:
            load_btu_per_h: Heat wanted. Infinity runs the unit at maximum output.
            outdoor_temp_c: Outdoor air temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.
            airflow_fraction: Indoor airflow as a fraction of full airflow. None
                lets the fan follow the heat output.

        Returns:
            Performance including frost and cycling losses. Heat output is
            limited to the maximum, and the rest is reported as unmet load.

        Raises:
            ValueError: A load is negative.
        """
        load_btu_per_h, outdoor_temp_c, indoor_temp_c = _broadcast(load_btu_per_h, outdoor_temp_c, indoor_temp_c)
        if np.any(load_btu_per_h < 0):
            raise ValueError("load_btu_per_h must not be negative.")

        max_heat_btu_per_h = self.compute_max_heat(outdoor_temp_c, indoor_temp_c)
        heat_btu_per_h = np.minimum(load_btu_per_h, max_heat_btu_per_h)
        is_on = heat_btu_per_h > 0

        # Below its minimum output the unit runs at that minimum part of the
        # time.
        min_heat_btu_per_h = self.min_heat_fraction * self.nominal_heat_btu_per_h
        min_heat_btu_per_h = np.where(
            max_heat_btu_per_h > 0, np.minimum(min_heat_btu_per_h, max_heat_btu_per_h), min_heat_btu_per_h
        )
        running_heat_btu_per_h = np.maximum(heat_btu_per_h, min_heat_btu_per_h)
        running_time_fraction = np.minimum(heat_btu_per_h / min_heat_btu_per_h, 1.0)

        cop = self.compute_steady_cop(running_heat_btu_per_h, outdoor_temp_c, indoor_temp_c, airflow_fraction)
        cop *= 1 - _CYCLING_LOSS * (1 - running_time_fraction)
        if self.has_frost_losses:
            cop *= np.interp(outdoor_temp_c, _FROST_TEMPS_C, _FROST_COP_FACTORS)
        cop = np.where(is_on, cop, np.nan)

        power_kw = np.divide(heat_btu_per_h, cop * BTU_PER_KWH, out=np.zeros_like(heat_btu_per_h), where=is_on)
        return OperatingPoint(
            heat_btu_per_h=heat_btu_per_h,
            power_kw=power_kw,
            cop=cop,
            unmet_load_btu_per_h=load_btu_per_h - heat_btu_per_h,
        )

    def run_at_speed(
        self, speed, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C, airflow_fraction=None
    ) -> OperatingPoint:
        """Computes performance at a fixed compressor speed.

        Args:
            speed: Compressor speed, in the same unit as nominal_speed.
            outdoor_temp_c: Outdoor air temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.
            airflow_fraction: Indoor airflow as a fraction of full airflow. None
                lets the fan follow the heat output.

        Returns:
            Steady performance with a clean coil. There is no unmet load.

        Raises:
            ValueError: A speed is not positive.
        """
        speed, outdoor_temp_c, indoor_temp_c = _broadcast(speed, outdoor_temp_c, indoor_temp_c)
        if np.any(speed <= 0):
            raise ValueError("speed must be positive.")

        # The speed needed always rises with heat output, so bisect on heat.
        lower_heat_fraction = np.zeros_like(speed)
        upper_heat_fraction = np.full_like(speed, _MAX_HEAT_FRACTION)
        for _ in range(_HEAT_BISECTION_STEPS):
            middle = (lower_heat_fraction + upper_heat_fraction) / 2
            speed_needed = self.compute_required_speed(
                middle * self.nominal_heat_btu_per_h, outdoor_temp_c, indoor_temp_c, airflow_fraction
            )
            is_too_slow = speed_needed < speed
            lower_heat_fraction = np.where(is_too_slow, middle, lower_heat_fraction)
            upper_heat_fraction = np.where(is_too_slow, upper_heat_fraction, middle)

        heat_fraction = (lower_heat_fraction + upper_heat_fraction) / 2
        power_fraction = self._solve_cycle(
            heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction
        ).power_fraction
        return OperatingPoint(
            heat_btu_per_h=heat_fraction * self.nominal_heat_btu_per_h,
            power_kw=power_fraction * self.nominal_heat_btu_per_h / BTU_PER_KWH,
            cop=heat_fraction / power_fraction,
            unmet_load_btu_per_h=np.zeros_like(heat_fraction),
        )

    def compute_max_heat(self, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C) -> np.ndarray:
        """Computes the most heat the unit can deliver.

        Args:
            outdoor_temp_c: Outdoor air temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.

        Returns:
            Maximum heat output in Btu/h, including frost losses. Zero below the
            shutoff temperature.
        """
        outdoor_temp_c = np.asarray(outdoor_temp_c, dtype=float)
        top_speed = self.nominal_speed * np.interp(outdoor_temp_c, self.top_speed_temps_c, self.top_speed_fractions)
        max_heat_btu_per_h = self.run_at_speed(top_speed, outdoor_temp_c, indoor_temp_c).heat_btu_per_h
        if self.has_frost_losses:
            max_heat_btu_per_h = max_heat_btu_per_h * np.interp(outdoor_temp_c, _FROST_TEMPS_C, _FROST_HEAT_FACTORS)
        return np.where(outdoor_temp_c >= self.shutoff_temp_c, max_heat_btu_per_h, 0.0)

    def compute_cop(
        self, outdoor_temp_c, load_btu_per_h=np.inf, indoor_temp_c=DEFAULT_INDOOR_TEMP_C, airflow_fraction=None
    ) -> np.ndarray:
        """Computes COP at a load, or at maximum output if none is given.

        See run_at_load() for the arguments.

        Returns:
            COP including frost and cycling losses. NaN when off.
        """
        return self.run_at_load(load_btu_per_h, outdoor_temp_c, indoor_temp_c, airflow_fraction).cop

    def compute_steady_cop(
        self, heat_btu_per_h, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C, airflow_fraction=None
    ) -> np.ndarray:
        """Computes COP for continuous running with a clean coil.

        This is what laboratories measure. Unlike compute_cop() it has no frost
        or cycling losses, and does not limit the heat output.

        Args:
            heat_btu_per_h: Heat output.
            outdoor_temp_c: Outdoor air temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.
            airflow_fraction: Indoor airflow as a fraction of full airflow. None
                lets the fan follow the heat output.

        Returns:
            Steady COP.
        """
        heat_fraction = np.asarray(heat_btu_per_h, dtype=float) / self.nominal_heat_btu_per_h
        return (
            heat_fraction
            / self._solve_cycle(heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction).power_fraction
        )

    def compute_required_speed(
        self, heat_btu_per_h, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C, airflow_fraction=None
    ) -> np.ndarray:
        """Computes the compressor speed needed for a steady heat output.

        See compute_steady_cop() for the arguments.

        Returns:
            Compressor speed, in the same unit as nominal_speed.
        """
        heat_fraction = np.asarray(heat_btu_per_h, dtype=float) / self.nominal_heat_btu_per_h
        displacement = self._solve_cycle(heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction).displacement
        return displacement / self._compute_nominal_displacement() * self.nominal_speed

    def calibrate_max_heat(self, outdoor_temp_c, max_heat_btu_per_h, indoor_temp_c=DEFAULT_INDOOR_TEMP_C) -> "HeatPump":
        """Sets the top compressor speed from maximum heat outputs.

        Each output is converted to the compressor speed it implies. Speed is
        interpolated between the temperatures given and held constant beyond
        them. Call this after calibrate_to_tests(), because the conversion
        depends on the constants.

        Args:
            outdoor_temp_c: Outdoor air temperatures, in any order.
            max_heat_btu_per_h: Maximum heat output at each temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.

        Returns:
            A copy of this heat pump with the new speed limits.
        """
        outdoor_temps_c = np.atleast_1d(np.asarray(outdoor_temp_c, dtype=float))
        max_heats_btu_per_h = np.atleast_1d(np.asarray(max_heat_btu_per_h, dtype=float))
        order = np.argsort(outdoor_temps_c)
        outdoor_temps_c = outdoor_temps_c[order]
        top_speeds = self.compute_required_speed(max_heats_btu_per_h[order], outdoor_temps_c, indoor_temp_c)
        return dataclasses.replace(
            self,
            top_speed_temps_c=tuple(outdoor_temps_c.tolist()),
            top_speed_fractions=tuple((top_speeds / self.nominal_speed).tolist()),
        )

    def calibrate_to_tests(
        self,
        outdoor_temp_c,
        heat_btu_per_h,
        cop,
        indoor_temp_c=DEFAULT_INDOOR_TEMP_C,
        airflow_fraction=None,
        speed=None,
        prior_constants=GENERIC_CONSTANTS,
        prior_log_spread=GENERIC_LOG_SPREAD,
    ) -> "HeatPump":
        """Fits the physical constants to measured performance.

        Each constant starts from the prior and moves only as far as the tests
        justify, so three tests can be enough. Tests should be steady and free
        of frost, and should cover a range of loads and temperatures.

        Args:
            outdoor_temp_c: Outdoor air temperature in each test.
            heat_btu_per_h: Heat output in each test.
            cop: Measured COP in each test.
            indoor_temp_c: Temperature of the air entering the indoor unit.
            airflow_fraction: Indoor airflow as a fraction of full airflow. None
                assumes the fan follows the heat output.
            speed: Compressor speed in each test, in any unit, with NaN where it
                is unknown. None if it was never measured. Speeds improve the fit
                and also set nominal_speed.
            prior_constants: Expected constants before seeing the tests.
            prior_log_spread: Standard deviation of the logarithm of each
                constant around its expected value.

        Returns:
            A copy of this heat pump with the fitted constants.

        Raises:
            ValueError: A heat output or COP is not positive.
        """
        outdoor_temp_c, heat_btu_per_h, cop, indoor_temp_c = _broadcast(
            np.atleast_1d(outdoor_temp_c), heat_btu_per_h, cop, indoor_temp_c
        )
        if np.any(heat_btu_per_h <= 0) or np.any(cop <= 0):
            raise ValueError("heat_btu_per_h and cop must be positive.")
        speed = np.broadcast_to(np.asarray(np.nan if speed is None else speed, dtype=float), heat_btu_per_h.shape)
        has_speed = np.isfinite(speed)
        heat_fraction = heat_btu_per_h / self.nominal_heat_btu_per_h
        prior_log_constants = np.log(prior_constants)
        prior_log_spread = np.asarray(prior_log_spread)

        def compute_errors(log_constants):
            """Returns the log errors in COP and speed, and the nominal speed."""
            candidate = dataclasses.replace(self, constants=cycle.UnitConstants(*np.exp(log_constants)))
            # pylint: disable=protected-access
            result = candidate._solve_cycle(heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction)
            cop_errors = np.log(heat_fraction / result.power_fraction / cop)
            if not has_speed.any():
                return cop_errors, np.array([]), self.nominal_speed
            speed_fractions = result.displacement / candidate._compute_nominal_displacement()
            # The nominal speed that best matches the measured speeds.
            log_speed_ratios = np.log(speed_fractions[has_speed] / speed[has_speed])
            typical_log_ratio = np.median(log_speed_ratios)
            return (cop_errors, log_speed_ratios - typical_log_ratio, float(np.exp(-typical_log_ratio)))

        def compute_residuals(log_constants):
            cop_errors, speed_errors, _ = compute_errors(log_constants)
            scaled_errors = np.concatenate([cop_errors / _COP_ERROR_SCALE, speed_errors / _SPEED_ERROR_SCALE])
            prior_errors = (log_constants - prior_log_constants) / prior_log_spread
            return np.concatenate([_reduce_outliers(scaled_errors), prior_errors])

        solution = optimize.least_squares(
            compute_residuals,
            prior_log_constants,
            x_scale=np.maximum(prior_log_spread, 0.05),
            max_nfev=25,
            ftol=1e-5,
            xtol=1e-4,
        )
        _, _, nominal_speed = compute_errors(solution.x)
        return dataclasses.replace(
            self, constants=cycle.UnitConstants(*np.exp(solution.x).tolist()), nominal_speed=nominal_speed
        )

    def _solve_cycle(self, heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction) -> cycle.CycleResult:
        """Solves the cycle for heat given as a fraction of nominal heat."""
        if airflow_fraction is None:
            airflow_fraction = np.interp(heat_fraction, _AUTO_FAN_HEAT_FRACTIONS, _AUTO_FAN_AIRFLOW_FRACTIONS)
        airflow_fraction = np.asarray(airflow_fraction, dtype=float)
        if self.full_airflow_m3_per_h is None:
            airflow_per_btu_per_h = _TYPICAL_AIRFLOW_M3_PER_H_PER_BTU_PER_H
        else:
            airflow_per_btu_per_h = self.full_airflow_m3_per_h / self.nominal_heat_btu_per_h
        return cycle.solve_cycle(
            self.constants,
            heat_fraction,
            np.asarray(outdoor_temp_c, dtype=float),
            indoor_temp_c,
            airflow_fraction,
            air_capacity_rate=(_AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H * airflow_per_btu_per_h * airflow_fraction),
        )

    def _compute_nominal_displacement(self) -> np.ndarray:
        """Returns the displacement that delivers the nominal heat."""
        return self._solve_cycle(
            np.array(1.0), NOMINAL_OUTDOOR_TEMP_C, DEFAULT_INDOOR_TEMP_C, airflow_fraction=1.0
        ).displacement


def _broadcast(*values):
    """Converts values to float arrays of one common shape."""
    return np.broadcast_arrays(*(np.asarray(value, dtype=float) for value in values))


def _reduce_outliers(scaled_errors):
    """Shrinks large errors, so their squares sum to a Student's t likelihood."""
    return np.sign(scaled_errors) * np.sqrt(
        _ERROR_DEGREES_OF_FREEDOM * np.log1p(scaled_errors**2 / _ERROR_DEGREES_OF_FREEDOM)
    )
