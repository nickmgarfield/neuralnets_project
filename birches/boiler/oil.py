"""Oil boilers.

A boiler loses heat through its jacket and flue for as long as it is hot, even when the house needs none. Its real
efficiency therefore drops at low load, often well below the number on the label. See docs/oil-boiler-model.md.

Typical usage example:

  boiler = OilBoiler.from_inspection(
      nominal_heat_btu_per_h=100_000, combustion_efficiency=0.84, control=BoilerControl.KEPT_WARM
  )
  result = boiler.run_at_load(load_btu_per_h=14_000)
  gallons_per_hour = result.fuel_btu_per_h / OIL.btu_per_unit

Arguments can be numbers or arrays, which are broadcast together. Efficiencies are based on the higher heating value of
the fuel, as US ratings are.
"""

import dataclasses
import enum

import numpy as np
from scipy import optimize

from birches.boiler.base import DESIGN_WATER_TEMP_F, Boiler, check_water_temp
from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_convergence, check_not_negative, check_positive, warn_of_poor_fit
from birches.fuel import OIL, Fuel
from birches.heater import RATING_ROOM_TEMP_F

# Medians of the laboratory tests, from `python -m studies.validate_boiler`.
_COMBUSTION_TO_STEADY_LOSS = 0.047
_TYPICAL_STEADY_EFFICIENCY = 0.792
_TYPICAL_IDLE_LOSS_FRACTIONS = {"kept_warm": 0.0175, "cold_start": 0.0045, "tank": 0.0060}

# Typical calibration error. Tests that miss by much more are treated as outliers.
_CALIBRATION_ERROR_SCALE = 0.03
# Allowed range of the calibrated steady-state efficiency and idle loss.
_STEADY_EFFICIENCY_RANGE = (0.3, 1.0)
_IDLE_LOSS_RANGE = (1e-4, 0.2)
# Tests may exceed the nominal heat output by this much, because burner output varies. In the laboratory it varied by
# 5%.
_NOMINAL_HEAT_TOLERANCE = 0.10
# To separate idle loss from steady-state efficiency, the heat outputs of the tests must differ by at least this
# fraction of the nominal output.
_LEAST_HEAT_RANGE = 0.10


class BoilerControl(enum.Enum):
    """What the boiler does between calls for heat.

    Attributes:
        KEPT_WARM: Stays hot all year. Every boiler with a tankless coil for hot water works this way.
        COLD_START: Cools down between calls, or sends its leftover heat to the house or a hot water tank.
        TANK: A water heater used for space heating, or a boiler with an insulated storage tank.
    """

    KEPT_WARM = "kept_warm"
    COLD_START = "cold_start"
    TANK = "tank"


@dataclasses.dataclass(frozen=True, kw_only=True)
class OilBoiler(Boiler):
    """An oil boiler.

    If you know the efficiency on the service tag, use from_inspection(). If you have measured fuel use at two or more
    loads, use calibrate_to_tests().

    Attributes:
        nominal_heat_btu_per_h: Heat output with the burner running continuously. Labels call this the DOE heating
            capacity.
        steady_efficiency: Steady-state efficiency with the burner running continuously, after flue and jacket losses.
        water_temp_f: Boiler water temperature. An outdoor reset control lowers this in mild weather.
        idle_loss_fraction: Fuel needed to keep the boiler hot with no load. See Boiler for this and the remaining
            attributes.

    Example:
        >>> boiler = OilBoiler.from_inspection(100_000, combustion_efficiency=0.84, control=BoilerControl.KEPT_WARM)
        >>> result = boiler.run_at_load(20_000)
        >>> round(float(result.fuel_efficiency), 2)
        0.74
    """

    steady_efficiency: float = _TYPICAL_STEADY_EFFICIENCY
    water_temp_f: float = DESIGN_WATER_TEMP_F
    idle_loss_fraction: float = _TYPICAL_IDLE_LOSS_FRACTIONS["kept_warm"]

    def __post_init__(self) -> None:
        super().__post_init__()
        check_water_temp(water_temp_f=self.water_temp_f)
        if not 0 < self.steady_efficiency <= 1:
            raise ValueError("steady_efficiency must be above 0 and at most 1.")

    @property
    def fuel(self) -> Fuel:
        """Fuel the boiler burns."""
        return OIL

    @property
    def supply_water_temp_f(self) -> float:
        """Temperature of the water leaving the boiler for the house."""
        return self.water_temp_f

    @classmethod
    def from_inspection(
        cls, nominal_heat_btu_per_h: float, combustion_efficiency: float, control: BoilerControl
    ) -> "OilBoiler":
        """Creates a boiler from its label and service tag.

        Args:
            nominal_heat_btu_per_h (float): Heat output from the label.
            combustion_efficiency (float): Combustion efficiency from the last service, as a fraction.
            control (BoilerControl): What the boiler does between calls for heat.

        Returns:
            OilBoiler: A boiler with typical jacket and idle losses for its type of control.
        """
        return cls(
            nominal_heat_btu_per_h=nominal_heat_btu_per_h,
            steady_efficiency=combustion_efficiency - _COMBUSTION_TO_STEADY_LOSS,
            idle_loss_fraction=_TYPICAL_IDLE_LOSS_FRACTIONS[control.value],
        )

    def compute_test_errors(self, *, heat_btu_per_h: Numbers, fuel_btu_per_h: Numbers) -> np.ndarray:
        """Computes the error of the model on measured fuel use: predicted divided by measured, minus 1.

        After calibration, expect errors of a few percent.

        Args:
            heat_btu_per_h (float | np.ndarray): Average heat output in each test, including hot water.
            fuel_btu_per_h (float | np.ndarray): Average fuel use in each test.

        Returns:
            np.ndarray: Error of each test as a fraction. Positive means the model overestimates fuel use.
        """
        heat_fraction = np.asarray(heat_btu_per_h, dtype=float) / self.nominal_heat_btu_per_h
        # run_at_load() stops at the nominal output, but some tests ran slightly above it.
        fuel_fraction = self._compute_fuel_fraction(heat_fraction, RATING_ROOM_TEMP_F)
        return fuel_fraction * self.nominal_fuel_btu_per_h / np.asarray(fuel_btu_per_h, dtype=float) - 1

    def calibrate_to_tests(self, *, heat_btu_per_h: Numbers, fuel_btu_per_h: Numbers) -> "OilBoiler":
        """Fits the steady-state efficiency and idle loss to measured fuel use.

        Args:
            heat_btu_per_h (float | np.ndarray): Average heat output in each test, including hot water. 0 for an idle
                test. You need at least two tests at clearly different outputs, such as idle and full fire.
            fuel_btu_per_h (float | np.ndarray): Average fuel use in each test.

        Returns:
            OilBoiler: A copy of this boiler with the fitted values.

        Raises:
            ValueError: There are fewer than two tests, their outputs are too similar, or a test is physically
                impossible or above the nominal output.
            RuntimeError: The fit did not converge.

        Warns:
            CalibrationWarning: The fitted boiler still misses the tests by a lot. See compute_test_errors().
        """
        heat_btu_per_h, fuel_btu_per_h = broadcast_floats(heat_btu_per_h, fuel_btu_per_h)
        if heat_btu_per_h.size < 2:
            raise ValueError("At least two tests are needed.")
        check_not_negative(heat_btu_per_h=heat_btu_per_h)
        check_positive(fuel_btu_per_h=fuel_btu_per_h)
        if np.any(heat_btu_per_h >= fuel_btu_per_h):
            raise ValueError("A boiler cannot give more heat than its fuel holds. Check the units and heating value.")
        if np.max(heat_btu_per_h) > (1 + _NOMINAL_HEAT_TOLERANCE) * self.nominal_heat_btu_per_h:
            raise ValueError(
                f"A test gave {np.max(heat_btu_per_h):,.0f} Btu/h, more than the nominal heat of "
                f"{self.nominal_heat_btu_per_h:,.0f} Btu/h. Correct nominal_heat_btu_per_h first."
            )
        if np.ptp(heat_btu_per_h) < _LEAST_HEAT_RANGE * self.nominal_heat_btu_per_h:
            raise ValueError("The tests need clearly different heat outputs, such as an idle and a steady test.")

        def create_candidate(parameters: np.ndarray) -> "OilBoiler":
            steady_efficiency, log_idle_loss_fraction = parameters
            return dataclasses.replace(
                self, steady_efficiency=steady_efficiency, idle_loss_fraction=np.exp(log_idle_loss_fraction)
            )

        solution = optimize.least_squares(
            lambda parameters: np.log(
                1
                + create_candidate(parameters).compute_test_errors(
                    heat_btu_per_h=heat_btu_per_h, fuel_btu_per_h=fuel_btu_per_h
                )
            ),
            x0=(
                np.clip(self.steady_efficiency, *_STEADY_EFFICIENCY_RANGE),
                np.log(np.clip(self.idle_loss_fraction, *_IDLE_LOSS_RANGE)),
            ),
            bounds=tuple(zip(_STEADY_EFFICIENCY_RANGE, np.log(_IDLE_LOSS_RANGE), strict=True)),
            loss="soft_l1",
            f_scale=_CALIBRATION_ERROR_SCALE,
        )
        check_convergence(solution)
        calibrated = create_candidate(solution.x.tolist())
        warn_of_poor_fit(calibrated.compute_test_errors(heat_btu_per_h=heat_btu_per_h, fuel_btu_per_h=fuel_btu_per_h))
        return calibrated
