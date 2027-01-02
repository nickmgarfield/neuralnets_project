"""The vapor-compression cycle of a heat pump in heating mode.

Refrigerant evaporates in the outdoor coil, gets compressed, and condenses in the indoor coil. Given the heat to
deliver, solve_cycle() finds the electricity use and the compressor displacement.

All quantities are per unit of nominal heat, the unit's maximum output at 47 F, so the same equations work for a heat
pump of any size. docs/heat-pump-model.md derives the equations.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from birches.heat_pump import refrigerant

# Compressor losses are given at this ratio of condensing to evaporating pressure, and grow with its cube. The cube is
# an empirical fit.
_REFERENCE_PRESSURE_RATIO = 6.0
_PRESSURE_RATIO_EXPONENT = 3

# These limits only matter far outside the conditions the model was fitted to.
_MIN_OUTDOOR_HEAT_SHARE = 0.2
_MIN_TEMP_LIFT_F = 5.0

_MAX_SOLVER_STEPS = 60
_SOLVER_TOLERANCE = 1e-6


class HeatPumpConstants(NamedTuple):
    """The constants that describe one heat pump. HeatPump.calibrate_to_tests() fits them to test data.

    Attributes:
        indoor_coil_conductance: Heat transfer of the indoor coil at full airflow, per unit of nominal heat, per F.
        outdoor_coil_conductance: The same for the outdoor coil, including its fan.
        work_factor: Compressor electricity divided by ideal work, at a low pressure ratio.
        standby_power: Constant draw of fans and electronics, as a fraction of nominal heat.
        work_loss: Fractional increase in compressor work at a pressure ratio of 6.
        flow_loss: Fractional increase in the required compressor speed at a pressure ratio of 6.
    """

    indoor_coil_conductance: float
    outdoor_coil_conductance: float
    work_factor: float
    standby_power: float
    work_loss: float
    flow_loss: float


class CycleResult(NamedTuple):
    """Steady-state solution of the cycle.

    Attributes:
        power_fraction: Electricity use, as a fraction of nominal heat.
        displacement: Suction volume the compressor must pump per unit of time. Proportional to compressor speed, and
            only meaningful as a ratio.
    """

    power_fraction: np.ndarray
    displacement: np.ndarray


def solve_cycle(
    constants: HeatPumpConstants,
    *,
    heat_fraction: np.ndarray,
    outdoor_temp_f: np.ndarray,
    room_temp_f: np.ndarray,
    airflow_fraction: np.ndarray,
    air_capacity_rate: np.ndarray,
) -> CycleResult:
    """Finds the electricity use and compressor displacement needed to deliver a given amount of heat.

    Args:
        constants (HeatPumpConstants): Constants of the heat pump.
        heat_fraction (np.ndarray): Heat to deliver, as a fraction of nominal heat.
        outdoor_temp_f (np.ndarray): Outdoor air temperature.
        room_temp_f (np.ndarray): Temperature of the air entering the indoor unit.
        airflow_fraction (np.ndarray): Indoor airflow, as a fraction of full airflow.
        air_capacity_rate (np.ndarray): Mass flow times specific heat of the indoor air, per unit of nominal heat, per
            F.

    Returns:
        CycleResult: Electricity use and compressor displacement at steady state.

    Raises:
        RuntimeError: The solver did not converge. This doesn't happen for realistic heat pumps and weather.
    """
    conductance = constants.indoor_coil_conductance * np.sqrt(airflow_fraction)
    effectiveness = 1 - np.exp(-conductance / air_capacity_rate)
    ideal_condensing_temp_f = room_temp_f + heat_fraction / (effectiveness * air_capacity_rate)

    def run_compressor(assumed_work: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the work and displacement required if the compressor did the assumed work."""
        outdoor_heat = np.maximum(heat_fraction - assumed_work, _MIN_OUTDOOR_HEAT_SHARE * heat_fraction)
        evaporating_temp_f = np.clip(
            outdoor_temp_f - outdoor_heat / constants.outdoor_coil_conductance, *refrigerant.EVAPORATING_RANGE_F
        )
        condensing_temp_f = np.clip(
            np.maximum(ideal_condensing_temp_f, evaporating_temp_f + _MIN_TEMP_LIFT_F), *refrigerant.CONDENSING_RANGE_F
        )
        refrigerant_flow = outdoor_heat / (
            refrigerant.compute_suction_enthalpy(evaporating_temp_f)
            - refrigerant.compute_liquid_enthalpy(condensing_temp_f)
        )
        pressure_ratio = refrigerant.compute_saturation_pressure(
            condensing_temp_f
        ) / refrigerant.compute_saturation_pressure(evaporating_temp_f)
        loss_scale = (pressure_ratio / _REFERENCE_PRESSURE_RATIO) ** _PRESSURE_RATIO_EXPONENT

        work = (
            refrigerant_flow
            * refrigerant.compute_isentropic_work(evaporating_temp_f, condensing_temp_f)
            * constants.work_factor
            * (1 + constants.work_loss * loss_scale)
        )
        displacement = (
            refrigerant_flow
            / refrigerant.compute_suction_density(evaporating_temp_f)
            * (1 + constants.flow_loss * loss_scale)
        )
        return work, displacement

    shape = np.broadcast(heat_fraction, outdoor_temp_f, ideal_condensing_temp_f).shape
    compressor_work, displacement = _solve_compressor_work(run_compressor, shape)
    return CycleResult(power_fraction=compressor_work + constants.standby_power, displacement=displacement)


def _solve_compressor_work(
    run_compressor: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Finds the compressor work at which the cycle is in balance.

    The work depends on the evaporating temperature, which depends on the heat drawn from outdoors, which depends on the
    work. Assuming more work means less heat from outdoors, a warmer evaporator and less work required. The surplus
    (required work minus assumed work) therefore always falls as the assumed work rises, so it has exactly one root,
    between zero and the work required at zero.

    The solver is regula falsi with the Illinois modification, which keeps the root bracketed. Plain fixed-point
    iteration can oscillate forever in cold weather.

    Args:
        run_compressor: Function that maps assumed work to required work and displacement.
        shape: Shape of the arrays to solve for.

    Returns:
        A tuple of the work and the displacement.
    """
    lower_work = np.zeros(shape)
    lower_surplus, _ = run_compressor(lower_work)
    upper_work = lower_surplus.copy()
    upper_surplus = run_compressor(upper_work)[0] - upper_work

    was_below_root = np.zeros(shape, dtype=bool)
    was_above_root = np.zeros(shape, dtype=bool)
    work = upper_work
    for _ in range(_MAX_SOLVER_STEPS):
        # Interpolate linearly between the bounds to where the surplus is zero.
        is_bracket_open = lower_surplus > upper_surplus
        surplus_range = np.where(is_bracket_open, upper_surplus - lower_surplus, 1)
        work = np.where(
            is_bracket_open, (lower_work * upper_surplus - upper_work * lower_surplus) / surplus_range, upper_work
        )
        work_needed, displacement = run_compressor(work)
        surplus = work_needed - work
        # Written this way so that a NaN, which never converges, doesn't hold up the other elements.
        if not np.any(np.abs(surplus) > _SOLVER_TOLERANCE * upper_work):
            break

        # Replace the bound on the same side of the root. If that side has moved twice in a row, halve the other side's
        # surplus so that it moves too.
        is_below_root = surplus > 0
        upper_surplus = np.where(is_below_root, np.where(was_below_root, upper_surplus / 2, upper_surplus), surplus)
        lower_surplus = np.where(is_below_root, surplus, np.where(was_above_root, lower_surplus / 2, lower_surplus))
        lower_work = np.where(is_below_root, work, lower_work)
        upper_work = np.where(is_below_root, upper_work, work)
        was_below_root = is_below_root
        was_above_root = ~is_below_root
    else:
        raise RuntimeError("The heat pump cycle did not converge. Check the arguments.")
    return work, displacement
