"""Steady vapour-compression cycle of a heat pump in heating mode.

Refrigerant evaporates in the outdoor coil, is compressed, and condenses in the
indoor coil. Given the heat to deliver, solve_cycle() finds the electricity and
the compressor displacement that are needed.

Everything is expressed per unit of nominal heat, which is the unit's maximum
output at 8.3 C (47 F), so one set of equations covers every size of unit.
docs/heat-pump-model.md derives the equations and gives the evidence for them.
"""

from typing import NamedTuple

import numpy as np

from model import refrigerant

# Compressor losses are quoted at this ratio of condensing to evaporating
# pressure, and grow with its cube. The cube is empirical.
_REFERENCE_PRESSURE_RATIO = 6.0
_PRESSURE_RATIO_EXPONENT = 3

# These bounds only matter far outside the conditions the model was fitted to.
_MIN_OUTDOOR_HEAT_SHARE = 0.2
_MIN_TEMP_LIFT_K = 3.0

_MAX_SOLVER_STEPS = 60
_SOLVER_TOLERANCE = 1e-6


class UnitConstants(NamedTuple):
    """What makes one heat pump different from another.

    Attributes:
        indoor_coil_conductance: Heat transfer conductance of the indoor coil at
            full airflow, per unit of nominal heat, in 1/K.
        outdoor_coil_conductance: The same for the outdoor coil, including the
            effect of its fan.
        work_factor: Compressor electricity divided by ideal work, at a low
            pressure ratio.
        standby_power: Constant draw of fans and electronics, as a fraction of
            nominal heat.
        work_loss: Fractional increase in compressor work at a pressure ratio
            of 6.
        flow_loss: Fractional increase in the compressor speed needed at a
            pressure ratio of 6.
    """

    indoor_coil_conductance: float
    outdoor_coil_conductance: float
    work_factor: float
    standby_power: float
    work_loss: float
    flow_loss: float


class CycleResult(NamedTuple):
    """Solution of the cycle.

    Attributes:
        power_fraction: Electricity used, as a fraction of nominal heat.
        displacement: Suction volume the compressor must sweep per unit of time.
            Proportional to compressor speed. Only ratios are meaningful.
    """

    power_fraction: np.ndarray
    displacement: np.ndarray


def solve_cycle(
    constants: UnitConstants, heat_fraction, outdoor_temp_c, indoor_temp_c, airflow_fraction, air_capacity_rate
) -> CycleResult:
    """Finds the electricity and displacement needed to deliver heat.

    Args:
        constants: Constants of the heat pump.
        heat_fraction: Heat to deliver, as a fraction of nominal heat.
        outdoor_temp_c: Outdoor air temperature.
        indoor_temp_c: Temperature of the air entering the indoor unit.
        airflow_fraction: Indoor airflow, as a fraction of full airflow.
        air_capacity_rate: Mass flow times specific heat of the indoor air, per
            unit of nominal heat, in 1/K.

    Returns:
        The electricity and compressor displacement at steady state.
    """
    conductance = constants.indoor_coil_conductance * np.sqrt(airflow_fraction)
    effectiveness = 1 - np.exp(-conductance / air_capacity_rate)
    ideal_condensing_temp_c = indoor_temp_c + heat_fraction / (effectiveness * air_capacity_rate)

    def run_compressor(assumed_work):
        """Returns the work and displacement needed if work were as assumed."""
        outdoor_heat = np.maximum(heat_fraction - assumed_work, _MIN_OUTDOOR_HEAT_SHARE * heat_fraction)
        evaporating_temp_c = np.clip(
            outdoor_temp_c - outdoor_heat / constants.outdoor_coil_conductance, *refrigerant.EVAPORATING_RANGE_C
        )
        condensing_temp_c = np.clip(
            np.maximum(ideal_condensing_temp_c, evaporating_temp_c + _MIN_TEMP_LIFT_K), *refrigerant.CONDENSING_RANGE_C
        )
        refrigerant_flow = outdoor_heat / (
            refrigerant.suction_enthalpy(evaporating_temp_c) - refrigerant.liquid_enthalpy(condensing_temp_c)
        )
        pressure_ratio = refrigerant.saturation_pressure(condensing_temp_c) / refrigerant.saturation_pressure(
            evaporating_temp_c
        )
        loss_scale = (pressure_ratio / _REFERENCE_PRESSURE_RATIO) ** _PRESSURE_RATIO_EXPONENT

        work = (
            refrigerant_flow
            * refrigerant.isentropic_work(evaporating_temp_c, condensing_temp_c)
            * constants.work_factor
            * (1 + constants.work_loss * loss_scale)
        )
        displacement = (
            refrigerant_flow / refrigerant.suction_density(evaporating_temp_c) * (1 + constants.flow_loss * loss_scale)
        )
        return work, displacement

    shape = np.broadcast(heat_fraction, outdoor_temp_c, ideal_condensing_temp_c).shape
    compressor_work, displacement = _solve_compressor_work(run_compressor, shape)
    return CycleResult(power_fraction=compressor_work + constants.standby_power, displacement=displacement)


def _solve_compressor_work(run_compressor, shape):
    """Finds the compressor work that is consistent with itself.

    The work depends on the evaporating temperature, which depends on the heat
    drawn from outdoors, which depends on the work. Assuming more work means less
    heat from outdoors, a warmer evaporator and less work needed. The surplus
    (work needed minus work assumed) therefore always falls as the assumed work
    rises, and has a single root between zero and the work needed at zero.

    This uses regula falsi with the Illinois modification, which keeps the root
    bracketed. Simple repeated substitution can oscillate forever in cold
    weather.

    Args:
        run_compressor: Function from assumed work to a tuple of needed work and
            displacement.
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
        if np.all(np.abs(surplus) <= _SOLVER_TOLERANCE * upper_work):
            break

        # Replace the bound on the same side of the root. If that side has moved
        # twice running, halve the surplus of the other so that it moves too.
        is_below_root = surplus > 0
        upper_surplus = np.where(is_below_root, np.where(was_below_root, upper_surplus / 2, upper_surplus), surplus)
        lower_surplus = np.where(is_below_root, surplus, np.where(was_above_root, lower_surplus / 2, lower_surplus))
        lower_work = np.where(is_below_root, work, lower_work)
        upper_work = np.where(is_below_root, upper_work, work)
        was_below_root = is_below_root
        was_above_root = ~is_below_root
    return work, displacement
