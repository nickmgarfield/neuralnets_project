"""Calibrates the model to laboratory tests of 13 heat pumps.

Running `python -m studies.calibrate_heat_pump` prints the constants of each unit, and the
GENERIC_CONSTANTS and GENERIC_LOG_SPREAD used in heat_pump.py.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from birches.common.units import BTU_PER_KWH
from birches.heat_pump import HeatPump, HeatPumpConstants
from studies import load_table

# Low enough that no laboratory test counts as cycling.
_NO_CYCLING_HEAT_FRACTION = 0.01

# Rough textbook values, used only for the first pass over the units: 60 to 70%
# isentropic efficiency, and coils within about 10 F of the air at part load.
_TEXTBOOK_CONSTANTS = HeatPumpConstants(
    indoor_coil_conductance=0.083,
    outdoor_coil_conductance=0.067,
    work_factor=1.3,
    standby_power=0.02,
    work_loss=0.05,
    flow_loss=0.3,
)
_TEXTBOOK_LOG_SPREAD = np.array([0.5, 0.5, 0.25, 0.8, 1.0, 1.0])

# Calibrated units look more alike than they are, because each is pulled toward
# the same prior. This widens the spread to compensate.
_SPREAD_INFLATION = 1.2
_LOG_SPREAD_LIMITS = (0.08, 1.0)
_POPULATION_PASSES = 3


class Population(NamedTuple):
    """Typical constants of a group of heat pumps, and how much they vary between units.

    Attributes:
        constants: Median constants.
        log_spread: Standard deviation of the logarithm of each constant.
        heat_pumps: Calibrated heat pumps, by unit name.
    """

    constants: HeatPumpConstants
    log_spread: np.ndarray
    heat_pumps: dict[str, HeatPump]


def load_lab_tests(steady_only: bool = True) -> pd.DataFrame:
    """Loads the laboratory tests.

    Args:
        steady_only (bool): Whether to leave out tests with frost, defrosting or faults.

    Returns:
        pd.DataFrame: One row per test, including the nominal heat and full airflow of its unit.
    """
    tests = load_table("lab_heating_tests.csv")
    is_steady = tests["steady"] == 1
    is_near_nominal_temp = tests["outdoor_temp_f"].between(40, 50)
    unit_sizes = (
        tests[is_steady & is_near_nominal_temp]
        .groupby("unit")
        .agg(nominal_heat_btu_per_h=("heat_btu_per_h", "max"), full_airflow_cfm=("airflow_scfm", "max"))
    )
    tests = tests.join(unit_sizes, on="unit")
    tests["airflow_fraction"] = tests["airflow_scfm"] / tests["full_airflow_cfm"]
    return tests[is_steady].reset_index(drop=True) if steady_only else tests


def create_heat_pump(unit_tests: pd.DataFrame, constants: HeatPumpConstants) -> HeatPump:
    """Creates a heat pump with the size of the tested unit and the given constants.

    Args:
        unit_tests (pd.DataFrame): Laboratory tests of the unit.
        constants (HeatPumpConstants): Physical constants to use.

    Returns:
        HeatPump: The heat pump, which never cycles.
    """
    unit = unit_tests.iloc[0]
    return HeatPump(
        nominal_heat_btu_per_h=float(unit["nominal_heat_btu_per_h"]),
        system_type=None,
        full_airflow_cfm=float(unit["full_airflow_cfm"]),
        min_heat_fraction=_NO_CYCLING_HEAT_FRACTION,
        constants=constants,
    )


def calibrate_unit(unit_tests: pd.DataFrame, prior_constants: HeatPumpConstants, prior_log_spread) -> HeatPump:
    """Calibrates a heat pump to the tests of one unit.

    Args:
        unit_tests (pd.DataFrame): Laboratory tests of the unit.
        prior_constants (HeatPumpConstants): Constants to start from.
        prior_log_spread (np.ndarray): Standard deviation of the logarithm of each constant.

    Returns:
        HeatPump: The calibrated heat pump.
    """
    return create_heat_pump(unit_tests, prior_constants).calibrate_to_tests(
        outdoor_temp_f=unit_tests["outdoor_temp_f"].to_numpy(),
        heat_btu_per_h=unit_tests["heat_btu_per_h"].to_numpy(),
        cop=unit_tests["cop"].to_numpy(),
        room_temp_f=unit_tests["indoor_temp_f"].to_numpy(),
        airflow_fraction=unit_tests["airflow_fraction"].to_numpy(),
        speed=unit_tests["speed_hz"].to_numpy(),
        prior_constants=prior_constants,
        prior_log_spread=prior_log_spread,
    )


def compute_cop_errors(heat_pump: HeatPump, tests: pd.DataFrame) -> np.ndarray:
    """Computes the error in COP at the measured heat output.

    Args:
        heat_pump (HeatPump): Heat pump to evaluate.
        tests (pd.DataFrame): Tests to compare it against.

    Returns:
        np.ndarray: Logarithm of predicted over measured COP for each test. This is close to the fractional error when
        small.
    """
    predicted_cop = heat_pump.compute_steady_cop(
        tests["heat_btu_per_h"].to_numpy(),
        outdoor_temp_f=tests["outdoor_temp_f"].to_numpy(),
        room_temp_f=tests["indoor_temp_f"].to_numpy(),
        airflow_fraction=tests["airflow_fraction"].to_numpy(),
    )
    return np.log(predicted_cop / tests["cop"].to_numpy())


def compute_heat_and_power_errors(heat_pump: HeatPump, tests: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Computes the errors in heat and electricity at the measured speed.

    Args:
        heat_pump (HeatPump): Heat pump to evaluate.
        tests (pd.DataFrame): Tests to compare it against.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple of the logarithm of predicted over measured heat, and the same for
        electricity. NaN for tests without a measured compressor speed.
    """
    heat_errors = np.full(len(tests), np.nan)
    power_errors = np.full(len(tests), np.nan)
    has_speed = tests["speed_hz"].notna().to_numpy()
    if has_speed.any():
        tests = tests[has_speed]
        predicted = heat_pump.run_at_speed(
            tests["speed_hz"].to_numpy(),
            outdoor_temp_f=tests["outdoor_temp_f"].to_numpy(),
            room_temp_f=tests["indoor_temp_f"].to_numpy(),
            airflow_fraction=tests["airflow_fraction"].to_numpy(),
        )
        measured_heat_btu_per_h = tests["heat_btu_per_h"].to_numpy()
        measured_power_kw = measured_heat_btu_per_h / (tests["cop"].to_numpy() * BTU_PER_KWH)
        heat_errors[has_speed] = np.log(predicted.heat_btu_per_h / measured_heat_btu_per_h)
        power_errors[has_speed] = np.log(predicted.power_kw / measured_power_kw)
    return heat_errors, power_errors


def summarize_constants(log_constants: np.ndarray) -> tuple[HeatPumpConstants, np.ndarray]:
    """Computes the typical constants of a group and how much they vary.

    Args:
        log_constants (np.ndarray): Logarithms of the constants, with one row per unit. NaN values are ignored.

    Returns:
        tuple[HeatPumpConstants, np.ndarray]: A tuple of the median constants and their log spread.
    """
    constants = HeatPumpConstants(*np.exp(np.nanmedian(log_constants, axis=0)))
    log_spread = np.clip(_SPREAD_INFLATION * np.nanstd(log_constants, axis=0), *_LOG_SPREAD_LIMITS)
    return constants, log_spread


def calibrate_population(tests: pd.DataFrame) -> Population:
    """Calibrates every unit, using what the units have in common as the prior.

    The prior depends on the calibrated units and the units on the prior, so this repeats both steps a few times.

    Args:
        tests (pd.DataFrame): Tests of all the units.

    Returns:
        Population: The typical constants, their spread and the calibrated units.
    """
    constants, log_spread = _TEXTBOOK_CONSTANTS, _TEXTBOOK_LOG_SPREAD
    tests_by_unit = dict(list(tests.groupby("unit")))
    has_speed = np.array([unit_tests["speed_hz"].notna().any() for unit_tests in tests_by_unit.values()])
    flow_loss_column = HeatPumpConstants._fields.index("flow_loss")
    heat_pumps = {}
    for _ in range(_POPULATION_PASSES):
        heat_pumps = {
            unit: calibrate_unit(unit_tests, constants, log_spread) for unit, unit_tests in tests_by_unit.items()
        }
        log_constants = np.log([heat_pump.constants for heat_pump in heat_pumps.values()])
        # Flow loss only affects speed, so units without a measured speed say
        # nothing about it.
        log_constants[~has_speed, flow_loss_column] = np.nan
        constants, log_spread = summarize_constants(log_constants)
    return Population(constants, log_spread, heat_pumps)


def main() -> None:
    """Prints the constants of each unit and the typical values."""
    population = calibrate_population(load_lab_tests())
    constants_by_unit = {unit: heat_pump.constants._asdict() for unit, heat_pump in population.heat_pumps.items()}
    print(pd.DataFrame(constants_by_unit).T.round(4).to_string())
    print("\nGENERIC_CONSTANTS:")
    for name, value in population.constants._asdict().items():
        print(f"  {name} = {value:.4g}")
    print("GENERIC_LOG_SPREAD:", population.log_spread.round(2))


if __name__ == "__main__":
    main()
