"""Input validation and calibration warnings.

NaN fails every check, because comparisons with NaN are false.
"""

import warnings
from collections.abc import Callable
from typing import TypeVar

import numpy as np
from scipy import optimize

from birches.common.arrays import Numbers

# Warn above this error. Fits to laboratory tests have root mean squared errors of up to 15% for 13 heat pumps, and up
# to 16% for the 10 boilers with more than three tests. See studies/calibrate_heat_pump.py and
# studies/validate_boiler.py.
_POOR_FIT_ERROR = 0.25

Known = TypeVar("Known")


class CalibrationWarning(UserWarning):
    """Warns that a calibrated model fits its test data poorly. Check the data before you use the model."""


def check_positive(**values: Numbers | None) -> None:
    """Checks that values are above zero and finite. None, which means unknown, passes.

    Args:
        **values (float | np.ndarray | None): Values to check, by argument name.

    Raises:
        ValueError: A value is zero, below zero, infinite or NaN.
    """
    _check(values, lambda value: (value > 0) & (value < np.inf), "must be positive")


def check_not_negative(**values: Numbers | None) -> None:
    """Checks that values are zero or above, and finite. None, which means unknown, passes.

    Args:
        **values (float | np.ndarray | None): Values to check, by argument name.

    Raises:
        ValueError: A value is below zero, infinite or NaN.
    """
    _check(values, lambda value: (value >= 0) & (value < np.inf), "must not be negative or missing")


def check_share(**values: Numbers | None) -> None:
    """Checks that values are fractions from 0 to 1. None, which means unknown, passes.

    Args:
        **values (float | np.ndarray | None): Values to check, by argument name.

    Raises:
        ValueError: A value is below 0, above 1 or NaN.
    """
    _check(values, lambda value: (value >= 0) & (value <= 1), "must be between 0 and 1")


def check_finite(**values: Numbers | None) -> None:
    """Checks that values are finite numbers. None, which means unknown, passes.

    Args:
        **values (float | np.ndarray | None): Values to check, by argument name.

    Raises:
        ValueError: A value is infinite or NaN.
    """
    _check(values, np.isfinite, "must be a number")


def get_known(value: Known | None, name: str) -> Known:
    """Returns a value, or raises an error if it is None.

    Args:
        value (object | None): The value.
        name (str): Name to use in the error message.

    Returns:
        object: The value.

    Raises:
        ValueError: The value is None.
    """
    if value is None:
        raise ValueError(f"{name} is unknown.")
    return value


def check_convergence(solution: optimize.OptimizeResult) -> None:
    """Checks that a SciPy optimization converged.

    Args:
        solution (scipy.optimize.OptimizeResult): Result of the optimization.

    Raises:
        RuntimeError: It did not converge.
    """
    if not solution.success:
        raise RuntimeError(f"The calibration did not converge: {solution.message} Check the measurements.")


def warn_of_poor_fit(errors: Numbers) -> None:
    """Warns if a calibrated model misses its test data by more than is typical for real equipment.

    Args:
        errors (np.ndarray): Error of each test: predicted divided by measured, minus 1.
    """
    log_errors = np.log1p(np.atleast_1d(errors))
    typical = np.sqrt(np.mean(log_errors**2))
    if typical > _POOR_FIT_ERROR:
        worst = int(np.argmax(np.abs(log_errors)))
        warnings.warn(
            f"The calibrated model misses the tests by {np.expm1(typical):.0%} on average, and test {worst + 1} by "
            f"{np.expm1(log_errors[worst]):+.0%}. Check the units and the values of the tests.",
            CalibrationWarning,
            stacklevel=3,
        )


def _check(values: dict[str, Numbers | None], is_valid: Callable[[np.ndarray], np.ndarray], rule: str) -> None:
    for name, value in values.items():
        if value is None:
            continue
        numbers = np.atleast_1d(np.asarray(value, dtype=float))
        wrong = numbers[~is_valid(numbers)]
        if wrong.size:
            raise ValueError(f"{name} {rule}, but is {wrong[0]:g}.")
