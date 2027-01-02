"""Saturation pressure and dew point of water vapor.

Both use the Magnus formula with the constants of Alduchov and Eskridge (1996),
https://doi.org/10.1175/1520-0450(1996)035<0601:IMFAOS>2.0.CO;2.
"""

import numpy as np

from birches.common.arrays import Numbers
from birches.common.units import PA_PER_PSI

_PRESSURE_AT_FREEZING_PSI = 610.94 / PA_PER_PSI
_EXPONENT = 17.625
_TEMP_F = 243.04 * 1.8


def compute_saturation_pressure(temp_f: Numbers) -> np.ndarray:
    """Computes the saturation pressure of water vapor.

    Args:
        temp_f (float | np.ndarray): Temperature.

    Returns:
        np.ndarray: Pressure in psi.

    Example:
        >>> round(float(compute_saturation_pressure(70)), 2)
        0.36
    """
    above_freezing_f = np.asarray(temp_f, dtype=float) - 32
    return np.asarray(_PRESSURE_AT_FREEZING_PSI * np.exp(_EXPONENT * above_freezing_f / (above_freezing_f + _TEMP_F)))


def compute_dew_point(vapor_pressure_psi: Numbers) -> np.ndarray:
    """Computes the dew point.

    Args:
        vapor_pressure_psi (float | np.ndarray): Partial pressure of the water vapor. Must be above zero.

    Returns:
        np.ndarray: Dew point in F.

    Example:
        >>> float(compute_dew_point(compute_saturation_pressure(70)).round(6))
        70.0
    """
    exponent = np.log(np.asarray(vapor_pressure_psi, dtype=float) / _PRESSURE_AT_FREEZING_PSI)
    return np.asarray(32 + _TEMP_F * exponent / (_EXPONENT - exponent))
