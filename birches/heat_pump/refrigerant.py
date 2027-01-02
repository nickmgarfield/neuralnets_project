"""Properties of the refrigerant R-410A.

They are polynomials fitted to CoolProp (https://doi.org/10.1021/ie4033999), so the library doesn't depend on it. The
coefficients are in r410a.json. To regenerate them, run `python -m studies.fit_refrigerant` from a clone of the
repository.
"""

import importlib.resources
import json

import numpy as np

from birches.common.arrays import Numbers

SUPERHEAT_F = 9.0
SUBCOOLING_F = 9.0
EVAPORATING_RANGE_F = (-67.0, 77.0)
CONDENSING_RANGE_F = (50.0, 154.0)

_WORK_POLYNOMIAL_ORDER = 4
_WORK_TEMP_SCALE_F = 100.0
COEFFICIENTS_NAME = "r410a.json"


def _load_coefficients() -> dict[str, np.ndarray]:
    text = importlib.resources.files(__package__).joinpath(COEFFICIENTS_NAME).read_text(encoding="utf-8")
    coefficients = json.loads(text)
    return {name: np.array(values) for name, values in coefficients.items()}


_COEFFICIENTS = _load_coefficients()


def compute_saturation_pressure(temp_f: Numbers) -> np.ndarray:
    """Computes the saturation pressure.

    Args:
        temp_f (float | np.ndarray): Refrigerant temperature.

    Returns:
        np.ndarray: Pressure in psi.
    """
    return np.exp(np.polyval(_COEFFICIENTS["log_pressure"], temp_f))


def compute_suction_density(evaporating_temp_f: Numbers) -> np.ndarray:
    """Computes the density of the vapor entering the compressor.

    Args:
        evaporating_temp_f (float | np.ndarray): Evaporating temperature.

    Returns:
        np.ndarray: Density in lb/ft3.
    """
    return np.exp(np.polyval(_COEFFICIENTS["log_suction_density"], evaporating_temp_f))


def compute_suction_enthalpy(evaporating_temp_f: Numbers) -> np.ndarray:
    """Computes the enthalpy of the vapor entering the compressor.

    Args:
        evaporating_temp_f (float | np.ndarray): Evaporating temperature.

    Returns:
        np.ndarray: Enthalpy in Btu/lb.
    """
    return np.polyval(_COEFFICIENTS["suction_enthalpy"], evaporating_temp_f)


def compute_liquid_enthalpy(condensing_temp_f: Numbers) -> np.ndarray:
    """Computes the enthalpy of the liquid leaving the condenser.

    Args:
        condensing_temp_f (float | np.ndarray): Condensing temperature.

    Returns:
        np.ndarray: Enthalpy in Btu/lb.
    """
    return np.polyval(_COEFFICIENTS["liquid_enthalpy"], condensing_temp_f)


def compute_isentropic_work(evaporating_temp_f: Numbers, condensing_temp_f: Numbers) -> np.ndarray:
    """Computes the isentropic work of compression, the least work an ideal compressor would need.

    Args:
        evaporating_temp_f (float | np.ndarray): Evaporating temperature.
        condensing_temp_f (float | np.ndarray): Condensing temperature.

    Returns:
        np.ndarray: Work in Btu/lb.
    """
    terms = compute_work_terms(evaporating_temp_f, condensing_temp_f)
    return np.maximum(terms @ _COEFFICIENTS["isentropic_work"], 0)


def compute_work_terms(evaporating_temp_f: Numbers, condensing_temp_f: Numbers) -> np.ndarray:
    """Computes the polynomial terms for the isentropic work: each product of powers of the two temperatures.

    Args:
        evaporating_temp_f (float | np.ndarray): Evaporating temperature.
        condensing_temp_f (float | np.ndarray): Condensing temperature.

    Returns:
        np.ndarray: The terms, along a new last axis.
    """
    evaporating = np.asarray(evaporating_temp_f) / _WORK_TEMP_SCALE_F
    condensing = np.asarray(condensing_temp_f) / _WORK_TEMP_SCALE_F
    terms = [
        evaporating**evaporating_power * condensing**condensing_power
        for evaporating_power in range(_WORK_POLYNOMIAL_ORDER + 1)
        for condensing_power in range(_WORK_POLYNOMIAL_ORDER + 1 - evaporating_power)
    ]
    return np.stack(terms, axis=-1)
