"""R-410A properties as polynomials, so the model does not need CoolProp.

The coefficients in data/r410a.json were fitted to CoolProp
(https://doi.org/10.1021/ie4033999). Running `python -m model.refrigerant`
regenerates them, and is the only step that needs CoolProp installed.
"""

import json
import pathlib
from typing import NamedTuple

import numpy as np

SUPERHEAT_K = 5.0
SUBCOOLING_K = 5.0
EVAPORATING_RANGE_C = (-55.0, 25.0)
CONDENSING_RANGE_C = (10.0, 68.0)

_CELSIUS_TO_KELVIN = 273.15
_WORK_POLYNOMIAL_ORDER = 4
_WORK_TEMP_SCALE_C = 50.0
_COEFFICIENTS_PATH = pathlib.Path(__file__).parent / "data" / "r410a.json"


def _load_coefficients() -> dict[str, np.ndarray]:
    if not _COEFFICIENTS_PATH.exists():
        return {}
    coefficients = json.loads(_COEFFICIENTS_PATH.read_text(encoding="utf-8"))
    return {name: np.array(values) for name, values in coefficients.items()}


_COEFFICIENTS = _load_coefficients()


class PropertyTable(NamedTuple):
    """Exact refrigerant properties on a grid of temperatures.

    Attributes:
        evaporating_temps_c: Evaporating temperatures.
        condensing_temps_c: Condensing temperatures.
        evaporating_pressures: Saturation pressures while evaporating, Pa.
        condensing_pressures: Saturation pressures while condensing, Pa.
        suction_enthalpies: Vapour entering the compressor, J/kg.
        liquid_enthalpies: Liquid leaving the condenser, J/kg.
        suction_densities: Vapour entering the compressor, kg/m3.
        isentropic_works: Ideal compression work, J/kg. Rows are evaporating
            temperatures and columns are condensing temperatures.
    """

    evaporating_temps_c: np.ndarray
    condensing_temps_c: np.ndarray
    evaporating_pressures: np.ndarray
    condensing_pressures: np.ndarray
    suction_enthalpies: np.ndarray
    liquid_enthalpies: np.ndarray
    suction_densities: np.ndarray
    isentropic_works: np.ndarray


def saturation_pressure(temp_c):
    """Returns the saturation pressure in Pa."""
    return np.exp(np.polyval(_COEFFICIENTS["log_pressure"], temp_c))


def suction_density(evaporating_temp_c):
    """Returns the density of vapour entering the compressor in kg/m3."""
    return np.exp(np.polyval(_COEFFICIENTS["log_suction_density"], evaporating_temp_c))


def suction_enthalpy(evaporating_temp_c):
    """Returns the enthalpy of vapour entering the compressor in J/kg."""
    return np.polyval(_COEFFICIENTS["suction_enthalpy"], evaporating_temp_c)


def liquid_enthalpy(condensing_temp_c):
    """Returns the enthalpy of liquid leaving the condenser in J/kg."""
    return np.polyval(_COEFFICIENTS["liquid_enthalpy"], condensing_temp_c)


def isentropic_work(evaporating_temp_c, condensing_temp_c):
    """Returns the ideal compression work in J/kg."""
    terms = _work_polynomial_terms(evaporating_temp_c, condensing_temp_c)
    return np.maximum(terms @ _COEFFICIENTS["isentropic_work"], 0)


def _work_polynomial_terms(evaporating_temp_c, condensing_temp_c):
    """Returns every product of powers up to the polynomial order."""
    evaporating = np.asarray(evaporating_temp_c) / _WORK_TEMP_SCALE_C
    condensing = np.asarray(condensing_temp_c) / _WORK_TEMP_SCALE_C
    terms = [
        evaporating**evaporating_power * condensing**condensing_power
        for evaporating_power in range(_WORK_POLYNOMIAL_ORDER + 1)
        for condensing_power in range(_WORK_POLYNOMIAL_ORDER + 1 - evaporating_power)
    ]
    return np.stack(terms, axis=-1)


def compute_exact_properties() -> PropertyTable:
    """Computes the properties that the polynomials approximate.

    Returns:
        Properties from CoolProp over the full temperature range.
    """
    # Optional dependency, needed only to regenerate or test the polynomials.
    # pylint: disable-next=import-outside-toplevel
    from CoolProp import CoolProp

    def get(output, input_1, value_1, input_2, value_2):
        return CoolProp.PropsSI(output, input_1, value_1, input_2, value_2, "R410A")

    evaporating_temps_c = np.linspace(*EVAPORATING_RANGE_C, 41)
    condensing_temps_c = np.linspace(*CONDENSING_RANGE_C, 30)
    evaporating_temps_k = evaporating_temps_c + _CELSIUS_TO_KELVIN
    condensing_temps_k = condensing_temps_c + _CELSIUS_TO_KELVIN

    evaporating_pressures = get("P", "T", evaporating_temps_k, "Q", 1)
    condensing_pressures = get("P", "T", condensing_temps_k, "Q", 0)
    suction_state = ("P", evaporating_pressures, "T", evaporating_temps_k + SUPERHEAT_K)
    suction_enthalpies = get("H", *suction_state)
    discharge_enthalpies = np.array(
        [
            get("H", "P", condensing_pressures, "S", np.full_like(condensing_pressures, entropy))
            for entropy in get("S", *suction_state)
        ]
    )
    return PropertyTable(
        evaporating_temps_c=evaporating_temps_c,
        condensing_temps_c=condensing_temps_c,
        evaporating_pressures=evaporating_pressures,
        condensing_pressures=condensing_pressures,
        suction_enthalpies=suction_enthalpies,
        liquid_enthalpies=get("H", "P", condensing_pressures, "T", condensing_temps_k - SUBCOOLING_K),
        suction_densities=get("D", *suction_state),
        isentropic_works=discharge_enthalpies - suction_enthalpies[:, None],
    )


def main() -> None:
    """Refits the polynomials and writes the coefficients file."""
    table = compute_exact_properties()
    evaporating_grid, condensing_grid = np.meshgrid(table.evaporating_temps_c, table.condensing_temps_c, indexing="ij")
    is_realistic = condensing_grid - evaporating_grid > 4
    work_coefficients = np.linalg.lstsq(
        _work_polynomial_terms(evaporating_grid[is_realistic], condensing_grid[is_realistic]),
        table.isentropic_works[is_realistic],
        rcond=None,
    )[0]
    coefficients = {
        "log_pressure": np.polyfit(
            np.r_[table.evaporating_temps_c, table.condensing_temps_c],
            np.log(np.r_[table.evaporating_pressures, table.condensing_pressures]),
            5,
        ),
        "suction_enthalpy": np.polyfit(table.evaporating_temps_c, table.suction_enthalpies, 4),
        "log_suction_density": np.polyfit(table.evaporating_temps_c, np.log(table.suction_densities), 4),
        "liquid_enthalpy": np.polyfit(table.condensing_temps_c, table.liquid_enthalpies, 5),
        "isentropic_work": work_coefficients,
    }
    serializable = {name: list(values) for name, values in coefficients.items()}
    _COEFFICIENTS_PATH.write_text(json.dumps(serializable, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
