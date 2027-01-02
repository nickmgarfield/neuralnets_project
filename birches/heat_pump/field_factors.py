"""Field factors: how the COP of heat pumps in real homes compares with laboratory tests.

A field factor is the COP in the home divided by the COP in the laboratory. HeatPump applies the typical factor for its
system type. See docs/installed-heat-pump-model.md.

Typical usage example:

  # Half of all ducted heat pumps fall between these two.
  poor = compute_field_factor(HeatPumpSystemType.DUCTED, percentile=25)
  good = compute_field_factor(HeatPumpSystemType.DUCTED, percentile=75)
  heat_pump = HeatPump(20_000, HeatPumpSystemType.DUCTED, field_factor=poor)
"""

import enum

import numpy as np

from birches.common.arrays import Numbers


class HeatPumpSystemType(enum.Enum):
    """How a heat pump delivers heat: through ducts, or from one or more ductless indoor units."""

    DUCTLESS_SINGLE_ZONE = "ductless_single_zone"
    DUCTLESS_MULTI_ZONE = "ductless_multi_zone"
    DUCTED = "ducted"


_PERCENTILES = (25, 50, 75)
# Field factors at the percentiles above. These and the temperature factors come from `python -m
# studies.validate_installed`. The spread for single-zone systems is from 111 units in Maine, because the home-by-home
# data include only eight.
FIELD_FACTORS = {
    HeatPumpSystemType.DUCTLESS_SINGLE_ZONE: (0.83, 1.03, 1.19),
    HeatPumpSystemType.DUCTLESS_MULTI_ZONE: (0.58, 0.74, 1.03),
    HeatPumpSystemType.DUCTED: (0.60, 0.75, 0.86),
}

# How the factor changes with outdoor temperature, relative to its value near 25 F.
FACTOR_TEMPS_F = (6.2, 16.2, 25.4, 34.2, 46.3)
TEMPERATURE_FACTORS = (1.10, 1.05, 1.0, 0.97, 0.83)


def compute_field_factor(system_type: HeatPumpSystemType, percentile: float = 50) -> float:
    """Computes the field factor of a heat pump from its system type and the quality of the installation.

    Args:
        system_type (HeatPumpSystemType): Ducted, ductless single-zone or ductless multi-zone.
        percentile (float): Quality of the installation compared with those measured, from 25 (worse than most) to 75
            (better than most). 50 is the median.

    Returns:
        float: COP in the home divided by laboratory COP, at about 25 F outdoors.

    Raises:
        ValueError: percentile is not between 25 and 75.

    Example:
        >>> compute_field_factor(HeatPumpSystemType.DUCTED)
        0.75
    """
    if not _PERCENTILES[0] <= percentile <= _PERCENTILES[-1]:
        raise ValueError("percentile must be between 25 and 75.")
    return float(np.interp(percentile, _PERCENTILES, FIELD_FACTORS[system_type]))


def compute_temperature_factor(outdoor_temp_f: Numbers) -> np.ndarray:
    """Computes how the field factor changes with outdoor temperature, relative to 25 F.

    Args:
        outdoor_temp_f (float | np.ndarray): Outdoor temperature.

    Returns:
        np.ndarray: Multiplier for the field factor. Constant beyond the range of measured temperatures.
    """
    return np.interp(outdoor_temp_f, FACTOR_TEMPS_F, TEMPERATURE_FACTORS)
