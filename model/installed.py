"""Performance of a heat pump as installed in a home.

Heat pumps in homes use more electricity than laboratory tests suggest. This module corrects the laboratory model with
factors measured in homes. The method, its accuracy and its limits are described in docs/installed-heat-pumps.md.

Typical usage example:

  heat_pump = HeatPump(nominal_heat_btu_per_h=20_000)
  typical = InstalledHeatPump.from_system_type(heat_pump, SystemType.DUCTLESS_SINGLE_ZONE)
  typical.run_at_load(load_btu_per_h=10_000, outdoor_temp_c=-5.0)

  # The range that covers the middle half of installations.
  poor = InstalledHeatPump.from_system_type(heat_pump, SystemType.DUCTED, percentile=25)
  good = InstalledHeatPump.from_system_type(heat_pump, SystemType.DUCTED, percentile=75)
"""

import dataclasses
import enum

import numpy as np

from model.heat_pump import DEFAULT_INDOOR_TEMP_C, HeatPump, OperatingPoint


class SystemType(enum.Enum):
    """How the heat is delivered to the rooms."""

    DUCTLESS_SINGLE_ZONE = "ductless_single_zone"
    DUCTLESS_MULTI_ZONE = "ductless_multi_zone"
    DUCTED = "ducted"


_PERCENTILES = (25, 50, 75)
# COP in homes over laboratory COP, at the percentiles above. These and the temperature factors come from
# `python -m model.validate_installed`. The spread for single-zone systems is that of 111 units in Maine, because the
# home-by-home data cover only eight.
FIELD_FACTORS = {
    SystemType.DUCTLESS_SINGLE_ZONE: (0.82, 1.01, 1.17),
    SystemType.DUCTLESS_MULTI_ZONE: (0.57, 0.74, 1.03),
    SystemType.DUCTED: (0.60, 0.75, 0.86),
}

# Change of the factor with outdoor temperature, relative to its value near -4 C.
FACTOR_TEMPS_C = (-14.3, -8.8, -3.6, 1.2, 8.0)
TEMPERATURE_FACTORS = (1.10, 1.05, 1.0, 0.96, 0.81)


def compute_temperature_factor(outdoor_temp_c) -> np.ndarray:
    """Computes how much better or worse the field factor is than at -4 C.

    Args:
        outdoor_temp_c: Outdoor air temperature.

    Returns:
        Multiplier on the field factor, held constant beyond the measured temperatures.
    """
    return np.interp(outdoor_temp_c, FACTOR_TEMPS_C, TEMPERATURE_FACTORS)


@dataclasses.dataclass(frozen=True)
class InstalledHeatPump:
    """A heat pump whose efficiency is corrected for operation in a home.

    Attributes:
        heat_pump: Laboratory model of the unit.
        field_factor: COP in the home over laboratory COP, at an outdoor temperature near -4 C (25 F).
    """

    heat_pump: HeatPump
    field_factor: float

    def __post_init__(self):
        if self.field_factor <= 0:
            raise ValueError("field_factor must be positive.")

    @classmethod
    def from_system_type(
        cls, heat_pump: HeatPump, system_type: SystemType, percentile: float = 50
    ) -> "InstalledHeatPump":
        """Creates an installation of typical or chosen quality.

        Args:
            heat_pump: Laboratory model of the unit.
            system_type: How the heat is delivered to the rooms.
            percentile: Share of measured installations that do worse, from 25 to 75.

        Raises:
            ValueError: The percentile is outside the range that the data support.
        """
        if not _PERCENTILES[0] <= percentile <= _PERCENTILES[-1]:
            raise ValueError("percentile must be between 25 and 75.")
        return cls(heat_pump, float(np.interp(percentile, _PERCENTILES, FIELD_FACTORS[system_type])))

    def run_at_load(self, load_btu_per_h, outdoor_temp_c, indoor_temp_c=DEFAULT_INDOOR_TEMP_C) -> OperatingPoint:
        """Computes performance while meeting a heating load.

        Args:
            load_btu_per_h: Heat wanted from the indoor units.
            outdoor_temp_c: Outdoor air temperature.
            indoor_temp_c: Temperature of the air entering the indoor unit.

        Returns:
            Performance including fans, defrosting and standby. Resistance heat is not included. Maximum heat output is
            that of the laboratory model.
        """
        laboratory = self.heat_pump.run_at_load(load_btu_per_h, outdoor_temp_c, indoor_temp_c)
        factor = self.field_factor * compute_temperature_factor(outdoor_temp_c)
        return laboratory._replace(power_kw=laboratory.power_kw / factor, cop=laboratory.cop * factor)
