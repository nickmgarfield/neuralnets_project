"""Condensing boilers that burn propane or natural gas.

A condensing boiler is most efficient when the water returns from the house cool enough for the flue gas to condense, so
its efficiency depends on the return water temperature. See docs/duct-propane-model.md.

Typical usage example:

  boiler = CondensingBoiler(nominal_heat_btu_per_h=85_000, return_water_temp_f=130)
  result = boiler.run_at_load(load_btu_per_h=14_000)
  gallons_per_hour = result.fuel_btu_per_h / PROPANE.btu_per_unit
"""

import dataclasses

import numpy as np

from birches.boiler.base import Boiler, check_water_temp
from birches.common.arrays import Numbers
from birches.common.checks import check_finite, check_share
from birches.fuel import PROPANE, Fuel, compute_flue_loss

# Fitted to one condensing gas boiler by validate_ducts.fit_condensing_boiler.
_CONDENSING_OXYGEN = 0.05
_CONDENSING_APPROACH_F = -1.9
_CONDENSING_JACKET_LOSS = 0.011
# Idle loss of the same boiler, with supply water at 180 F (https://doi.org/10.2172/924431, test 11-9).
_CONDENSING_IDLE_LOSS = 0.0060

# Typical on an average winter day, for baseboards sized for 180 F water.
_TYPICAL_RETURN_WATER_TEMP_F = 150.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class CondensingBoiler(Boiler):
    """A condensing boiler that burns propane or natural gas.

    The defaults were measured on one natural gas boiler. For propane, the model changes only the flue gas chemistry.

    Attributes:
        nominal_heat_btu_per_h: Heat output with the burner running continuously.
        return_water_temp_f: Temperature of the water returning from the house. Lower is more efficient.
        fuel: PROPANE or NATURAL_GAS.
        oxygen_fraction: Oxygen in the dry flue gas, by volume.
        approach_f: How much hotter the flue gas is than the return water.
        jacket_loss: Heat lost through the cabinet while the burner runs, as a fraction of the fuel.
        idle_loss_fraction: Fuel needed to keep the boiler hot with no load. See Boiler for this and the remaining
            attributes.

    Example:
        >>> boiler = CondensingBoiler(nominal_heat_btu_per_h=85_000)
        >>> boiler.compute_steady_efficiency([110, 150]).round(2).tolist()
        [0.93, 0.89]
    """

    return_water_temp_f: float = _TYPICAL_RETURN_WATER_TEMP_F
    fuel: Fuel = PROPANE
    oxygen_fraction: float = _CONDENSING_OXYGEN
    approach_f: float = _CONDENSING_APPROACH_F
    jacket_loss: float = _CONDENSING_JACKET_LOSS
    idle_loss_fraction: float = _CONDENSING_IDLE_LOSS

    def __post_init__(self) -> None:
        super().__post_init__()
        check_water_temp(return_water_temp_f=self.return_water_temp_f, supply_water_temp_f=self.supply_water_temp_f)
        check_finite(approach_f=self.approach_f)
        check_share(jacket_loss=self.jacket_loss)
        if not 0 < self.steady_efficiency <= 1:
            raise ValueError(
                "The steady-state efficiency must be above 0 and at most 1. Check the flue gas and jacket_loss."
            )

    @property
    def supply_water_temp_f(self) -> float:
        """Temperature of the water leaving the boiler for the house."""
        return self.return_water_temp_f + self.water_temp_drop_f

    @property
    def steady_efficiency(self) -> float:
        """Steady-state efficiency at the boiler's return_water_temp_f."""
        return float(self.compute_steady_efficiency(self.return_water_temp_f))

    def compute_steady_efficiency(self, return_water_temp_f: Numbers) -> np.ndarray:
        """Computes the steady-state efficiency at any return water temperature.

        Args:
            return_water_temp_f (float | np.ndarray): Temperature of the water entering the boiler.

        Returns:
            np.ndarray: Efficiency after flue and jacket losses, based on the fuel's higher heating value.
        """
        flue_temp_f = np.asarray(return_water_temp_f, dtype=float) + self.approach_f
        return 1 - self.jacket_loss - compute_flue_loss(self.fuel, flue_temp_f, self.oxygen_fraction)
