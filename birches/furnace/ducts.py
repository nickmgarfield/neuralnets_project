"""Heat loss from the ducts of a forced-air heating system.

Ducts lose heat by leaking warm air and by conduction through their walls. Part of that heat still ends up in the house,
depending on where the ducts run. See docs/duct-propane-model.md.

Typical usage example:

  ducts = DuctSystem.from_house(floor_area_ft2=1600, location=DuctLocation.BASEMENT)
  result = ducts.run_at_heat(heat_btu_per_h=50_000, airflow_cfm=900, outdoor_temp_f=25)
  furnace_heat_needed_btu_per_h = house_load_btu_per_h / result.distribution_efficiency

Arguments can be numbers or arrays, which are broadcast together.
"""

import dataclasses
import enum
from typing import NamedTuple

import numpy as np

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_not_negative, check_positive, check_share
from birches.common.units import AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM
from birches.heater import RATING_ROOM_TEMP_F

# R-value of a bare metal duct, and the fraction of the labeled R-value that duct insulation achieves in practice. Both
# were fitted by validate_ducts.fit_duct_resistance. The fraction is low partly because some ducts stay bare when others
# are insulated, and because insulation does not stop the heat lost as ducts warm up and cool down.
_BARE_DUCT_R = 1.20
_INSULATION_EFFECTIVENESS = 0.19

# Duct surface area outside the heated space, per square foot of heated floor. Averages from 14 New York homes: 391 ft2
# of supply duct and 123 ft2 of return duct for 1,561 ft2 of floor (BNL, https://doi.org/10.2172/266695).
SUPPLY_AREA_PER_FLOOR_AREA = 0.25
RETURN_AREA_PER_FLOOR_AREA = 0.08

# Average duct leakage in 24 California homes, before and after sealing (LBNL-38537, https://doi.org/10.2172/489642).
UNSEALED_LEAKAGE = 0.18
SEALED_LEAKAGE = 0.08


class DuctLocation(enum.Enum):
    """Where most of the ducts run, which determines how much of their heat loss still warms the house.

    Attributes:
        HEATED_SPACE: Inside the insulated, heated part of the house.
        BASEMENT: Unheated basement with an uninsulated ceiling.
        CRAWLSPACE: Crawlspace, or the insulated floor of a manufactured home.
        ATTIC: Vented attic.
    """

    HEATED_SPACE = "heated_space"
    BASEMENT = "basement"
    CRAWLSPACE = "crawlspace"
    ATTIC = "attic"


# Fraction of duct heat loss that still warms the house.
RECOVERED_FRACTIONS = {
    DuctLocation.HEATED_SPACE: 1.0,
    # From two simulation studies, which give 0.58 to 0.72 (https://doi.org/10.2172/10108333 and
    # https://doi.org/10.2172/10129027).
    DuctLocation.BASEMENT: 0.6,
    # Average of eight homes, measured against portable electric heaters (https://doi.org/10.2172/279656).
    DuctLocation.CRAWLSPACE: 0.39,
    # From a draft of ASHRAE Standard 152 (https://doi.org/10.2172/792920).
    DuctLocation.ATTIC: 0.1,
}


class DuctOperatingPoint(NamedTuple):
    """Efficiency and losses of a duct system at given conditions. Losses are fractions of the heat put into the ducts.

    Attributes:
        delivery_efficiency: Fraction of the heat that comes out of the registers.
        distribution_efficiency: Fraction of the heat that ends up in the house, including duct losses that still warm
            it.
        leakage_loss: Heat lost with air leaking from the supply ducts.
        conduction_loss: Heat lost through the walls of the supply ducts.
        return_loss: Heat needed to bring the return air back to room temperature.
        supply_temp_f: Temperature of the air leaving the furnace.
    """

    delivery_efficiency: np.ndarray
    distribution_efficiency: np.ndarray
    leakage_loss: np.ndarray
    conduction_loss: np.ndarray
    return_loss: np.ndarray
    supply_temp_f: np.ndarray


@dataclasses.dataclass(frozen=True)
class DuctSystem:
    """The supply and return ducts that run outside the heated space.

    If you don't know the duct areas and leakage, from_house() fills in typical values.

    Attributes:
        supply_area_ft2: Surface area of the supply ducts.
        return_area_ft2: Surface area of the return ducts.
        supply_leakage: Air leaking out of the supply ducts, as a fraction of the fan airflow.
        return_leakage: Air leaking into the return ducts, as a fraction of the fan airflow.
        insulation_r: Labeled R-value of the duct insulation. 0 for bare metal.
        location: Where most of the ducts run.
        recovered_fraction: Fraction of duct losses that still warms the house. None uses the value for the location.
        bare_duct_r: R-value of the duct wall without insulation.
        insulation_effectiveness: Fraction of the labeled R-value achieved in practice.

    Example:
        >>> ducts = DuctSystem.from_house(1600, DuctLocation.BASEMENT, is_sealed=True, insulation_r=8)
        >>> result = ducts.run_at_heat(heat_btu_per_h=60_000, airflow_cfm=1000, outdoor_temp_f=25)
        >>> round(float(result.distribution_efficiency), 2)
        0.89
    """

    supply_area_ft2: float
    return_area_ft2: float
    supply_leakage: float = UNSEALED_LEAKAGE
    return_leakage: float = UNSEALED_LEAKAGE
    insulation_r: float = 0.0
    location: DuctLocation = DuctLocation.BASEMENT
    recovered_fraction: float | None = None
    bare_duct_r: float = _BARE_DUCT_R
    insulation_effectiveness: float = _INSULATION_EFFECTIVENESS

    def __post_init__(self) -> None:
        check_not_negative(
            supply_area_ft2=self.supply_area_ft2, return_area_ft2=self.return_area_ft2, insulation_r=self.insulation_r
        )
        check_positive(bare_duct_r=self.bare_duct_r)
        check_share(recovered_fraction=self.recovered_fraction, insulation_effectiveness=self.insulation_effectiveness)
        if not (0 <= self.supply_leakage < 1 and 0 <= self.return_leakage < 1):
            raise ValueError("Leakage must be at least 0 and below 1.")

    @classmethod
    def from_house(
        cls,
        floor_area_ft2: float,
        location: DuctLocation = DuctLocation.BASEMENT,
        is_sealed: bool = False,
        insulation_r: float = 0.0,
    ) -> "DuctSystem":
        """Creates a typical duct system for a house of a given size.

        Args:
            floor_area_ft2 (float): Heated floor area.
            location (DuctLocation): Where most of the ducts run.
            is_sealed (bool): Whether the joints have been sealed with mastic or foil tape.
            insulation_r (float): Labeled R-value of the duct insulation.

        Returns:
            DuctSystem: Ducts with typical surface area and leakage.
        """
        check_positive(floor_area_ft2=floor_area_ft2)
        leakage = SEALED_LEAKAGE if is_sealed else UNSEALED_LEAKAGE
        return cls(
            supply_area_ft2=SUPPLY_AREA_PER_FLOOR_AREA * floor_area_ft2,
            return_area_ft2=RETURN_AREA_PER_FLOOR_AREA * floor_area_ft2,
            supply_leakage=leakage,
            return_leakage=leakage,
            insulation_r=insulation_r,
            location=location,
        )

    def run_at_heat(
        self,
        heat_btu_per_h: Numbers,
        *,
        airflow_cfm: Numbers,
        outdoor_temp_f: Numbers,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    ) -> DuctOperatingPoint:
        """Computes the efficiency and losses of the ducts while the fan runs steadily.

        Args:
            heat_btu_per_h (float | np.ndarray): Heat the furnace or heat pump adds to the air.
            airflow_cfm (float | np.ndarray): Fan airflow.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature. For basement ducts, use a milder value, because
                the ground warms the basement.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            DuctOperatingPoint: Efficiency and losses, as fractions of the heat put into the ducts. Long bare ducts in a
            cold attic can lose more heat than a small furnace puts in, which makes the efficiencies negative. No
            measurements cover that case, so treat it as a warning and not as an estimate.

        Raises:
            ValueError: The heat or airflow is zero or below.
        """
        heat_btu_per_h, airflow_cfm, outdoor_temp_f, room_temp_f = broadcast_floats(
            heat_btu_per_h, airflow_cfm, outdoor_temp_f, room_temp_f
        )
        if np.any(heat_btu_per_h <= 0) or np.any(airflow_cfm <= 0):
            raise ValueError("heat_btu_per_h and airflow_cfm must be positive.")
        recovered = self.recovered_fraction
        if recovered is None:
            recovered = RECOVERED_FRACTIONS[self.location]
        capacity_btu_per_h_per_f = AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM * airflow_cfm
        temp_rise_f = heat_btu_per_h / capacity_btu_per_h_per_f

        # The space around the ducts settles somewhere between room and outdoor temperature. The same two R-values
        # determine that temperature and the fraction of losses recovered.
        duct_space_temp_f = room_temp_f - (1 - recovered) * (room_temp_f - outdoor_temp_f)
        resistance_r = self.bare_duct_r + self.insulation_effectiveness * self.insulation_r
        conductance_btu_per_h_per_ft2_f = 1 / resistance_r
        supply_kept = np.exp(-conductance_btu_per_h_per_ft2_f * self.supply_area_ft2 / capacity_btu_per_h_per_f)
        return_kept = np.exp(-conductance_btu_per_h_per_ft2_f * self.return_area_ft2 / capacity_btu_per_h_per_f)

        furnace_inlet_temp_f = duct_space_temp_f + (1 - self.return_leakage) * return_kept * (
            room_temp_f - duct_space_temp_f
        )
        supply_temp_f = furnace_inlet_temp_f + temp_rise_f
        register_temp_f = duct_space_temp_f + supply_kept * (supply_temp_f - duct_space_temp_f)

        return_loss = (room_temp_f - furnace_inlet_temp_f) / temp_rise_f
        leakage_loss = self.supply_leakage * (supply_temp_f - room_temp_f) / temp_rise_f
        conduction_loss = (1 - self.supply_leakage) * (supply_temp_f - register_temp_f) / temp_rise_f
        delivery_efficiency = 1 - return_loss - leakage_loss - conduction_loss
        return DuctOperatingPoint(
            delivery_efficiency=delivery_efficiency,
            distribution_efficiency=delivery_efficiency + recovered * (1 - delivery_efficiency),
            leakage_loss=leakage_loss,
            conduction_loss=conduction_loss,
            return_loss=return_loss,
            supply_temp_f=supply_temp_f,
        )
