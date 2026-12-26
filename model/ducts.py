"""Heat lost by the ducts of a forced-air heating system.

Warm air leaks out of supply ducts and loses heat through their walls. Some of that heat still reaches the house, and
how much depends on where the ducts run. The method, its accuracy and its limits are described in
docs/ducts-and-propane.md.

Typical usage example:

  ducts = DuctSystem.from_house(floor_area_m2=150.0, location=DuctLocation.BASEMENT)
  result = ducts.run(heat_btu_per_h=50_000, airflow_m3_per_h=1500.0, outdoor_temp_c=-5.0)
  furnace_heat_needed_btu_per_h = house_load_btu_per_h / result.distribution_efficiency

Numeric arguments may be scalars or arrays, and are broadcast together.
"""

import dataclasses
import enum
from typing import NamedTuple

import numpy as np

from model.units import BTU_PER_KWH

# Heat capacity of air at 1.2 kg/m3, in Btu/h per K for each m3/h of airflow.
AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H = 1.2 * 1.006 / 3600 * BTU_PER_KWH

# Insulation values are in ft2 F h/Btu. This is the number of ft2 F in 1 m2 K.
_FT2_F_PER_M2_K = 10.7639 * 1.8

# Resistance of a bare metal duct, and the fraction of the printed insulation value that a whole duct system achieves.
# Fitted by validate_ducts.fit_duct_resistance. The second is low partly because some ducts stay bare when others are
# insulated, and because insulation does not stop the heat lost as ducts warm and cool.
_BARE_DUCT_R = 1.20
_INSULATION_EFFECTIVENESS = 0.19

# Duct area outside the heated space over the heated floor area. Averages of 14 New York homes: 36.3 m2 of supply and
# 11.4 m2 of return duct for 145 m2 of floor (BNL, https://doi.org/10.2172/266695).
SUPPLY_AREA_PER_FLOOR_AREA = 0.25
RETURN_AREA_PER_FLOOR_AREA = 0.08

# Average leakage in 24 California homes before and after sealing (LBNL-38537, https://doi.org/10.2172/489642).
UNSEALED_LEAKAGE = 0.18
SEALED_LEAKAGE = 0.08


class DuctLocation(enum.Enum):
    """Where most of the ducts run. The value is the fraction of the ducts' heat loss that still warms the house.

    Attributes:
        HEATED_SPACE: Inside the insulated and heated part of the house.
        BASEMENT: Unheated basement without insulation in its ceiling. From two simulation studies, which give 0.58 to
            0.72 (https://doi.org/10.2172/10108333 and https://doi.org/10.2172/10129027).
        CRAWLSPACE: Crawlspace, or the insulated floor of a manufactured home. Average of eight homes, by comparison
            with portable electric heaters (https://doi.org/10.2172/279656).
        ATTIC: Vented attic, from a draft of ASHRAE Standard 152 (https://doi.org/10.2172/792920).
    """

    HEATED_SPACE = 1.0
    BASEMENT = 0.6
    CRAWLSPACE = 0.39
    ATTIC = 0.1


class DuctOperatingPoint(NamedTuple):
    """Performance under given conditions. Losses are fractions of the heat put into the ducts.

    Attributes:
        delivery_efficiency: Heat that comes out of the registers.
        distribution_efficiency: Heat that benefits the house, including what it recovers from the losses.
        leakage_loss: Heat lost with air that leaks from the supply ducts.
        conduction_loss: Heat lost through the walls of the supply ducts.
        return_loss: Heat needed to warm the air in the return ducts back to room temperature.
        supply_temp_c: Air temperature as it leaves the furnace.
    """

    delivery_efficiency: np.ndarray
    distribution_efficiency: np.ndarray
    leakage_loss: np.ndarray
    conduction_loss: np.ndarray
    return_loss: np.ndarray
    supply_temp_c: np.ndarray


@dataclasses.dataclass(frozen=True)
class DuctSystem:
    """Supply and return ducts outside the heated space.

    Attributes:
        supply_area_m2: Surface area of the supply ducts.
        return_area_m2: Surface area of the return ducts.
        supply_leakage: Air that leaks out of the supply ducts, as a fraction of the airflow at the fan.
        return_leakage: Air that leaks into the return ducts, as a fraction of the same airflow.
        insulation_r: Insulation on the ducts in ft2 F h/Btu, as printed on it. Zero for bare metal.
        location: Where most of the ducts run.
        recovered_fraction: Fraction of the losses that still warms the house. None uses the value for the location.
        bare_duct_r: Resistance of the duct wall without insulation, in ft2 F h/Btu.
        insulation_effectiveness: Fraction of the printed insulation value achieved.
    """

    supply_area_m2: float
    return_area_m2: float
    supply_leakage: float = UNSEALED_LEAKAGE
    return_leakage: float = UNSEALED_LEAKAGE
    insulation_r: float = 0.0
    location: DuctLocation = DuctLocation.BASEMENT
    recovered_fraction: float | None = None
    bare_duct_r: float = _BARE_DUCT_R
    insulation_effectiveness: float = _INSULATION_EFFECTIVENESS

    def __post_init__(self):
        if self.supply_area_m2 < 0 or self.return_area_m2 < 0 or self.insulation_r < 0:
            raise ValueError("Duct areas and insulation must not be negative.")
        if not (0 <= self.supply_leakage < 1 and 0 <= self.return_leakage < 1):
            raise ValueError("Leakage must be at least 0 and below 1.")
        if self.recovered_fraction is not None and not 0 <= self.recovered_fraction <= 1:
            raise ValueError("recovered_fraction must be between 0 and 1.")

    @classmethod
    def from_house(
        cls,
        floor_area_m2: float,
        location: DuctLocation = DuctLocation.BASEMENT,
        is_sealed: bool = False,
        insulation_r: float = 0.0,
    ) -> "DuctSystem":
        """Creates a typical duct system for a house of a given size.

        Args:
            floor_area_m2: Heated floor area.
            location: Where most of the ducts run.
            is_sealed: Whether the joints have been sealed with mastic or foil tape.
            insulation_r: Insulation on the ducts in ft2 F h/Btu.
        """
        leakage = SEALED_LEAKAGE if is_sealed else UNSEALED_LEAKAGE
        return cls(
            supply_area_m2=SUPPLY_AREA_PER_FLOOR_AREA * floor_area_m2,
            return_area_m2=RETURN_AREA_PER_FLOOR_AREA * floor_area_m2,
            supply_leakage=leakage,
            return_leakage=leakage,
            insulation_r=insulation_r,
            location=location,
        )

    def run(self, heat_btu_per_h, airflow_m3_per_h, outdoor_temp_c, room_temp_c=20.0) -> DuctOperatingPoint:
        """Computes the losses while the fan runs steadily.

        Args:
            heat_btu_per_h: Heat that the furnace or heat pump adds to the air.
            airflow_m3_per_h: Airflow at the fan.
            outdoor_temp_c: Outdoor temperature. For a basement, the ground makes the effective value milder.
            room_temp_c: Air temperature in the heated space.

        Raises:
            ValueError: The heat or airflow is not positive.
        """
        heat_btu_per_h, airflow_m3_per_h, outdoor_temp_c, room_temp_c = np.broadcast_arrays(
            *(
                np.asarray(value, dtype=float)
                for value in (heat_btu_per_h, airflow_m3_per_h, outdoor_temp_c, room_temp_c)
            )
        )
        if np.any(heat_btu_per_h <= 0) or np.any(airflow_m3_per_h <= 0):
            raise ValueError("heat_btu_per_h and airflow_m3_per_h must be positive.")
        recovered = self.location.value if self.recovered_fraction is None else self.recovered_fraction
        capacity_btu_per_h_per_k = AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H * airflow_m3_per_h
        temp_rise_k = heat_btu_per_h / capacity_btu_per_h_per_k

        # The space around the ducts settles between room and outdoor temperature. The same two thermal resistances set
        # its temperature and the fraction of the losses recovered.
        duct_space_temp_c = room_temp_c - (1 - recovered) * (room_temp_c - outdoor_temp_c)
        resistance_r = self.bare_duct_r + self.insulation_effectiveness * self.insulation_r
        conductance_btu_per_h_per_m2_k = _FT2_F_PER_M2_K / resistance_r
        supply_kept = np.exp(-conductance_btu_per_h_per_m2_k * self.supply_area_m2 / capacity_btu_per_h_per_k)
        return_kept = np.exp(-conductance_btu_per_h_per_m2_k * self.return_area_m2 / capacity_btu_per_h_per_k)

        furnace_inlet_temp_c = duct_space_temp_c + (1 - self.return_leakage) * return_kept * (
            room_temp_c - duct_space_temp_c
        )
        supply_temp_c = furnace_inlet_temp_c + temp_rise_k
        register_temp_c = duct_space_temp_c + supply_kept * (supply_temp_c - duct_space_temp_c)

        return_loss = (room_temp_c - furnace_inlet_temp_c) / temp_rise_k
        leakage_loss = self.supply_leakage * (supply_temp_c - room_temp_c) / temp_rise_k
        conduction_loss = (1 - self.supply_leakage) * (supply_temp_c - register_temp_c) / temp_rise_k
        delivery_efficiency = 1 - return_loss - leakage_loss - conduction_loss
        return DuctOperatingPoint(
            delivery_efficiency=delivery_efficiency,
            distribution_efficiency=delivery_efficiency + recovered * (1 - delivery_efficiency),
            leakage_loss=leakage_loss,
            conduction_loss=conduction_loss,
            return_loss=return_loss,
            supply_temp_c=supply_temp_c,
        )
