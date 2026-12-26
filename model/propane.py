"""Fuel use of propane furnaces, room heaters and condensing boilers.

A furnace heats air, which ducts carry to the rooms. A room heater is a furnace without ducts. A condensing boiler heats
water, and its efficiency depends on how cool that water returns. The method, its accuracy and its limits are described
in docs/ducts-and-propane.md.

Typical usage example:

  furnace = PropaneFurnace(nominal_heat_btu_per_h=60_000, rated_efficiency=0.95)
  ducts = DuctSystem.from_house(floor_area_m2=150.0, location=DuctLocation.BASEMENT)
  result = furnace.run_at_load(load_btu_per_h=17_000, outdoor_temp_c=-5.0, ducts=ducts)
  gallons_per_hour = result.fuel_btu_per_h / BTU_PER_GALLON_PROPANE

Numeric arguments may be scalars or arrays, and are broadcast together. Efficiencies use the higher heating value.
"""

import dataclasses

import numpy as np

from model.boiler import BoilerOperatingPoint, OilBoiler
from model.combustion import PROPANE, Fuel, compute_flue_loss
from model.ducts import AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H, DuctSystem
from model.units import BTU_PER_KWH

# Loss of steady efficiency as installed, from nine furnaces tested in homes and then in a laboratory
# (https://doi.org/10.2172/1220425). The midpoint of two estimates, 0.012 and 0.064.
TYPICAL_INSTALLED_LOSS = 0.038

# 60 F, the middle of the temperature rise that most of the same furnaces were designed for or exceeded.
_TYPICAL_TEMP_RISE_K = 60 / 1.8
# 510 W per 1,000 cfm, a typical value from field studies (LBNL, https://doi.org/10.2172/860385).
_FAN_POWER_KW_PER_M3_PER_H = 0.510 / (1000 * 1.699)

# Fitted by validate_ducts.fit_condensing_boiler to one condensing gas boiler.
_CONDENSING_OXYGEN = 0.05
_CONDENSING_APPROACH_K = -1.1
_CONDENSING_JACKET_LOSS = 0.011
# Same boiler (https://doi.org/10.2172/924431).
_CONDENSING_IDLE_LOSS = 0.0060


@dataclasses.dataclass(frozen=True)
class PropaneFurnace:
    """A propane furnace or room heater with one firing rate.

    Attributes:
        nominal_heat_btu_per_h: Heat output with the burner on continuously.
        rated_efficiency: Annual fuel utilization efficiency (AFUE) from the label, as a fraction.
        installed_loss: Efficiency lost to poor adjustment and undersized ducts. Zero for a perfect installation.
        temp_rise_k: How much the furnace warms the air. Sets the airflow.
        fan_power_kw_per_m3_per_h: Electricity used by the fan per unit of airflow.
    """

    nominal_heat_btu_per_h: float
    rated_efficiency: float
    installed_loss: float = TYPICAL_INSTALLED_LOSS
    temp_rise_k: float = _TYPICAL_TEMP_RISE_K
    fan_power_kw_per_m3_per_h: float = _FAN_POWER_KW_PER_M3_PER_H

    def __post_init__(self):
        if self.nominal_heat_btu_per_h <= 0 or self.temp_rise_k <= 0:
            raise ValueError("nominal_heat_btu_per_h and temp_rise_k must be positive.")
        if not 0 < self.rated_efficiency - self.installed_loss <= 1:
            raise ValueError("rated_efficiency less installed_loss must be above 0 and at most 1.")

    @property
    def airflow_m3_per_h(self) -> float:
        """Airflow while the furnace runs."""
        return self.nominal_heat_btu_per_h / (AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H * self.temp_rise_k)

    def run_at_load(self, load_btu_per_h, outdoor_temp_c=0.0, ducts: DuctSystem | None = None) -> BoilerOperatingPoint:
        """Computes average performance while meeting a load.

        Args:
            load_btu_per_h: Heat needed by the house.
            outdoor_temp_c: Outdoor temperature, which affects only the ducts.
            ducts: Ducts outside the heated space. None for a room heater, or for ducts inside the heated space.

        Returns:
            Performance averaged over the burner's on and off periods. The heat is what benefits the house.

        Raises:
            ValueError: A load is negative.
        """
        load_btu_per_h, outdoor_temp_c = np.broadcast_arrays(
            np.asarray(load_btu_per_h, dtype=float), np.asarray(outdoor_temp_c, dtype=float)
        )
        if np.any(load_btu_per_h < 0):
            raise ValueError("Loads must not be negative.")
        distribution_efficiency = (
            1.0
            if ducts is None
            else ducts.run(self.nominal_heat_btu_per_h, self.airflow_m3_per_h, outdoor_temp_c).distribution_efficiency
        )
        on_fraction = np.minimum(load_btu_per_h / (self.nominal_heat_btu_per_h * distribution_efficiency), 1.0)
        heat_btu_per_h = on_fraction * self.nominal_heat_btu_per_h * distribution_efficiency
        power_kw = on_fraction * self.fan_power_kw_per_m3_per_h * self.airflow_m3_per_h
        # The fan's electricity also ends up as heat in the air, so the burner supplies a little less.
        fuel_btu_per_h = (on_fraction * self.nominal_heat_btu_per_h - power_kw * BTU_PER_KWH) / (
            self.rated_efficiency - self.installed_loss
        )
        return BoilerOperatingPoint(
            heat_btu_per_h=heat_btu_per_h,
            fuel_btu_per_h=fuel_btu_per_h,
            power_kw=power_kw,
            efficiency=np.divide(
                heat_btu_per_h, fuel_btu_per_h, out=np.zeros_like(heat_btu_per_h), where=fuel_btu_per_h > 0
            ),
            unmet_load_btu_per_h=load_btu_per_h - heat_btu_per_h,
        )


@dataclasses.dataclass(frozen=True)
class CondensingBoiler:
    """A condensing boiler that supplies baseboards, radiators or heated floors.

    Attributes:
        nominal_heat_btu_per_h: Heat output with the burner on continuously.
        fuel: Propane or natural gas.
        oxygen_fraction: Oxygen in the dry flue gas, by volume.
        approach_k: Flue gas temperature less return water temperature.
        jacket_loss: Heat lost through the cabinet while the burner is on, as a fraction of the fuel.
        idle_loss_fraction: Fuel needed to keep the boiler warm with no load, as a fraction of the fuel used with the
            burner on continuously.
    """

    nominal_heat_btu_per_h: float
    fuel: Fuel = PROPANE
    oxygen_fraction: float = _CONDENSING_OXYGEN
    approach_k: float = _CONDENSING_APPROACH_K
    jacket_loss: float = _CONDENSING_JACKET_LOSS
    idle_loss_fraction: float = _CONDENSING_IDLE_LOSS

    def compute_steady_efficiency(self, return_water_temp_c) -> np.ndarray:
        """Computes the efficiency with the burner on, for water returning at a given temperature."""
        flue_temp_c = np.asarray(return_water_temp_c, dtype=float) + self.approach_k
        return 1 - self.jacket_loss - compute_flue_loss(self.fuel, flue_temp_c, self.oxygen_fraction)

    def run_at_load(self, load_btu_per_h, return_water_temp_c) -> BoilerOperatingPoint:
        """Computes average performance while meeting a load.

        Args:
            load_btu_per_h: Heat needed by the house.
            return_water_temp_c: Temperature of the water as it comes back from the house.

        Returns:
            Performance averaged over the burner's on and off periods.
        """
        # Scaling the fuel by efficiency lets the oil boiler's treatment of idle losses and electricity apply unchanged.
        reference = OilBoiler(
            self.nominal_heat_btu_per_h, steady_efficiency=1.0, idle_loss_fraction=self.idle_loss_fraction
        )
        result = reference.run_at_load(load_btu_per_h, water_temp_c=return_water_temp_c)
        fuel_btu_per_h = result.fuel_btu_per_h / self.compute_steady_efficiency(return_water_temp_c)
        efficiency = np.divide(
            result.heat_btu_per_h, fuel_btu_per_h, out=np.zeros_like(fuel_btu_per_h), where=fuel_btu_per_h > 0
        )
        return result._replace(fuel_btu_per_h=fuel_btu_per_h, efficiency=efficiency)
