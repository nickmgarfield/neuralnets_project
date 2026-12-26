"""Fuel use of an oil-fired boiler that supplies hot water to baseboards or radiators.

Predicts fuel and electricity use from the heating and hot water load. A boiler loses heat for as long as it is kept
hot, whether or not the house needs heat, so its efficiency depends on load. The method, its accuracy and its limits are
described in docs/oil-boiler-model.md.

Typical usage example:

  boiler = OilBoiler.from_inspection(nominal_heat_kw=30.0, combustion_efficiency=0.84, control=BoilerControl.KEPT_WARM)
  result = boiler.run_at_load(load_kw=4.0, hot_water_load_kw=0.5)
  gallons_per_hour = result.fuel_kw / KWH_PER_GALLON

Numeric arguments may be scalars or arrays, and are broadcast together. Efficiencies use the higher heating value of the
fuel, as US ratings do.
"""

import dataclasses
import enum
from typing import NamedTuple

import numpy as np
from scipy import optimize

# Heating oil contains 138,500 Btu per US gallon (https://www.eia.gov/energyexplained/units-and-calculators/).
KWH_PER_GALLON = 138_500 / 3412.14

ROOM_TEMP_C = 20.0
# Water at 180 F, the usual high limit setting.
DESIGN_WATER_TEMP_C = 82.0

# Medians of the laboratory tests, from `python -m model.validate_boiler`.
_COMBUSTION_TO_STEADY_LOSS = 0.051
_TYPICAL_STEADY_EFFICIENCY = 0.792
_TYPICAL_IDLE_LOSS_FRACTIONS = {"kept_warm": 0.0175, "cold_start": 0.0044, "tank": 0.0060}

# Idle loss grows with the difference between water and room temperature raised to this power. From two boilers
# tested at two temperatures each, so it is less certain than the rest of the model.
_IDLE_LOSS_TEMP_EXPONENT = 2.0

# Medians of three units (https://doi.org/10.2172/924431).
_TYPICAL_BURNER_POWER_KW = 0.20
_TYPICAL_CIRCULATOR_POWER_KW = 0.10

# Expected size of the calibration errors, beyond which a test counts as an outlier.
_CALIBRATION_ERROR_SCALE = 0.03


class BoilerControl(enum.Enum):
    """How the boiler behaves between calls for heat.

    Attributes:
        KEPT_WARM: The burner keeps the boiler hot at all times. Always the case with a tankless coil for hot water.
        COLD_START: The boiler may cool down, or its heat is purged into the house or a hot water tank.
        TANK: A water heater, or a unit that stores heating water in an insulated tank.
    """

    KEPT_WARM = "kept_warm"
    COLD_START = "cold_start"
    TANK = "tank"


class BoilerOperatingPoint(NamedTuple):
    """Performance under given conditions.

    Attributes:
        heat_kw: Heat delivered to the heating and hot water loads.
        fuel_kw: Energy content of the fuel used.
        power_kw: Electricity used by the burner and circulator.
        efficiency: Heat delivered divided by fuel energy. Zero when idle.
        unmet_load_kw: Load beyond what the boiler can deliver.
    """

    heat_kw: np.ndarray
    fuel_kw: np.ndarray
    power_kw: np.ndarray
    efficiency: np.ndarray
    unmet_load_kw: np.ndarray


@dataclasses.dataclass(frozen=True)
class OilBoiler:
    """An oil boiler and its controls.

    Attributes:
        nominal_heat_kw: Heat output with the burner on continuously. Labels call this the DOE or heating capacity.
        steady_efficiency: Efficiency with the burner on continuously, including heat lost through the jacket.
        idle_loss_fraction: Fuel needed to keep the boiler ready with no load, as a fraction of the fuel used with the
            burner on continuously.
        burner_power_kw: Electricity used while the burner is on.
        circulator_power_kw: Electricity used while water circulates through the baseboards.
        distribution_heat_kw: Heat the baseboards emit while water circulates. None assumes the same as nominal heat.
    """

    nominal_heat_kw: float
    steady_efficiency: float = _TYPICAL_STEADY_EFFICIENCY
    idle_loss_fraction: float = _TYPICAL_IDLE_LOSS_FRACTIONS["kept_warm"]
    burner_power_kw: float = _TYPICAL_BURNER_POWER_KW
    circulator_power_kw: float = _TYPICAL_CIRCULATOR_POWER_KW
    distribution_heat_kw: float | None = None

    def __post_init__(self):
        if self.nominal_heat_kw <= 0:
            raise ValueError("nominal_heat_kw must be positive.")
        if not 0 < self.steady_efficiency <= 1:
            raise ValueError("steady_efficiency must be above 0 and at most 1.")
        if not 0 <= self.idle_loss_fraction < 1:
            raise ValueError("idle_loss_fraction must be at least 0 and below 1.")
        if self.distribution_heat_kw is not None and self.distribution_heat_kw <= 0:
            raise ValueError("distribution_heat_kw must be positive.")

    @classmethod
    def from_inspection(
        cls, nominal_heat_kw: float, combustion_efficiency: float, control: BoilerControl
    ) -> "OilBoiler":
        """Creates a boiler from what a service visit can establish.

        Args:
            nominal_heat_kw: Heat output with the burner on continuously, from the label.
            combustion_efficiency: Efficiency measured in the flue, usually written on the service tag.
            control: How the boiler behaves between calls for heat.

        Returns:
            A boiler with the typical jacket and idle losses of its kind.
        """
        return cls(
            nominal_heat_kw=nominal_heat_kw,
            steady_efficiency=combustion_efficiency - _COMBUSTION_TO_STEADY_LOSS,
            idle_loss_fraction=_TYPICAL_IDLE_LOSS_FRACTIONS[control.value],
        )

    @property
    def nominal_fuel_kw(self) -> float:
        """Fuel energy used with the burner on continuously."""
        return self.nominal_heat_kw / self.steady_efficiency

    def run_at_load(self, load_kw, hot_water_load_kw=0.0, water_temp_c=DESIGN_WATER_TEMP_C) -> BoilerOperatingPoint:
        """Computes average performance while meeting a load.

        Args:
            load_kw: Heat needed by the house.
            hot_water_load_kw: Heat needed for domestic hot water, if the boiler supplies it.
            water_temp_c: Boiler water temperature. An outdoor reset control lowers this in mild weather.

        Returns:
            Performance averaged over the burner's on and off periods. With no load, the fuel is the idle loss.

        Raises:
            ValueError: A load is negative.
        """
        load_kw, hot_water_load_kw, water_temp_c = np.broadcast_arrays(
            *(np.asarray(value, dtype=float) for value in (load_kw, hot_water_load_kw, water_temp_c))
        )
        if np.any(load_kw < 0) or np.any(hot_water_load_kw < 0):
            raise ValueError("Loads must not be negative.")
        total_load_kw = load_kw + hot_water_load_kw
        heat_kw = np.minimum(total_load_kw, self.nominal_heat_kw)
        heat_fraction = heat_kw / self.nominal_heat_kw

        # The loss while the burner is on is already part of the steady efficiency, so the idle loss applies only to the
        # rest of the time.
        temp_factor = (
            np.maximum(water_temp_c - ROOM_TEMP_C, 0) / (DESIGN_WATER_TEMP_C - ROOM_TEMP_C)
        ) ** _IDLE_LOSS_TEMP_EXPONENT
        idle_loss_fraction = self.idle_loss_fraction * temp_factor
        fuel_fraction = heat_fraction + idle_loss_fraction * (1 - heat_fraction)
        fuel_kw = fuel_fraction * self.nominal_fuel_kw

        distribution_heat_kw = self.distribution_heat_kw or self.nominal_heat_kw
        circulator_on_fraction = np.minimum(load_kw / distribution_heat_kw, 1.0)
        power_kw = fuel_fraction * self.burner_power_kw + circulator_on_fraction * self.circulator_power_kw
        return BoilerOperatingPoint(
            heat_kw=heat_kw,
            fuel_kw=fuel_kw,
            power_kw=power_kw,
            efficiency=np.divide(heat_kw, fuel_kw, out=np.zeros_like(heat_kw), where=fuel_kw > 0),
            unmet_load_kw=total_load_kw - heat_kw,
        )

    def calibrate_to_tests(self, heat_kw, fuel_kw) -> "OilBoiler":
        """Fits the steady efficiency and idle loss to measured performance.

        Args:
            heat_kw: Average heat output in each test. Zero for an idle test.
            fuel_kw: Average fuel energy used in each test.

        Returns:
            A copy of this boiler with the fitted values.

        Raises:
            ValueError: There are fewer than two tests, or a fuel use is not positive.
        """
        heat_kw, fuel_kw = np.broadcast_arrays(np.asarray(heat_kw, dtype=float), np.asarray(fuel_kw, dtype=float))
        if heat_kw.size < 2:
            raise ValueError("At least two tests are needed.")
        if np.any(fuel_kw <= 0):
            raise ValueError("fuel_kw must be positive.")

        def create_candidate(parameters):
            steady_efficiency, log_idle_loss_fraction = parameters
            return dataclasses.replace(
                self, steady_efficiency=steady_efficiency, idle_loss_fraction=np.exp(log_idle_loss_fraction)
            )

        solution = optimize.least_squares(
            lambda parameters: np.log(create_candidate(parameters).run_at_load(heat_kw).fuel_kw / fuel_kw),
            x0=(self.steady_efficiency, np.log(self.idle_loss_fraction)),
            bounds=((0.3, np.log(1e-4)), (1.0, np.log(0.2))),
            loss="soft_l1",
            f_scale=_CALIBRATION_ERROR_SCALE,
        )
        return create_candidate(solution.x.tolist())
