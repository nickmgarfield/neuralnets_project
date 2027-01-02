"""The part of the boiler model that all boilers share.

It covers idle losses, domestic hot water, the heat output of the baseboards and electricity use. Each type of boiler
adds its own steady-state efficiency in its own module.
"""

import abc
import dataclasses

import numpy as np

from birches.common.arrays import Numbers, broadcast_floats
from birches.common.checks import check_not_negative, check_positive
from birches.fuel import Fuel
from birches.heater import RATING_ROOM_TEMP_F, EnergySource, OperatingPoint

# Typical high-limit setting.
DESIGN_WATER_TEMP_F = 180.0

# Idle loss is proportional to this power of the difference between water and room temperature. It comes from only
# two boilers, each tested at two temperatures, so it is less certain than the rest of the model.
_IDLE_LOSS_TEMP_EXPONENT = 2.0

# Medians of three boilers (https://doi.org/10.2172/924431). For an 85,000 Btu/h condensing boiler, the burner power
# comes to 2.0 kWh per million Btu of fuel. Field meters on condensing boilers in three homes suggest 1.8 to 5.5 without
# standby, but one gas meter was suspect and one home's totals disagree (https://docs.nlr.gov/docs/fy14osti/60200.pdf,
# tables 12 to 22).
_TYPICAL_BURNER_POWER_KW = 0.20
_TYPICAL_CIRCULATOR_POWER_KW = 0.10

# Home boilers are pressurized, which keeps the water liquid up to about 250 F.
_WATER_TEMP_RANGE_F = (32.0, 250.0)

# Typical design value for baseboard loops (https://docs.nlr.gov/docs/fy13osti/57826.pdf).
_TYPICAL_WATER_TEMP_DROP_F = 20.0

# Rating conditions for baseboards: average water temperature and entering air temperature. Published ratings also add
# 15% for a "heating effect factor", which is not real heat from the water. From a manufacturer's catalog
# (https://slantfin.com/images/stories/Technical-Literature/ratings_fineline15_r.pdf).
_BASEBOARD_RATING_WATER_TEMP_F = 180.0
_BASEBOARD_RATING_AIR_TEMP_F = 65.0
_BASEBOARD_HEATING_EFFECT = 1.15
# Baseboard output is proportional to this power of the difference between water and air temperature. Median of four
# published rating tables, from `python -m studies.validate_boiler`.
_BASEBOARD_TEMP_EXPONENT = 1.33


@dataclasses.dataclass(frozen=True, kw_only=True)
class Boiler(abc.ABC):
    """Base class for boilers that heat a house through baseboards, radiators or radiant floors.

    Use OilBoiler or CondensingBoiler. Each one supplies the fuel, the steady-state efficiency and the water
    temperature, and this class does the rest.

    The efficiency and idle loss come from laboratory tests. Boilers have no field factor, because too few have been
    measured in homes.

    Attributes:
        nominal_heat_btu_per_h: Heat output with the burner running continuously. Labels call this the DOE heating
            capacity.
        idle_loss_fraction: Fuel needed to keep the boiler hot with no load, as a fraction of the fuel used at full
            fire. Given for 180 F supply water and a 70 F room. Cooler water loses less.
        burner_power_kw: Power draw of the burner while it fires.
        circulator_power_kw: Power draw of the circulator pump while it runs.
        baseboard_rating_btu_per_h: Total rated output of the baseboards at 180 F average water temperature, typically
            550 to 730 Btu/h per foot. Limits how much heat reaches the rooms. None means the baseboards are never the
            limit.
        hot_water_load_btu_per_h: Average domestic hot water load, if the boiler also makes hot water. Hot water has
            priority over space heating. Its fuel is counted, but its heat is not counted as delivered to the rooms.
        water_temp_drop_f: Temperature drop of the water on its way around the heating loop.
    """

    nominal_heat_btu_per_h: float = dataclasses.field(kw_only=False)
    idle_loss_fraction: float
    burner_power_kw: float = _TYPICAL_BURNER_POWER_KW
    circulator_power_kw: float = _TYPICAL_CIRCULATOR_POWER_KW
    baseboard_rating_btu_per_h: float | None = None
    hot_water_load_btu_per_h: float = 0.0
    water_temp_drop_f: float = _TYPICAL_WATER_TEMP_DROP_F

    def __post_init__(self) -> None:
        check_positive(
            nominal_heat_btu_per_h=self.nominal_heat_btu_per_h,
            baseboard_rating_btu_per_h=self.baseboard_rating_btu_per_h,
        )
        check_not_negative(
            burner_power_kw=self.burner_power_kw,
            circulator_power_kw=self.circulator_power_kw,
            water_temp_drop_f=self.water_temp_drop_f,
        )
        if not 0 <= self.idle_loss_fraction < 1:
            raise ValueError("idle_loss_fraction must be at least 0 and below 1.")
        if not 0 <= self.hot_water_load_btu_per_h < self.nominal_heat_btu_per_h:
            raise ValueError("hot_water_load_btu_per_h must be at least 0 and below the nominal heat.")

    @property
    @abc.abstractmethod
    def fuel(self) -> Fuel:
        """Fuel the boiler burns."""

    @property
    @abc.abstractmethod
    def steady_efficiency(self) -> float:
        """Steady-state efficiency with the burner running continuously, after flue and jacket losses."""

    @property
    @abc.abstractmethod
    def supply_water_temp_f(self) -> float:
        """Temperature of the water leaving the boiler for the house."""

    @property
    def nominal_fuel_btu_per_h(self) -> float:
        """Fuel use with the burner running continuously."""
        return self.nominal_heat_btu_per_h / self.steady_efficiency

    @property
    def energy_source(self) -> EnergySource:
        """What the boiler runs on."""
        return self.fuel.source

    def compute_max_heat(
        self, outdoor_temp_f: Numbers | None = None, *, room_temp_f: Numbers = RATING_ROOM_TEMP_F
    ) -> np.ndarray:
        """Computes the heating capacity left for the rooms after domestic hot water, limited by the baseboards.

        Args:
            outdoor_temp_f (float | np.ndarray): Outdoor temperature. Has no effect on a boiler.
            room_temp_f (float | np.ndarray): Room temperature, which affects the baseboard output.

        Returns:
            np.ndarray: Heating capacity in Btu/h.
        """
        room_temps_f, _ = broadcast_floats(room_temp_f, 0.0 if outdoor_temp_f is None else outdoor_temp_f)
        spare_heat_btu_per_h = self.nominal_heat_btu_per_h - self.hot_water_load_btu_per_h
        return np.asarray(np.minimum(spare_heat_btu_per_h, self._compute_emitted_heat(room_temps_f)))

    def run_at_load(
        self,
        load_btu_per_h: Numbers,
        *,
        outdoor_temp_f: Numbers | None = None,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    ) -> OperatingPoint:
        """Computes the heat output and energy use at a given heating load.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature. Has no effect on a boiler.
            room_temp_f (float | np.ndarray): Room temperature, which affects the baseboard output and the idle loss.

        Returns:
            OperatingPoint: Averages over the burner's on and off cycles. At zero load, the fuel use is the idle
            loss.

        Raises:
            ValueError: A load is below zero.
        """
        load_btu_per_h, room_temp_f, _ = broadcast_floats(
            load_btu_per_h, room_temp_f, 0.0 if outdoor_temp_f is None else outdoor_temp_f
        )
        if np.any(load_btu_per_h < 0):
            raise ValueError("Loads must not be negative.")
        heat_btu_per_h = np.minimum(load_btu_per_h, self.compute_max_heat(outdoor_temp_f, room_temp_f=room_temp_f))
        heat_fraction = (heat_btu_per_h + self.hot_water_load_btu_per_h) / self.nominal_heat_btu_per_h
        fuel_fraction = self._compute_fuel_fraction(heat_fraction, room_temp_f)

        # If the load is above capacity, the circulator runs all the time.
        emitted_btu_per_h = self._compute_emitted_heat(room_temp_f)
        circulator_on_fraction = np.where(load_btu_per_h > 0, 1.0, 0.0)
        can_satisfy = load_btu_per_h < emitted_btu_per_h
        np.divide(load_btu_per_h, emitted_btu_per_h, out=circulator_on_fraction, where=can_satisfy)
        return OperatingPoint.from_values(
            heat_btu_per_h=heat_btu_per_h,
            power_kw=fuel_fraction * self.burner_power_kw + circulator_on_fraction * self.circulator_power_kw,
            fuel_btu_per_h=fuel_fraction * self.nominal_fuel_btu_per_h,
            unmet_load_btu_per_h=load_btu_per_h - heat_btu_per_h,
        )

    def compute_running_power(
        self,
        load_btu_per_h: Numbers,
        *,
        outdoor_temp_f: Numbers | None = None,
        room_temp_f: Numbers = RATING_ROOM_TEMP_F,
    ) -> np.ndarray:
        """Computes the power draw while the burner fires and the circulator runs.

        Args:
            load_btu_per_h (float | np.ndarray): Heating load of the rooms.
            outdoor_temp_f (float | np.ndarray): Outdoor temperature. Has no effect on a boiler.
            room_temp_f (float | np.ndarray): Room temperature.

        Returns:
            np.ndarray: Power draw in kW. The burner counts whenever the boiler burns fuel, even just to stay hot. The
            circulator counts whenever there is a heating load.

        Raises:
            ValueError: A load is below zero.
        """
        point = self.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temp_f, room_temp_f=room_temp_f)
        load_btu_per_h = point.heat_btu_per_h + point.unmet_load_btu_per_h
        return np.asarray(
            np.where(point.fuel_btu_per_h > 0, self.burner_power_kw, 0.0)
            + np.where(load_btu_per_h > 0, self.circulator_power_kw, 0.0)
            + 0.0 * point.power_kw  # Keep NaN inputs as NaN.
        )

    def _compute_emitted_heat(self, room_temp_f: np.ndarray) -> np.ndarray:
        """Computes the baseboard output while the circulator runs."""
        if self.baseboard_rating_btu_per_h is None:
            return np.full(np.shape(room_temp_f), self.nominal_heat_btu_per_h)
        average_water_temp_f = self.supply_water_temp_f - self.water_temp_drop_f / 2
        rating_difference_f = _BASEBOARD_RATING_WATER_TEMP_F - _BASEBOARD_RATING_AIR_TEMP_F
        relative_difference = np.maximum(average_water_temp_f - room_temp_f, 0) / rating_difference_f
        rated_heat_btu_per_h = self.baseboard_rating_btu_per_h / _BASEBOARD_HEATING_EFFECT
        return rated_heat_btu_per_h * relative_difference**_BASEBOARD_TEMP_EXPONENT

    def _compute_fuel_fraction(self, heat_fraction: np.ndarray, room_temp_f: np.ndarray | float) -> np.ndarray:
        """Computes fuel use from heat output, both as fractions of their full-fire values."""
        # The idle loss was measured against the hottest water in the boiler, so it scales with the supply
        # temperature.
        temp_factor = (
            np.maximum(self.supply_water_temp_f - room_temp_f, 0) / (DESIGN_WATER_TEMP_F - RATING_ROOM_TEMP_F)
        ) ** _IDLE_LOSS_TEMP_EXPONENT
        # The steady-state efficiency already includes the losses while the burner fires, so the idle loss applies
        # only to the rest of the time.
        return heat_fraction + self.idle_loss_fraction * temp_factor * (1 - heat_fraction)


def check_water_temp(**temps_f: float) -> None:
    """Checks that boiler water temperatures are between freezing and boiling.

    Args:
        **temps_f (float): Water temperatures, by argument name.

    Raises:
        ValueError: A temperature is outside the range of home boilers.
    """
    lowest_f, highest_f = _WATER_TEMP_RANGE_F
    for name, temp_f in temps_f.items():
        if not lowest_f <= temp_f <= highest_f:
            raise ValueError(f"{name} must be between {lowest_f:.0f} and {highest_f:.0f} F, not {temp_f!r}.")
