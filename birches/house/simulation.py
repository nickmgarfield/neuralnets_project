"""Simulates a house and its heaters hour by hour.

Typical usage example:

  site = Site.from_weather(hours, latitude=44.32, longitude=-69.8)
  heat_pump = HeatPump(24_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE)
  house = HouseSimulation(building, site, heaters=[ZoneHeater(heat_pump, zones=[0])])
  result = house.run_hours(setting_f=np.full((1, 24), 68.0))

Each zone runs in OCHRE, the National Renewable Energy Laboratory's residential building model. HouseSimulation divides
the output of the heaters among the zones. Zones don't exchange heat with each other.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from birches.common.arrays import Numbers
from birches.common.checks import check_finite, check_not_negative, check_positive, check_share
from birches.heater import OperatingPoint, ZoneHeater
from birches.house.building import Building
from birches.house.weather import Site
from birches.house.zone_simulation import HELD_ROOM_TEMP_F, ZoneSimulation

# Recommended length of warm_up(), so that the walls reach realistic temperatures before you use the results.
WARMUP_H = 21 * 24

# Heating capacity is computed at these room temperatures and interpolated in between. This is off by about 0.1%, and
# much faster than calling the heater model every hour.
_INLET_TEMPS_F = np.arange(40.0, 91.0, 10.0)


class HouseResult(NamedTuple):
    """Results of a house simulation. Each array has one column per hour, and one row per zone or heater.

    Attributes:
        heat_btu_per_h: Heat delivered to each zone by the heaters.
        room_temp_f: Room temperature of each zone at the end of the hour.
        unmet_load_btu_per_h: Part of each zone's heating load that the heaters could not meet.
        equipment: Heat output and energy use of each heater.
    """

    heat_btu_per_h: np.ndarray
    room_temp_f: np.ndarray
    unmet_load_btu_per_h: np.ndarray
    equipment: OperatingPoint


class HouseSimulation:
    """An hourly simulation of a house, with heaters controlled by thermostats.

    Attributes:
        index: Start of each hour.
    """

    def __init__(
        self,
        building: Building,
        site: Site,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
        heaters: Sequence[ZoneHeater] | None = None,
        gains_btu_per_h: Numbers | None = None,
        sizes: Numbers | None = None,
    ) -> None:
        """Creates the simulation.

        Args:
            building: The house. Use fill_with_typical() first if some attributes are unknown.
            site: The weather.
            start: First hour to simulate. None starts with the weather.
            end: Last hour to simulate. None ends with the weather.
            heaters: The heaters, each with the zones it heats. If several heat the same zone, the first one in the list
                runs first, and the next one covers what it can't, like the backup for a heat pump. Zones without a
                heater get no heat. None heats every zone perfectly, which gives you the heating loads.
            gains_btu_per_h: Heat from people and appliances in each zone.
            sizes: Scaling factor for the heat loss of each zone, for example to match energy bills. A zone with a
                factor of 2 loses, stores and needs twice as much heat.

        Raises:
            ValueError: An attribute of the building is unknown, a heater refers to a zone that doesn't exist, or
                gains_btu_per_h or sizes doesn't have one value per zone.
        """
        if unknowns := building.list_unknowns():
            raise ValueError("These attributes are unknown: " + "; ".join(unknowns))
        count = len(building.zones)
        if not count:
            raise ValueError("The building has no zones.")
        self._gains = np.zeros(count) if gains_btu_per_h is None else np.asarray(gains_btu_per_h, dtype=float)
        self._sizes = np.ones(count) if sizes is None else np.asarray(sizes, dtype=float)
        if not self._gains.shape == self._sizes.shape == (count,):
            raise ValueError(f"gains_btu_per_h and sizes need one value for each of the {count} zones.")
        check_not_negative(gains_btu_per_h=self._gains)
        check_positive(sizes=self._sizes)
        self._heaters = None if heaters is None else [ZoneHeater(*heater) for heater in heaters]
        if any(not 0 <= zone < count for _, zones in self._heaters or [] for zone in zones):
            raise ValueError(f"Heaters must name zones from 0 to {count - 1}.")
        self._zones = [
            ZoneSimulation(zone, building.compute_air_changes(zone), site, start, end) for zone in building.zones
        ]
        self.index = self._zones[0].index
        self._outdoor_temp_f = site.outdoor_temp_f.loc[start:end].to_numpy()
        self._hour = 0

    def warm_up(self, hour_count: int, setting_f: float = HELD_ROOM_TEMP_F) -> None:
        """Runs the house at a constant temperature to bring its walls to realistic temperatures.

        The zones get whatever heat they need, and the heaters stay off.

        Args:
            hour_count (int): Number of hours to run.
            setting_f (float): Temperature of all zones.

        Raises:
            ValueError: The weather ends before that.
        """
        self._check_hours(hour_count)
        check_finite(setting_f=setting_f)
        for zone, gain, size in zip(self._zones, self._gains, self._sizes, strict=True):
            for _ in range(hour_count):
                zone.run_hour(setting_f=setting_f, gain_btu_per_h=gain / size)
        self._hour += hour_count

    def run_hours(
        self, setting_f: np.ndarray, stove_btu_per_h: np.ndarray | None = None, radiant_share: float = 0.5
    ) -> HouseResult:
        """Simulates the next hours.

        Args:
            setting_f (np.ndarray): Thermostat settings, with one row per zone and one column per hour.
            stove_btu_per_h (np.ndarray | None): Heat from a wood stove, in the same shape.
            radiant_share (float): Fraction of the stove's heat given off as radiation.

        Returns:
            HouseResult: Heat, room temperatures and heater performance for each hour.

        Raises:
            ValueError: An array has the wrong shape or a missing value, or the weather ends before the last hour.
        """
        setting_f = np.asarray(setting_f, dtype=float)
        stove = np.zeros(setting_f.shape) if stove_btu_per_h is None else np.asarray(stove_btu_per_h, dtype=float)
        if setting_f.ndim != 2 or len(setting_f) != len(self._zones):
            raise ValueError(
                f"setting_f needs {len(self._zones)} rows, one for each zone, and a column for each hour. Its shape is "
                f"{setting_f.shape}."
            )
        if stove.shape != setting_f.shape:
            raise ValueError(f"stove_btu_per_h needs the shape of setting_f, {setting_f.shape}, not {stove.shape}.")
        check_finite(setting_f=setting_f)
        check_not_negative(stove_btu_per_h=stove)
        check_share(radiant_share=radiant_share)
        self._check_hours(setting_f.shape[1])
        heat, temps_f, unmet = np.zeros((3, *setting_f.shape))
        heaters = self._heaters or []
        supplied, inlet_temps_f = np.zeros((2, len(heaters), setting_f.shape[1]))
        outdoor_temp_f = self._outdoor_temp_f[self._hour : self._hour + setting_f.shape[1]]
        max_heats = [
            heater.compute_max_heat(outdoor_temp_f[:, None], room_temp_f=_INLET_TEMPS_F) for heater, _ in heaters
        ]
        for hour in range(setting_f.shape[1]):
            start_temps_f = np.array([zone.room_temp_f for zone in self._zones])
            wanted = np.array(
                [
                    size * zone.begin_hour(setting_f[i, hour], gain / size, stove[i, hour] / size, radiant_share)
                    for i, (zone, gain, size) in enumerate(zip(self._zones, self._gains, self._sizes, strict=True))
                ]
            )
            if self._heaters is not None:
                unmet[:, hour] = wanted
            for i, (_, zones) in enumerate(heaters):
                missing = unmet[zones, hour]
                # If a heater keeps up, its zones reach their settings during the hour. If not, they stay close to their
                # current temperature.
                inlet_temp_f = _average_temp(start_temps_f[zones], missing)
                if missing.sum() <= np.interp(inlet_temp_f, _INLET_TEMPS_F, max_heats[i][hour]):
                    inlet_temp_f = _average_temp((start_temps_f[zones] + setting_f[zones, hour]) / 2, missing)
                most = np.interp(inlet_temp_f, _INLET_TEMPS_F, max_heats[i][hour])
                inlet_temps_f[i, hour] = inlet_temp_f
                supplied[i, hour] = min(missing.sum(), most)
                # A heater with several zones meets the same fraction of the load in each.
                unmet[zones, hour] -= missing * min(1.0, most / max(missing.sum(), 1e-9))
            heat[:, hour] = wanted - unmet[:, hour]
            for i, zone in enumerate(self._zones):
                temps_f[i, hour] = zone.end_hour(heat[i, hour] / self._sizes[i])
        self._hour += setting_f.shape[1]
        points = [
            heater.run_at_load(load, outdoor_temp_f=outdoor_temp_f, room_temp_f=inlet_temp_f)
            for (heater, _), load, inlet_temp_f in zip(heaters, supplied, inlet_temps_f, strict=True)
        ]
        stacked = np.array(points).reshape(len(points), len(OperatingPoint._fields), setting_f.shape[1])
        return HouseResult(heat, temps_f, unmet, OperatingPoint(*stacked.swapaxes(0, 1)))

    def _check_hours(self, hour_count: int) -> None:
        """Checks that there is enough weather left, before changing the state of any zone."""
        left = len(self.index) - self._hour
        if hour_count > left:
            raise ValueError(f"The weather has {left} hours left, but {hour_count} are needed.")


def _average_temp(temps_f: np.ndarray, heat_wanted_btu_per_h: np.ndarray) -> float:
    """Averages the temperatures of a heater's zones, weighted by their heating loads."""
    weights = heat_wanted_btu_per_h if heat_wanted_btu_per_h.sum() > 0 else None
    return float(np.average(temps_f, weights=weights))
