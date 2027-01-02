"""Simulates one zone of a house hour by hour in OCHRE.

OCHRE (https://doi.org/10.1016/j.apenergy.2021.116732) divides each wall, floor and ceiling into layers that store heat.
It tracks sunlight through the windows and radiation between surfaces, and models the attic and basement as separate
spaces.

Typical usage example:

  site = Site.from_constant_weather(outdoor_temp_f=20, hour_count=100)
  simulation = ZoneSimulation(zone, air_changes_at_50_pa=9, site=site)
  heat = [simulation.run_hour(setting_f=68) for _ in simulation.index]

Only this module and birches.house.ochre_model deal with OCHRE directly.
"""

import datetime
import pathlib
import tempfile

import numpy as np
import pandas as pd

from birches.common.checks import check_finite
from birches.common.units import W_PER_BTU_PER_H, celsius_to_fahrenheit, fahrenheit_to_celsius
from birches.house.building import FoundationType, Zone
from birches.house.ochre_loader import Envelope, envelope_utils
from birches.house.ochre_model import (
    BASEMENT_HEAT_SHARE,
    OUTDOOR_SURFACES,
    create_boundaries,
    create_spaces,
    write_library,
)
from birches.house.weather import SUN_COLUMNS, Site

# Room temperature for steady heat loss, and at the start of a simulation.
HELD_ROOM_TEMP_F = 68.0
# Maximum number of hours that run_until_steady() simulates.
SETTLING_STEPS = 12


class ZoneSimulation:
    """An hourly simulation of one zone.

    Call run_hour() once per hour. If the heat output depends on the heating load, split the hour in two: begin_hour()
    returns the load, and end_hour() takes the heat that your equipment delivers.

    Attributes:
        index: Start of each hour.
        room_temp_f: Current room temperature.
    """

    def __init__(
        self,
        zone: Zone,
        air_changes_at_50_pa: float,
        site: Site,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> None:
        """Creates the simulation. It starts in steady state at 68 F with the first hour of weather.

        Args:
            zone: The zone.
            air_changes_at_50_pa: Air leakage (ACH50), such as from Building.compute_air_changes().
            site: The weather.
            start: First hour to simulate. None starts with the weather.
            end: Last hour to simulate. None ends with the weather.

        Raises:
            ValueError: An attribute of the zone is unknown, or the weather is empty or has gaps.
        """
        if unknowns := zone.list_unknowns():
            raise ValueError(f"These attributes of the {zone.name} are unknown: " + ", ".join(unknowns))
        boundaries = create_boundaries(zone)
        weather = site.weather.loc[start:end]
        self.index = weather.index
        if self.index.empty:
            raise ValueError("The weather has no hours between the start and the end.")
        check_finite(weather=weather)
        self._hours_left = len(self.index)
        weather = weather.tz_localize(None)
        if (weather[list(SUN_COLUMNS)] > 0).any(axis=None):
            weather = envelope_utils.calculate_solar_irradiance(weather, "UTC", site.location, boundaries, verbosity=1)
        else:
            dark = {f"{name} Irradiance (W)": 0.0 for name in boundaries if name in OUTDOOR_SURFACES}
            weather = weather.assign(**dark)
        # Heat from people is part of the gains passed to begin_hour().
        weather["Occupancy (Persons)"] = 0.0
        # OCHRE drops the last hour it is given.
        weather = pd.concat([weather, weather.iloc[-1:]])
        # OCHRE can't simulate across New Year's Day. The date no longer matters once the sunlight has been computed.
        weather.index = pd.date_range("2001-01-01", periods=len(weather), freq="h")
        with tempfile.TemporaryDirectory() as folder:
            self._envelope = Envelope(
                zones=create_spaces(zone, air_changes_at_50_pa),
                boundaries=boundaries,
                location=site.location,
                schedule=weather,
                initial_schedule=weather.iloc[0].to_dict(),
                initial_temp_setpoint=fahrenheit_to_celsius(HELD_ROOM_TEMP_F),
                start_time=weather.index[0].to_pydatetime(),
                time_res=datetime.timedelta(hours=1),
                duration=datetime.timedelta(hours=len(weather) - 1),
                save_results=False,
                main_sim_name="house",
                verbosity=0,
                **write_library(boundaries, pathlib.Path(folder)),
            )
        self._rooms = self._envelope.indoor_zone
        self._rooms.open_window_area = None  # Windows stay closed.
        self._basement = (
            self._envelope.zones.get("Foundation") if (zone.foundation.kind is FoundationType.HEATED_BASEMENT) else None
        )
        self.room_temp_f = HELD_ROOM_TEMP_F

    @property
    def has_heated_basement(self) -> bool:
        """Whether some of the heat goes to a basement."""
        return self._basement is not None

    def begin_hour(
        self,
        setting_f: float = HELD_ROOM_TEMP_F,
        gain_btu_per_h: float = 0.0,
        stove_btu_per_h: float = 0.0,
        radiant_share: float = 0.5,
    ) -> float:
        """Starts an hour and computes its heating load.

        Args:
            setting_f (float): Thermostat setting.
            gain_btu_per_h (float): Heat from people and appliances, added to the air.
            stove_btu_per_h (float): Heat from a wood stove.
            radiant_share (float): Fraction of the stove's heat that is radiated to the walls, floor and furniture.

        Returns:
            float: Heating load: the heat in Btu/h that brings the rooms to the setting by the end of the hour. 0 if
            they are already warm enough.

        Raises:
            ValueError: There is no weather left.
        """
        if not self._hours_left:
            raise ValueError(f"The weather ends after {len(self.index)} hours.")
        self._hours_left -= 1
        envelope, rooms = self._envelope, self._rooms
        envelope.update_inputs()
        inputs = envelope.inputs_init
        radiant_w = stove_btu_per_h * radiant_share * W_PER_BTU_PER_H
        inputs[rooms.h_idx] += (gain_btu_per_h + stove_btu_per_h) * W_PER_BTU_PER_H - radiant_w
        if radiant_w:
            # Same as OCHRE does for sunlight: each surface absorbs its share and passes some of it on to the air.
            for surface in rooms.surfaces:
                absorbed_w = radiant_w * surface.window_view_factor
                if surface.h_idx is not None and surface.t_idx is not None:
                    inputs[surface.h_idx] += absorbed_w * surface.radiation_frac
                    absorbed_w *= 1 - surface.radiation_frac
                inputs[rooms.h_idx] += absorbed_w
        target_c = fahrenheit_to_celsius(setting_f)
        if self._basement:
            shares = {rooms.h_idx: 1 - BASEMENT_HEAT_SHARE, self._basement.h_idx: BASEMENT_HEAT_SHARE}
            needed_w = envelope.solve_for_inputs(rooms.t_idx, list(shares), target_c, u_ratios=list(shares.values()))
        else:
            needed_w = envelope.solve_for_inputs(rooms.t_idx, [rooms.h_idx], target_c)
        return max(0.0, float(needed_w) / W_PER_BTU_PER_H)

    def end_hour(self, heat_btu_per_h: float) -> float:
        """Finishes the hour with the heat that was delivered.

        Args:
            heat_btu_per_h (float): Average heat output of the equipment during the hour.

        Returns:
            float: Room temperature at the end of the hour, in F.
        """
        heat_w = heat_btu_per_h * W_PER_BTU_PER_H
        if self._basement:
            self._basement.hvac_sens_gain = BASEMENT_HEAT_SHARE * heat_w
            heat_w *= 1 - BASEMENT_HEAT_SHARE
        self._rooms.hvac_sens_gain = heat_w
        self._envelope.update_model()
        self._envelope.update_results()
        self.room_temp_f = celsius_to_fahrenheit(float(self._rooms.temperature))
        return self.room_temp_f

    def run_hour(
        self,
        heat_btu_per_h: float | None = None,
        *,
        setting_f: float = HELD_ROOM_TEMP_F,
        gain_btu_per_h: float = 0.0,
        stove_btu_per_h: float = 0.0,
        radiant_share: float = 0.5,
    ) -> float:
        """Simulates one hour.

        Args:
            heat_btu_per_h (float | None): Heat to deliver. None delivers the full heating load.
            setting_f (float): Thermostat setting.
            gain_btu_per_h (float): Heat from people and appliances, added to the air.
            stove_btu_per_h (float): Heat from a wood stove.
            radiant_share (float): Fraction of the stove's heat that is radiated to the walls, floor and furniture.

        Returns:
            float: Heat delivered, in Btu/h.
        """
        needed = self.begin_hour(setting_f, gain_btu_per_h, stove_btu_per_h, radiant_share)
        heat = needed if heat_btu_per_h is None else heat_btu_per_h
        self.end_hour(heat)
        return heat

    def run_until_steady(self) -> float:
        """Brings the zone to steady state at 68 F with the current weather.

        OCHRE's equations are linear within an hour, so the steady state can be solved directly. Radiation and air
        leakage depend on the result, so the hour is repeated until nothing changes.

        Returns:
            float: Heating load at steady state, in Btu/h.
        """
        envelope, rooms = self._envelope, self._rooms
        heat_share = np.zeros(envelope.nu)
        heat_share[rooms.h_idx] = 1.0
        if self._basement:
            heat_share[rooms.h_idx], heat_share[self._basement.h_idx] = 1 - BASEMENT_HEAT_SHARE, BASEMENT_HEAT_SHARE
        # states = A states + B (inputs + extra heat), with the room at 68 F
        count = len(envelope.states)
        system = np.zeros((count + 1, count + 1))
        system[:count, :count] = np.eye(count) - envelope.A
        system[:count, count] = -envelope.B @ heat_share
        system[count, :count] = envelope.C[rooms.t_idx]
        heat = 0.0
        for _ in range(SETTLING_STEPS):
            heat = self.run_hour()
            target = np.append(envelope.B @ envelope.inputs, fahrenheit_to_celsius(HELD_ROOM_TEMP_F))
            # Move only halfway, because the attic temperature of a wide, uninsulated house would otherwise oscillate
            # and diverge.
            envelope.next_states = (envelope.states + np.linalg.solve(system, target)[:count]) / 2
            envelope.next_outputs = envelope.C @ envelope.next_states + envelope.D @ envelope.inputs
            envelope.update_results()
        for _ in range(2):
            heat = self.run_hour()
        return heat

    def compute_air_leakage(self) -> float:
        """Computes the heat loss from air leakage in the last hour.

        Returns:
            float: Heat loss in Btu/h.
        """
        return -float(self._rooms.inf_heat) / W_PER_BTU_PER_H

    def compute_conduction(self) -> dict[str, float]:
        """Computes the heat flow from the rooms into each surface in the last hour.

        Returns:
            dict[str, float]: Heat flow in Btu/h, by OCHRE's name for the surface.
        """
        states = self._envelope.get_states()
        flows = {}
        for surface in self._envelope.boundaries:
            if surface.int_zone_label == self._rooms.label and len(surface.all_nodes) > 1:
                inner, outer = surface.all_nodes[-1], surface.all_nodes[-2]
                if (outer, inner) in surface.resistors:
                    heat_w = (states[f"T_{inner}"] - states[f"T_{outer}"]) / surface.resistors[(outer, inner)]
                    flows[surface.name] = float(heat_w) / W_PER_BTU_PER_H
        return flows
