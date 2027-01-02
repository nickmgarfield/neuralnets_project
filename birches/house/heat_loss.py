"""Steady heat loss of a house, as in a heating load calculation.

  compute_zone_loss     Heat loss of a zone on a cold day, by component.
  compute_buildings_ua  Heat loss coefficient (UA) of many buildings at once.

Both run OCHRE at a constant outdoor temperature without sun.
"""

from typing import NamedTuple

import numpy as np

from birches.common.parallel import run_in_parallel
from birches.house.building import Building, Zone
from birches.house.ochre_model import BASEMENT_HEAT_SHARE
from birches.house.weather import OUTDOOR_TEMP_F, WIND_MPH, Site
from birches.house.zone_simulation import HELD_ROOM_TEMP_F, SETTLING_STEPS, ZoneSimulation


class ZoneLoss(NamedTuple):
    """Steady heat loss of a zone, by component.

    Attributes:
        walls_btu_per_h: Heat loss through the walls.
        ceilings_btu_per_h: Heat loss through the ceiling to the attic.
        openings_btu_per_h: Heat loss through windows and doors, without air leakage.
        foundation_btu_per_h: Heat loss to the basement, crawlspace or slab.
        air_leakage_btu_per_h: Heat loss from air leakage.
    """

    walls_btu_per_h: float
    ceilings_btu_per_h: float
    openings_btu_per_h: float
    foundation_btu_per_h: float
    air_leakage_btu_per_h: float

    @property
    def total_btu_per_h(self) -> float:
        """Total heat loss."""
        return sum(self)


# OCHRE surfaces that belong to each component.
_PARTS = {
    "Exterior Wall": "walls",
    "Attic Floor": "ceilings",
    "Foundation Ceiling": "foundation",
    "Floor": "foundation",
}
PARTS = tuple(name.removesuffix("_btu_per_h") for name in ZoneLoss._fields)

# Cache of results, filled by this process and by worker processes. Zones are immutable, so the results stay valid.
_known_losses: dict[tuple, ZoneLoss] = {}
_MAX_KNOWN_LOSSES = 4096
# Starting worker processes only pays off above this many zones.
_MANY_ZONES = 20


def compute_zone_loss(
    zone: Zone, air_changes_at_50_pa: float, outdoor_temp_f: float = OUTDOOR_TEMP_F, wind_mph: float = WIND_MPH
) -> ZoneLoss:
    """Computes the steady heat loss of a zone at 68 F, by component.

    The ground is taken to be as cold as the outdoor air. Results are cached, so repeated calls are instant.

    Args:
        zone (Zone): The zone.
        air_changes_at_50_pa (float): Air leakage (ACH50), such as from Building.compute_air_changes().
        outdoor_temp_f (float): Outdoor temperature.
        wind_mph (float): Wind speed.

    Returns:
        ZoneLoss: Heat loss of each component.

    Raises:
        ValueError: An attribute of the zone that affects the heat loss is unknown.
    """
    case = (zone, air_changes_at_50_pa, outdoor_temp_f, wind_mph)
    if case not in _known_losses:
        _remember_loss(case, _simulate_loss(*case))
    return _known_losses[case]


def _remember_loss(case: tuple, loss: ZoneLoss) -> None:
    _known_losses[case] = loss
    if len(_known_losses) > _MAX_KNOWN_LOSSES:
        _known_losses.pop(next(iter(_known_losses)))


def _simulate_loss(zone: Zone, air_changes_at_50_pa: float, outdoor_temp_f: float, wind_mph: float) -> ZoneLoss:
    site = Site.from_constant_weather(outdoor_temp_f, wind_mph, SETTLING_STEPS + 3)
    simulation = ZoneSimulation(zone, air_changes_at_50_pa, site)
    heat_btu_per_h = simulation.run_until_steady()
    losses = dict.fromkeys(PARTS, 0.0) | {"air_leakage": simulation.compute_air_leakage()}
    if simulation.has_heated_basement:
        losses["foundation"] = BASEMENT_HEAT_SHARE * heat_btu_per_h
    for name, flow in simulation.compute_conduction().items():
        if name in _PARTS:
            losses[_PARTS[name]] += flow
    # OCHRE's windows have no layers, so their heat loss is what remains after subtracting everything else.
    losses["openings"] = heat_btu_per_h - sum(losses.values())
    return ZoneLoss(**{f"{part}_btu_per_h": float(loss) for part, loss in losses.items()})


def compute_buildings_ua(buildings: list[Building]) -> np.ndarray:
    """Computes the heat loss coefficient (UA) of many buildings, by zone and component.

    Args:
        buildings (list[Building]): The buildings. All must have the same number of zones.

    Returns:
        np.ndarray: UA in Btu/h per F, with one row per building, then one per zone, and one column for each of PARTS.
    """
    cases = [
        [(zone, house.compute_air_changes(zone), OUTDOOR_TEMP_F, WIND_MPH) for zone in house.zones]
        for house in buildings
    ]
    losses = {case: _known_losses.get(case) for zones in cases for case in zones}
    new = [case for case, loss in losses.items() if loss is None]
    simulated = (
        [_simulate_loss(*case) for case in new]
        if len(new) < _MANY_ZONES
        else run_in_parallel(_simulate_loss, new, chunk_size=8)
    )
    for case, loss in zip(new, simulated, strict=True):
        losses[case] = loss
        _remember_loss(case, loss)
    return np.array([[losses[case] for case in zones] for zones in cases]) / (HELD_ROOM_TEMP_F - OUTDOOR_TEMP_F)
