"""Surface areas of a house, computed from its dimensions.

Typical usage example:

  areas = compute_surface_areas(zone)
  print(areas.walls_ft2, areas.windows_ft2)
"""

import math
from typing import NamedTuple

from birches.common.checks import get_known
from birches.house.building import FoundationType, OpeningType, Side, Zone
from birches.house.windows import Glazing

# ASSUMED: roof pitch.
ROOF_PITCH_DEG = 35.0


class SurfaceAreas(NamedTuple):
    """Surface areas of a zone.

    Attributes:
        walls_ft2: Exterior walls, without windows and doors.
        windows_by_side_ft2: Windows on each side. Windows with an unknown side are spread evenly over all sides.
        windows_by_glazing_ft2: The same windows by window type. None is the key for windows of unknown type.
        doors_ft2: Exterior doors.
        shared_wall_ft2: Wall shared with another heated zone.
        ceiling_ft2: Ceiling below the attic.
        roof_ft2: Both slopes of the roof.
        gables_ft2: Both gable ends of the attic.
        foundation_wall_ft2: Foundation wall below the ground. 0 for a slab.
        rim_ft2: Exposed foundation wall and rim joist above the ground. 0 for a slab.
    """

    walls_ft2: float
    windows_by_side_ft2: dict[Side, float]
    windows_by_glazing_ft2: tuple[tuple[Glazing | None, float], ...]
    doors_ft2: float
    shared_wall_ft2: float
    ceiling_ft2: float
    roof_ft2: float
    gables_ft2: float
    foundation_wall_ft2: float
    rim_ft2: float

    @property
    def windows_ft2(self) -> float:
        """Total window area."""
        return sum(self.windows_by_side_ft2.values())


def compute_attic_height(zone: Zone) -> float:
    """Computes the height of the attic at the ridge. The ridge runs along the longer side of the zone.

    Args:
        zone (Zone): The zone. Its width_ft and length_ft must be known.

    Returns:
        float: Height in feet.
    """
    return _get_width(zone) / 2 * math.tan(math.radians(ROOF_PITCH_DEG))


def compute_surface_areas(zone: Zone) -> SurfaceAreas:
    """Computes the surface areas of a zone.

    Args:
        zone (Zone): The zone. Its dimensions must be known.

    Returns:
        SurfaceAreas: The areas.

    Raises:
        ValueError: A dimension is unknown, the windows and doors are larger than the walls, or wall_above_neighbor_ft2
            is larger than the shared wall.

    Example:
        >>> from birches.house import FoundationConstruction
        >>> slab = FoundationConstruction(FoundationType.SLAB)
        >>> zone = Zone("house", width_ft=20, length_ft=30, stories=1, ceiling_height_ft=8, foundation=slab)
        >>> compute_surface_areas(zone).walls_ft2
        800.0
    """
    windows = [(item, item.glazing or zone.glazing) for item in zone.heated_openings if item.kind is OpeningType.WINDOW]
    doors_ft2 = sum(item.area_ft2 for item in zone.heated_openings if item.kind is OpeningType.DOOR)
    unlisted_ft2 = zone.unlisted_windows.share_of_walls * zone.gross_wall_area_ft2
    spread_ft2 = unlisted_ft2 + sum(item.area_ft2 for item, _ in windows if item.side is None)
    by_side = dict.fromkeys(Side, spread_ft2 / len(Side))
    for item, _ in windows:
        if item.side is not None:
            by_side[item.side] += item.area_ft2
    by_glazing = [(glazing, item.area_ft2) for item, glazing in windows]
    if unlisted_ft2:
        by_glazing.append((zone.glazing, unlisted_ft2))

    walls_ft2 = zone.gross_wall_area_ft2 - doors_ft2 - sum(by_side.values())
    if walls_ft2 <= 0:
        raise ValueError(f"The windows and doors of the {zone.name} are larger than its walls.")
    shared_wall_ft2 = zone.shared_wall_ft * zone.height_ft - zone.wall_above_neighbor_ft2
    if shared_wall_ft2 < 0:
        raise ValueError(
            f"wall_above_neighbor_ft2 of the {zone.name} is {zone.wall_above_neighbor_ft2:g}, more than all of the "
            f"wall that it shares, which is {zone.shared_wall_ft * zone.height_ft:g} ft2."
        )
    foundation_wall_ft2 = rim_ft2 = 0.0
    if get_known(zone.foundation.kind, f"foundation.kind of the {zone.name}") is not FoundationType.SLAB:
        depth_ft = get_known(zone.foundation.depth_ft, f"foundation.depth_ft of the {zone.name}")
        height_ft = get_known(zone.foundation.floor_height_ft, f"foundation.floor_height_ft of the {zone.name}")
        foundation_wall_ft2 = zone.exposed_perimeter_ft * depth_ft
        rim_ft2 = zone.exposed_perimeter_ft * height_ft
    return SurfaceAreas(
        walls_ft2=walls_ft2,
        windows_by_side_ft2=by_side,
        windows_by_glazing_ft2=tuple(by_glazing),
        doors_ft2=doors_ft2,
        shared_wall_ft2=shared_wall_ft2,
        ceiling_ft2=zone.footprint_ft2,
        roof_ft2=zone.footprint_ft2 / math.cos(math.radians(ROOF_PITCH_DEG)),
        gables_ft2=_get_width(zone) * compute_attic_height(zone),
        foundation_wall_ft2=foundation_wall_ft2,
        rim_ft2=rim_ft2,
    )


def _get_width(zone: Zone) -> float:
    return min(
        get_known(zone.width_ft, f"width_ft of the {zone.name}"),
        get_known(zone.length_ft, f"length_ft of the {zone.name}"),
    )
