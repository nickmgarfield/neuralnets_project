"""Tests of the areas of a house, which need no simulator."""

import dataclasses
import math

import pytest

from birches import (
    DoublePane,
    FoundationConstruction,
    FoundationType,
    Opening,
    OpeningType,
    RatedWindow,
    Side,
    UnlistedWindows,
    Zone,
)
from birches.house import compute_surface_areas

ZONE = Zone(
    "house",
    width_ft=30,
    length_ft=40,
    stories=2,
    ceiling_height_ft=8,
    shared_wall_ft=10,
    glazing=DoublePane(),
    foundation=FoundationConstruction(FoundationType.UNHEATED_BASEMENT, floor_height_ft=1, depth_ft=6),
)
HEIGHT_FT = 17  # two stories and the floor between them


def test_surfaces_add_up_to_the_box():
    areas = compute_surface_areas(ZONE)
    assert areas.walls_ft2 + areas.shared_wall_ft2 == pytest.approx(2 * (30 + 40) * HEIGHT_FT)
    assert areas.ceiling_ft2 == 30 * 40
    assert (areas.foundation_wall_ft2, areas.rim_ft2) == pytest.approx((130 * 6, 130 * 1))
    # The gables are triangles on the shorter side, and the slopes cover the ceiling.
    slope = math.radians(35)
    assert areas.gables_ft2 == pytest.approx(2 * 30 * 15 * math.tan(slope) / 2)
    assert areas.roof_ft2 == pytest.approx(1200 / math.cos(slope))


def test_windows_and_doors_come_out_of_the_walls():
    openings = (
        Opening(OpeningType.WINDOW, 3, 5, count=4, side=Side.SOUTH),
        Opening(OpeningType.WINDOW, 2, 4, glazing=RatedWindow(0.3)),
        Opening(OpeningType.DOOR, 3, 7),
    )
    bare = compute_surface_areas(ZONE)
    zone = dataclasses.replace(ZONE, openings=openings, unlisted_windows=UnlistedWindows(0.5, 0.1))
    areas = compute_surface_areas(zone)
    unlisted_ft2 = 0.05 * bare.walls_ft2
    assert areas.windows_by_side_ft2[Side.SOUTH] == pytest.approx(60 + (8 + unlisted_ft2) / 4)
    assert areas.windows_ft2 == pytest.approx(sum(area for _, area in areas.windows_by_glazing_ft2))
    assert areas.walls_ft2 == pytest.approx(bare.walls_ft2 - 60 - 8 - 21 - unlisted_ft2)


def test_wall_above_a_lower_neighbor_faces_the_outdoors():
    lower_neighbor = dataclasses.replace(ZONE, wall_above_neighbor_ft2=90)
    areas, same_height = compute_surface_areas(lower_neighbor), compute_surface_areas(ZONE)
    assert areas.walls_ft2 == same_height.walls_ft2 + 90
    assert areas.shared_wall_ft2 == same_height.shared_wall_ft2 - 90
    with pytest.raises(ValueError, match="more than all of the wall that it shares"):
        compute_surface_areas(dataclasses.replace(ZONE, wall_above_neighbor_ft2=10 * HEIGHT_FT + 1))


def test_slab_has_no_foundation_wall():
    areas = compute_surface_areas(dataclasses.replace(ZONE, foundation=FoundationConstruction(FoundationType.SLAB)))
    assert areas.foundation_wall_ft2 == areas.rim_ft2 == 0


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"length_ft": None}, "length_ft"),
        ({"ceiling_height_ft": None}, "ceiling_height_ft"),
        ({"foundation": FoundationConstruction(FoundationType.HEATED_BASEMENT, floor_height_ft=1)}, "depth_ft"),
    ],
)
def test_unknown_dimensions_are_named(changes, name):
    with pytest.raises(ValueError, match=name):
        compute_surface_areas(dataclasses.replace(ZONE, **changes))
