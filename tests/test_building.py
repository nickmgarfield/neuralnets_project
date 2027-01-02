"""Tests of the description of a house by its attributes."""

import dataclasses
import tomllib

import pytest

from birches.house import (
    AtticConstruction,
    Building,
    DoublePane,
    FoundationConstruction,
    FoundationType,
    Opening,
    OpeningType,
    RatedWindow,
    Side,
    UnlistedWindows,
    Wall,
    WallSection,
    Zone,
    compute_buildings_ua,
)
from birches.house.building import TYPICAL_YEAR_BUILT, TYPICAL_ZONE, estimate_air_changes
from birches.house.heat_loss import PARTS

KNOWN = Building(
    zones=(
        Zone(
            name="house",
            foundation=FoundationConstruction(kind=FoundationType.SEALED_CRAWLSPACE, wall_r=13),
            openings=(
                Opening(OpeningType.WINDOW, 2, 2, count=2, glazing=DoublePane()),
                Opening(OpeningType.WINDOW, 3, 5, side=Side.NORTH, along_ft=-4.5, bottom_ft=5),
                Opening(OpeningType.WINDOW, 3, 5, side=Side.NORTH, along_ft=0, bottom_ft=25),
                Opening(OpeningType.DOOR, 3, 7),
            ),
            glazing=RatedWindow(0.3),
            seen_sides=(Side.NORTH,),
        ),
    ),
    air_changes_at_50_pa=8.0,
)


def test_building_survives_being_written_and_read():
    assert Building.from_dict(KNOWN.to_dict()) == KNOWN
    assert Building.from_dict(tomllib.loads(KNOWN.to_toml())["building"]) == KNOWN


def test_awkward_names_and_exact_numbers_survive_a_file(tmp_path):
    zones = (
        Zone('ell 🏠 "old" \\ part\tone\x7f', glazing=RatedWindow(0.285), width_ft=20 / 3, length_ft=1e-5),
        Zone("Küche", unlisted_windows=UnlistedWindows(0.125, 1 / 3)),
    )
    building = Building(zones, air_changes_at_50_pa=7.123456789)
    path = tmp_path / "building.toml"
    path.write_text(building.to_toml(), encoding="utf-8")
    assert Building.from_toml(path) == building


def test_meter_covers_the_house_only_if_every_zone_has_a_value():
    main, ell = Zone("main", metered_ua_btu_per_h_per_f=420), Zone("ell", metered_ua_btu_per_h_per_f=180)
    assert Building((main, ell)).metered_ua_btu_per_h_per_f == 600
    assert Building((main, Zone("ell"))).metered_ua_btu_per_h_per_f is None
    assert Building(()).metered_ua_btu_per_h_per_f is None


def test_only_places_may_be_negative():
    with pytest.raises(ValueError, match="cannot be -2"):
        Building.from_dict({"zones": [{"name": "house", "shared_wall_ft": -2}]})
    assert KNOWN.zones[0].openings[1].along_ft == -4.5


def test_filling_keeps_what_is_known():
    assert "house: attic.insulation_r" in KNOWN.list_unknowns()
    with pytest.raises(ValueError, match=r"attic\.insulation_r"):
        compute_buildings_ua([KNOWN])
    full = KNOWN.fill_with_typical()
    assert full.list_unknowns() == []
    zone = full.zones[0]
    assert zone.foundation.kind is FoundationType.SEALED_CRAWLSPACE and zone.foundation.wall_r == 13
    assert (zone.glazing, zone.openings) == (RatedWindow(0.3), KNOWN.zones[0].openings)
    assert zone.foundation.floor_height_ft == TYPICAL_ZONE.foundation.floor_height_ft


def test_each_wall_is_filled_on_its_own():
    walls = (Wall(WallSection(cavity_r=0), 0.25), Wall(area_share=0.75))
    building = Building((Zone("house", walls=walls),))
    assert "house: walls[1].section.cavity_r" in building.list_unknowns()
    (typical,) = TYPICAL_ZONE.walls
    filled = building.fill_with_typical().zones[0].walls
    assert filled == (Wall(WallSection(0, typical.section.stud_depth_in), 0.25), Wall(typical.section, 0.75))
    assert Building.from_dict(building.to_dict()) == building
    with pytest.raises(ValueError, match="house has 2 walls, but the guess has 1"):
        building.fill_unknowns(Building((TYPICAL_ZONE,)))


def test_house_without_a_test_or_an_age_gets_a_typical_age():
    ell = Zone("ell", stories=1)
    full = Building((ell, Zone("main"))).fill_with_typical()
    assert full.list_unknowns() == [] and full.year_built == TYPICAL_YEAR_BUILT
    assert [zone.stories for zone in full.zones] == [1, TYPICAL_ZONE.stories]
    assert Building((ell,), year_built=1990).fill_with_typical().year_built == 1990
    # A blower door test makes the age irrelevant, so none is invented.
    assert KNOWN.fill_with_typical().year_built is None


def test_only_what_the_house_needs_must_be_known():
    slab = Zone("a", foundation=FoundationConstruction(FoundationType.SLAB))
    window = Opening(OpeningType.WINDOW, 3, 5)
    unknowns = slab.list_unknowns()
    assert "foundation.wall_r" in unknowns and "walls[0].section.stud_depth_in" in unknowns
    assert not {"foundation.depth_ft", "foundation.floor_height_ft", "glazing"} & set(unknowns)
    # Without its own glazing, a window needs that of the zone. With a place, it might be in the attic.
    assert "glazing" in dataclasses.replace(slab, openings=(window,)).list_unknowns()
    placed = dataclasses.replace(window, glazing=RatedWindow(0.3), side=Side.WEST, along_ft=0, bottom_ft=3)
    placed_unknowns = dataclasses.replace(slab, openings=(placed,)).list_unknowns()
    assert "foundation.floor_height_ft" in placed_unknowns and "glazing" not in placed_unknowns
    basement = Zone("a", foundation=FoundationConstruction(FoundationType.HEATED_BASEMENT))
    assert {"foundation.depth_ft", "foundation.floor_insulation_r"} <= set(basement.list_unknowns())
    unlisted = dataclasses.replace(slab, unlisted_windows=UnlistedWindows(0.5))
    assert {"glazing", "unlisted_windows.window_share"} <= set(unlisted.list_unknowns())


@pytest.mark.parametrize(
    ("quantity", "missing"),
    [
        ("footprint_ft2", "length_ft"),
        ("floor_area_ft2", "stories and length_ft"),
        ("volume_ft3", "stories and length_ft"),
        ("height_ft", "stories"),
        ("exposed_perimeter_ft", "length_ft"),
        ("gross_wall_area_ft2", "stories and length_ft"),
    ],
)
def test_missing_sizes_are_named(quantity, missing):
    zone = Zone("ell", width_ft=20, ceiling_height_ft=8)
    with pytest.raises(ValueError, match=f"{quantity} of the ell needs {missing}"):
        getattr(zone, quantity)


def test_missing_age_is_named():
    zone = KNOWN.fill_with_typical().zones[0]
    with pytest.raises(ValueError, match="year_built"):
        Building((zone,)).compute_air_changes(zone)


def test_better_attic_lowers_the_loss():
    full = KNOWN.fill_with_typical()
    better = full.replace_zones(lambda zone: dataclasses.replace(zone, attic=AtticConstruction(insulation_r=60)))
    losses = compute_buildings_ua([full, better])[:, 0, PARTS.index("ceilings")]
    assert losses[1] < 0.7 * losses[0]


def test_newer_and_blower_door_tested_houses_leak_less():
    old, new = (estimate_air_changes(year, 1600, 16, 12_800) for year in (1900, 2005))
    assert new < 0.6 * old
    zone = Zone("house")
    tested = Building((zone,), year_built=1900, air_changes_at_50_pa=8.0, sealed_leak_share=0.25)
    assert tested.compute_air_changes(zone) == 6.0


@pytest.mark.parametrize(
    ("zone", "message"),
    [
        ({"walls": [{"section": {"r": 11}}]}, "has no attribute r"),
        ({"stories": -1}, "stories cannot be -1"),
        ({"stories": float("nan")}, "stories cannot be nan"),
        ({"stories": True}, "stories cannot be True"),
        ({"glazing": "triple"}, "one of SinglePane, DoublePane"),
        ({"glazing": {"type": "QuadPane"}}, "one of SinglePane, DoublePane"),
        ({"glazing": {"type": "RatedWindow"}}, "lacks an attribute"),
        ({"walls": [{"area_share": 0.5}]}, "must add up to 1"),
        ({"openings": [{"kind": "window"}]}, "lacks an attribute"),
        ({"openings": [{"kind": "hatch", "width_ft": 2, "height_ft": 2}]}, "must be one of window, door"),
        ({"seen_sides": ["up"]}, "must be one of west, south, east, north"),
        ({"foundation": "slab"}, "must be a table"),
    ],
)
def test_mistakes_in_a_file_are_explained(zone, message):
    with pytest.raises(ValueError, match=message):
        Building.from_dict({"zones": [{"name": "house"} | zone]})
