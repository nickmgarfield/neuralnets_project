"""Tests of the window types and of the air that leaks through them."""

import dataclasses

import pytest

from birches.house import (
    Building,
    DoublePane,
    ExteriorStorm,
    InteriorStorm,
    Opening,
    OpeningType,
    RatedWindow,
    Side,
    SinglePane,
    TriplePane,
    UnlistedWindows,
    Zone,
)

WINDOWS = Opening(OpeningType.WINDOW, width_ft=3, height_ft=5, count=14)
HOUSE = Building(
    (Zone("house", width_ft=28, length_ft=32, stories=2, ceiling_height_ft=8, openings=(WINDOWS,)),),
    air_changes_at_50_pa=12,
)


def _replace_glazing(glazing):
    return HOUSE.replace_zones(lambda zone: dataclasses.replace(zone, glazing=glazing))


def test_better_windows_lose_less_heat():
    windows = [
        SinglePane(),
        SinglePane(storm=ExteriorStorm()),
        SinglePane(storm=ExteriorStorm(low_e=True)),
        DoublePane(),
        DoublePane(low_e=True),
        TriplePane(),
    ]
    u_factors = [window.u_factor for window in windows]
    assert u_factors == sorted(u_factors, reverse=True) and len(set(u_factors)) == len(u_factors)
    assert all(0 < window.solar_heat_gain < 1 for window in windows)
    assert SinglePane(storm=InteriorStorm()).u_factor == SinglePane(storm=ExteriorStorm()).u_factor


def test_leakage_matches_the_field_study():
    # Table 4 of the Vermont study: 2.19 in2 of leakage area at 4 Pa, as an orifice whose flow grows with pressure^0.65.
    area_m2 = 2.19 * 0.0254**2
    flow_cfm = area_m2 * (2 * 4 / 1.2) ** 0.5 * (50 / 4) ** 0.65 * 2118.88
    bare = SinglePane().compute_air_leakage(3, 5)
    assert bare == pytest.approx(flow_cfm, rel=1e-3)
    assert SinglePane(storm=ExteriorStorm()).compute_air_leakage(3, 5) == pytest.approx(0.54 * bare)
    assert SinglePane(storm=ExteriorStorm(low_e=True)).compute_air_leakage(3, 5) == pytest.approx(0.54 * bare)
    assert SinglePane(storm=InteriorStorm()).compute_air_leakage(3, 5) == pytest.approx(0.03 * bare)
    assert DoublePane().compute_air_leakage(3, 5) == pytest.approx(0.13 / 2.19 * bare)


def test_leakage_grows_with_the_length_of_crack():
    assert SinglePane().compute_air_leakage(6, 5) == pytest.approx(SinglePane().compute_air_leakage(3, 5) * 28 / 19)
    with pytest.raises(ValueError, match="width_ft must be positive"):
        SinglePane().compute_air_leakage(0, 5)


def test_rated_window_uses_its_label():
    window = RatedWindow(0.28, rated_solar_heat_gain=0.3, rated_air_leakage_cfm_per_ft2=0.3)
    assert (window.u_factor, window.solar_heat_gain) == (0.28, 0.3)
    # The label is at 75 Pa.
    assert window.compute_air_leakage(3, 5) == pytest.approx(0.3 * 15 * (50 / 75) ** 0.65)
    assert RatedWindow(0.28).solar_heat_gain == DoublePane(low_e=True).solar_heat_gain
    assert RatedWindow(0.49).solar_heat_gain == DoublePane().solar_heat_gain
    with pytest.raises(ValueError, match="needs rated_air_leakage"):
        RatedWindow(0.28).compute_air_leakage(3, 5)


def test_window_share_of_the_air_leakage():
    house_cfm = 12 * HOUSE.zones[0].volume_ft3 / 60
    share = _replace_glazing(SinglePane()).compute_window_leakage_share()
    assert share == pytest.approx(14 * SinglePane().compute_air_leakage(3, 5) / house_cfm)
    with_storms = _replace_glazing(SinglePane(storm=ExteriorStorm()))
    assert with_storms.compute_window_leakage_share() == pytest.approx(0.54 * share)
    sealed = dataclasses.replace(_replace_glazing(SinglePane()), sealed_leak_share=0.5)
    assert sealed.compute_window_leakage_share() == pytest.approx(share)


def test_window_share_ignores_doors_and_prefers_the_glazing_of_the_opening():
    share = _replace_glazing(SinglePane()).compute_window_leakage_share()
    door = Opening(OpeningType.DOOR, 3, 6.7)
    with_door = HOUSE.replace_zones(
        lambda zone: dataclasses.replace(zone, glazing=SinglePane(), openings=(*zone.openings, door))
    )
    assert with_door.compute_window_leakage_share() == pytest.approx(share)
    own = dataclasses.replace(WINDOWS, glazing=SinglePane())
    mixed = HOUSE.replace_zones(lambda zone: dataclasses.replace(zone, glazing=DoublePane(), openings=(own,)))
    assert mixed.compute_window_leakage_share() == pytest.approx(share)


def test_window_share_needs_to_know_every_window():
    with pytest.raises(ValueError, match="glazing of a window of the house"):
        HOUSE.compute_window_leakage_share()
    unlisted = _replace_glazing(SinglePane()).replace_zones(
        lambda zone: dataclasses.replace(zone, unlisted_windows=UnlistedWindows(0.5, 0.15))
    )
    with pytest.raises(ValueError, match="all its windows listed"):
        unlisted.compute_window_leakage_share()
    tight = dataclasses.replace(_replace_glazing(SinglePane()), air_changes_at_50_pa=1)
    with pytest.raises(ValueError, match="more than the .* whole house"):
        tight.compute_window_leakage_share()


@pytest.mark.parametrize(
    "glazing", [SinglePane(storm=ExteriorStorm(low_e=True)), SinglePane(), DoublePane(), TriplePane(), RatedWindow(0.3)]
)
def test_windows_survive_a_file(glazing):
    own = dataclasses.replace(WINDOWS, glazing=glazing, side=Side.SOUTH)
    building = HOUSE.replace_zones(lambda zone: dataclasses.replace(zone, glazing=glazing, openings=(own,)))
    assert Building.from_dict(building.to_dict()) == building
