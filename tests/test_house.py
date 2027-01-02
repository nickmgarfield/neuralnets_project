"""Tests of the simulated house: its engine and the equipment that heats it."""

import dataclasses
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from birches.boiler import CondensingBoiler, OilBoiler
from birches.electric_heater import ElectricHeater
from birches.furnace import DuctSystem, Furnace
from birches.heat_pump import HeatPump
from birches.heater import ZoneHeater
from birches.house import (
    AtticConstruction,
    Building,
    FoundationConstruction,
    FoundationType,
    HouseSimulation,
    Opening,
    OpeningType,
    RatedWindow,
    Site,
    UnlistedWindows,
    Wall,
    WallSection,
    ZoneSimulation,
    compute_buildings_ua,
    compute_zone_loss,
)
from birches.house.building import TYPICAL_ZONE
from birches.house.heat_loss import PARTS
from studies import validate_house

ZONE = dataclasses.replace(TYPICAL_ZONE, name="house", unlisted_windows=UnlistedWindows(1.0, 0.12))
LEAKAGE = 9.0


def _create_foundation(kind):
    depth_ft = {FoundationType.SLAB: 0.0}.get(kind, 5.5 if "basement" in kind.value else 2.0)
    return FoundationConstruction(kind, 1.5, depth_ft, 0.0, 0.0)


@pytest.mark.parametrize("kind", FoundationType)
def test_every_foundation_can_be_simulated(kind):
    zone = dataclasses.replace(ZONE, foundation=_create_foundation(kind))
    losses = compute_zone_loss(zone, LEAKAGE)
    assert all(loss > 0 for loss in losses)
    assert 350 < losses.total_btu_per_h / 43 < 650


def test_better_construction_lowers_its_own_part_of_the_loss():
    def compute(zone, leakage=LEAKAGE):
        return compute_zone_loss(zone, leakage)

    before = compute(ZONE)
    for part, after in (
        ("walls", compute(dataclasses.replace(ZONE, walls=(Wall(WallSection(19, 3.5)),)))),
        ("ceilings", compute(dataclasses.replace(ZONE, attic=dataclasses.replace(ZONE.attic, insulation_r=60)))),
        ("openings", compute(dataclasses.replace(ZONE, glazing=RatedWindow(0.25)))),
        ("foundation", compute(dataclasses.replace(ZONE, foundation=dataclasses.replace(ZONE.foundation, wall_r=15)))),
        ("air_leakage", compute(ZONE, LEAKAGE / 2)),
    ):
        index = PARTS.index(part)
        assert after[index] < 0.9 * before[index], part


def test_windows_larger_than_the_walls_are_rejected():
    zone = dataclasses.replace(ZONE, openings=(Opening(OpeningType.WINDOW, 100, 100),))
    with pytest.raises(ValueError, match="larger than its walls"):
        compute_zone_loss(zone, LEAKAGE)


def test_wall_that_is_all_above_the_neighbor_can_be_simulated():
    zone = dataclasses.replace(ZONE, shared_wall_ft=10.0)
    zone = dataclasses.replace(zone, wall_above_neighbor_ft2=10.0 * zone.height_ft)
    detached = dataclasses.replace(ZONE, shared_wall_ft=0.0)
    assert compute_zone_loss(zone, LEAKAGE).walls_btu_per_h == pytest.approx(
        compute_zone_loss(detached, LEAKAGE).walls_btu_per_h, rel=0.01
    )


def test_unknown_attributes_are_named():
    building = Building((dataclasses.replace(ZONE, glazing=None),), air_changes_at_50_pa=LEAKAGE)
    with pytest.raises(ValueError, match="house: glazing"):
        HouseSimulation(building, Site.from_constant_weather(20))


def test_slab_house_needs_no_invented_values():
    known = FoundationConstruction(FoundationType.SLAB, wall_r=5)
    invented = FoundationConstruction(FoundationType.SLAB, 1.5, 0.0, wall_r=5, floor_insulation_r=0)
    losses = [compute_zone_loss(dataclasses.replace(ZONE, foundation=item), LEAKAGE) for item in (known, invented)]
    assert losses[0] == losses[1]


def test_zone_names_what_is_unknown():
    zone = dataclasses.replace(ZONE, foundation=FoundationConstruction(FoundationType.UNHEATED_BASEMENT, 1.5))
    with pytest.raises(ValueError, match="of the house are unknown: foundation.depth_ft"):
        compute_zone_loss(zone, LEAKAGE)


def test_windows_with_their_own_glazing_need_none_from_the_zone():
    windows = (Opening(OpeningType.WINDOW, 3, 5, count=12, glazing=RatedWindow(0.3)),)
    zone = dataclasses.replace(ZONE, openings=windows, unlisted_windows=UnlistedWindows(), glazing=None)
    assert compute_zone_loss(zone, LEAKAGE) == compute_zone_loss(
        dataclasses.replace(zone, glazing=RatedWindow(0.3)), LEAKAGE
    )


def test_results_that_others_share_cannot_be_changed():
    with pytest.raises(AttributeError):
        compute_zone_loss(ZONE, LEAKAGE).walls_btu_per_h = 0


def test_losses_from_other_processes_are_remembered(monkeypatch):
    houses = [Building((dataclasses.replace(ZONE, width_ft=20 + i / 8),), air_changes_at_50_pa=9.0) for i in range(24)]
    first = compute_buildings_ua(houses)
    monkeypatch.setattr("birches.house.heat_loss._simulate_loss", None)  # Another simulation would fail now.
    np.testing.assert_array_equal(compute_buildings_ua(houses), first)


def test_steady_loss_has_settled_and_does_not_depend_on_the_order():
    longer = ZoneSimulation(ZONE, LEAKAGE, Site.from_constant_weather(25, hour_count=900))
    for _ in range(850):
        heat = longer.run_hour()
    assert compute_zone_loss(ZONE, LEAKAGE).total_btu_per_h == pytest.approx(heat, rel=0.01)
    leaky, tight = (Building((ZONE,), air_changes_at_50_pa=value) for value in (12.0, 4.0))
    losses = compute_buildings_ua([leaky, tight, leaky])
    assert losses.shape == (3, 1, len(PARTS))
    assert np.array_equal(losses[0], losses[2]) and losses[1].sum() < losses[0].sum()


def test_radiated_heat_first_warms_the_surfaces():
    temps_f = {}
    for radiant_share in (0.0, 1.0):
        simulation = ZoneSimulation(ZONE, LEAKAGE, Site.from_constant_weather(25, hour_count=30))
        heat = simulation.run_until_steady()
        temps_f[radiant_share] = []
        for hour in range(11):
            simulation.run_hour(heat, stove_btu_per_h=10_000.0 if hour == 0 else 0.0, radiant_share=radiant_share)
            temps_f[radiant_share].append(simulation.room_temp_f)
    in_air, radiated = temps_f[0.0], temps_f[1.0]
    # Radiated heat warms the room less while the fire burns, and more hours later, when the surfaces give it back.
    assert 69 < radiated[0] < in_air[0] - 1
    assert radiated[10] > in_air[10] + 0.01


def _create_winter_weather(day_count: int, cloud: float) -> pd.DataFrame:
    index = pd.date_range("2025-12-20", periods=24 * day_count, freq="h", tz="UTC")
    columns = {"outdoor_temp_f": 20.0, "wind_mph": 5.0, "relative_humidity_percent": 60.0, "cloud_share": cloud}
    return pd.DataFrame(columns, index=index)


def test_sun_replaces_heat_and_new_year_is_no_obstacle():
    heat = {}
    for cloud in (0.0, 1.0):
        site = Site.from_weather(_create_winter_weather(16, cloud), 44.32, -69.8)
        simulation = ZoneSimulation(ZONE, LEAKAGE, site)
        heat[cloud] = sum(simulation.run_hour() for _ in simulation.index)
        assert len(simulation.index) == 16 * 24
    assert 0.6 < heat[0.0] / heat[1.0] < 0.97


def test_weather_in_local_time_gives_the_same_heat():
    hours = _create_winter_weather(4, 0.0)
    local, unnamed = hours.tz_convert("America/New_York"), hours.tz_localize(None)
    heat = []
    for case in (hours, local, unnamed):
        simulation = ZoneSimulation(ZONE, LEAKAGE, Site.from_weather(case, 44.32, -69.8))
        heat.append([simulation.run_hour() for _ in simulation.index])
    assert heat[1] == pytest.approx(heat[0]) and heat[2] == pytest.approx(heat[0])


def test_clock_changes_are_no_gap_in_local_time():
    index = pd.date_range("2025-03-08", periods=72, freq="h", tz="UTC").tz_convert("America/New_York")
    site = Site.from_weather(_create_winter_weather(3, 0.0).set_index(index), 44.32, -69.8)
    assert len(site.weather) == 72 and str(site.weather.index.tz) == "UTC"


@pytest.mark.parametrize(
    "spoil",
    [
        lambda hours: hours.resample("30min").ffill(),
        lambda hours: hours.drop(hours.index[5:9]),
        lambda hours: hours.iloc[[0, 1, 1, 2]],
        lambda hours: hours.iloc[::-1],
    ],
    ids=["half hours", "gap", "repeat", "backwards"],
)
def test_weather_that_is_not_hourly_is_rejected(spoil):
    with pytest.raises(ValueError, match="one hour apart"):
        Site.from_weather(spoil(_create_winter_weather(2, 0.0)), 44.32, -69.8)


def test_weather_without_times_is_rejected():
    with pytest.raises(ValueError, match="DatetimeIndex"):
        Site.from_weather(_create_winter_weather(2, 0.0).reset_index(drop=True), 44.32, -69.8)


def test_small_heat_pump_lets_the_house_cool():
    building = Building((ZONE,), air_changes_at_50_pa=LEAKAGE)
    results = []
    for size in (12_000, 60_000):
        heaters = [ZoneHeater(HeatPump(size, system_type=None), [0])]
        house = HouseSimulation(building, Site.from_constant_weather(0, hour_count=100), heaters=heaters)
        house.warm_up(48)
        results.append(house.run_hours(np.full((1, 24), 68.0)))
    small, large = results
    assert large.room_temp_f == pytest.approx(np.full((1, 24), 68.0), abs=0.01) and large.unmet_load_btu_per_h.max() < 1
    assert small.room_temp_f[0, -1] < 60 and small.unmet_load_btu_per_h.min() > 0
    assert 1.2 < large.heat_btu_per_h.sum() / (large.equipment.power_kw.sum() * 3412) < 4


OTHER_ZONE = dataclasses.replace(ZONE, name="other")


def _compute_part(part, **changes):
    return compute_zone_loss(dataclasses.replace(ZONE, **changes), LEAKAGE)[PARTS.index(part)]


@pytest.mark.parametrize("cavity_r, stud_depth_in, foam_board_r", [(11, 3.5, 0), (13, 3.5, 5), (21, 5.5, 10)])
def test_every_improvement_of_a_wall_lowers_its_loss(cavity_r, stud_depth_in, foam_board_r):
    def compute(*construction):
        return _compute_part("walls", walls=(Wall(WallSection(*construction)),))

    loss = compute(cavity_r, stud_depth_in, foam_board_r)
    assert compute(cavity_r + 1, stud_depth_in, foam_board_r) < loss
    assert compute(cavity_r, stud_depth_in + 1, foam_board_r) < loss
    assert compute(cavity_r, stud_depth_in, foam_board_r + 1) < loss


def test_wall_loss_matches_its_layers():
    # Siding, sheathing, gypsum and the films of air come to about R-3.4. The rest is the studs beside R-20, plus foam.
    studs = 1 / (0.22 / (5.5 * 1.25) + 0.78 / 20)
    expected = ZONE.gross_wall_area_ft2 * 0.85 * (68 - 25) / (3.4 + studs + 20)
    loss = _compute_part(
        "walls", walls=(Wall(WallSection(20, 5.5, 20)),), openings=(), unlisted_windows=UnlistedWindows(1.0, 0.15)
    )
    assert loss == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("kind", FoundationType)
def test_every_step_of_insulation_lowers_the_loss(kind):
    steps = (0, 3, 6, 9, 12, 13, 15, 19, 25, 40, 60)
    foundation = FoundationConstruction(kind, floor_height_ft=1.0, depth_ft=6.0, wall_r=0.0, floor_insulation_r=0.0)
    by_wall = [
        _compute_part("foundation", foundation=dataclasses.replace(foundation, wall_r=float(r))) for r in steps[:-2]
    ]
    by_attic = [_compute_part("ceilings", attic=AtticConstruction(float(r))) for r in steps]
    assert np.all(np.diff(by_wall) < 0) and np.all(np.diff(by_attic) < 0)
    if kind is not FoundationType.SLAB:
        by_floor = [
            _compute_part("foundation", foundation=dataclasses.replace(foundation, floor_insulation_r=float(r)))
            for r in steps
        ]
        assert np.all(np.diff(by_floor) < 0)


def _run_house(zones, heaters, setting_f=68.0, outdoor_temp_f=0.0, warmup_h=48, hour_count=24):
    building = Building(zones, air_changes_at_50_pa=LEAKAGE)
    site = Site.from_constant_weather(outdoor_temp_f, hour_count=warmup_h + hour_count + 4)
    house = HouseSimulation(building, site, heaters=heaters)
    house.warm_up(warmup_h, setting_f)
    return house.run_hours(np.full((len(zones), hour_count), setting_f))


def test_backup_supplies_what_the_first_heater_cannot():
    primary, backup = ElectricHeater(12_000), ElectricHeater(100_000)
    together = _run_house((ZONE,), [ZoneHeater(primary, [0]), ZoneHeater(backup, [0])])
    alone = _run_house((ZONE,), [ZoneHeater(backup, [0])])
    assert together.heat_btu_per_h == pytest.approx(alone.heat_btu_per_h)
    assert together.equipment.heat_btu_per_h.sum(axis=0) == pytest.approx(together.heat_btu_per_h[0])
    assert together.equipment.heat_btu_per_h[0] == pytest.approx(12_000)
    assert together.unmet_load_btu_per_h.max() < 1


def test_heater_shares_its_heat_between_zones():
    result = _run_house(
        (ZONE, OTHER_ZONE), [ZoneHeater(ElectricHeater(10_000), [0, 1]), ZoneHeater(ElectricHeater(4_000), [1])]
    )
    assert result.equipment.heat_btu_per_h.sum() == pytest.approx(result.heat_btu_per_h.sum())
    assert np.all(result.heat_btu_per_h[1] > result.heat_btu_per_h[0]) and result.unmet_load_btu_per_h.min() > 0


def test_zone_without_a_heater_gets_no_heat():
    result = _run_house((ZONE, OTHER_ZONE), [ZoneHeater(ElectricHeater(100_000), [0])])
    assert result.unmet_load_btu_per_h[0].max() < 1 and result.heat_btu_per_h[1].max() == 0
    assert result.unmet_load_btu_per_h[1].min() > 0 and result.room_temp_f[1, -1] < result.room_temp_f[0, -1] - 10


def test_unlimited_heat_is_only_for_houses_without_equipment():
    assert _run_house((ZONE,), None).unmet_load_btu_per_h.max() == 0
    assert _run_house((ZONE,), []).heat_btu_per_h.max() == 0


def test_heater_for_a_missing_zone_is_rejected():
    with pytest.raises(ValueError, match="zones from 0 to 0"):
        _run_house((ZONE,), [ZoneHeater(ElectricHeater(1_000), [1])])


@pytest.mark.parametrize(
    "arguments",
    [{"gains_btu_per_h": [500.0]}, {"gains_btu_per_h": [500.0, -1.0]}, {"sizes": [1.0, 0.0]}, {"sizes": np.ones(3)}],
    ids=["few gains", "negative gain", "no size", "many sizes"],
)
def test_gains_and_sizes_must_match_the_zones(arguments):
    building = Building((ZONE, OTHER_ZONE), air_changes_at_50_pa=LEAKAGE)
    with pytest.raises(ValueError, match="|".join(arguments)):
        HouseSimulation(building, Site.from_constant_weather(20.0, hour_count=4), **arguments)


def test_gains_and_sizes_may_be_arrays():
    building = Building((ZONE, OTHER_ZONE), air_changes_at_50_pa=LEAKAGE)
    site = Site.from_constant_weather(20.0, hour_count=4)
    results = [
        HouseSimulation(building, site, gains_btu_per_h=kind([500.0, 300.0]), sizes=kind([1.0, 2.0])).run_hours(
            np.full((2, 3), 68.0)
        )
        for kind in (list, np.array)
    ]
    np.testing.assert_array_equal(results[0].heat_btu_per_h, results[1].heat_btu_per_h)


@pytest.mark.parametrize(
    ("setting_f", "stove_btu_per_h", "message"),
    [
        (np.full((1, 3), 68.0), None, "2 rows"),
        (np.full((3, 3), 68.0), None, "2 rows"),
        (np.full(3, 68.0), None, "2 rows"),
        (np.full((2, 3), np.nan), None, "setting_f"),
        (np.full((2, 5), 68.0), None, "4 hours left, but 5"),
        (np.full((2, 3), 68.0), np.zeros((1, 3)), "shape of setting_f"),
        (np.full((2, 3), 68.0), np.full((2, 3), -1.0), "stove_btu_per_h"),
    ],
)
def test_settings_must_match_the_house_and_the_weather(setting_f, stove_btu_per_h, message):
    building = Building((ZONE, OTHER_ZONE), air_changes_at_50_pa=LEAKAGE)
    house = HouseSimulation(building, Site.from_constant_weather(20.0, hour_count=4))
    with pytest.raises(ValueError, match=message):
        house.run_hours(setting_f, stove_btu_per_h)


def test_running_past_the_end_of_the_weather_is_explained():
    site = Site.from_constant_weather(20.0, hour_count=4)
    house = HouseSimulation(Building((ZONE,), air_changes_at_50_pa=LEAKAGE), site)
    with pytest.raises(ValueError, match="4 hours left"):
        house.warm_up(5, 68.0)
    house.warm_up(2, 68.0)
    with pytest.raises(ValueError, match="2 hours left"):
        house.run_hours(np.full((1, 3), 68.0))


def test_heat_pump_is_more_efficient_in_a_cool_house():
    cool, warm = (
        _run_house((ZONE,), [ZoneHeater(HeatPump(60_000, system_type=None), [0])], setting_f=value, outdoor_temp_f=30.0)
        for value in (58.0, 72.0)
    )
    expected = HeatPump(60_000, system_type=None).run_at_load(
        cool.heat_btu_per_h[0], outdoor_temp_f=30.0, room_temp_f=58.0
    )
    assert cool.equipment.power_kw[0] == pytest.approx(expected.power_kw, rel=0.01)
    assert cool.equipment.cop.mean() > 1.05 * warm.equipment.cop.mean()


@pytest.mark.parametrize(
    "heater",
    [
        HeatPump(60_000, system_type=None),
        OilBoiler(100_000),
        CondensingBoiler(85_000),
        Furnace(60_000, rated_efficiency=0.95, ducts=DuctSystem.from_house(1500)),
    ],
    ids=lambda heater: type(heater).__name__,
)
def test_setback_and_fire_save_energy_with_every_heater(heater):
    building = Building((ZONE, OTHER_ZONE), air_changes_at_50_pa=LEAKAGE)
    site = Site.from_constant_weather(30.0, hour_count=80)
    usual, no_fire = np.full((2, 24), 68.0), np.zeros((2, 24))
    setback, fire = usual.copy(), no_fire.copy()
    setback[:, :8] = 60.0
    fire[0, 10:14] = 15_000.0
    results = []
    for setting_f, stove_btu_per_h in ((usual, no_fire), (setback, no_fire), (usual, fire)):
        house = HouseSimulation(building, site, heaters=[ZoneHeater(heater, [0, 1])])
        house.warm_up(48)
        results.append(house.run_hours(setting_f, stove_btu_per_h))
    held, cooler, by_fire = results
    for result in results:
        # The heater alone, asked for the same heat in the same rooms, uses the same energy.
        alone = heater.run_at_load(
            result.heat_btu_per_h.sum(axis=0), outdoor_temp_f=30.0, room_temp_f=result.room_temp_f.mean(axis=0)
        )
        assert result.equipment.energy_btu_per_h.sum() == pytest.approx(alone.energy_btu_per_h.sum(), rel=0.02)
        assert result.room_temp_f[:, -1] == pytest.approx([68.0, 68.0], abs=0.1)
    assert np.all(cooler.room_temp_f[:, :8] < 67) and np.all(cooler.room_temp_f > 59.9)
    for saving in (cooler, by_fire):
        assert saving.equipment.energy_btu_per_h.sum() < 0.98 * held.equipment.energy_btu_per_h.sum()
    # The fire heats its own zone only.
    assert by_fire.heat_btu_per_h[1] == pytest.approx(held.heat_btu_per_h[1])


def test_size_scales_the_heat_but_not_the_temperature():
    building = Building((ZONE,), air_changes_at_50_pa=LEAKAGE)
    site = Site.from_constant_weather(20.0, hour_count=40)
    setting_f = np.array([[68.0] * 4 + [60.0] * 4 + [68.0] * 4])
    results = []
    for size in (1.0, 2.0):
        house = HouseSimulation(building, site, sizes=[size])
        house.warm_up(24)
        results.append(house.run_hours(setting_f))
    once, twice = results
    assert twice.heat_btu_per_h == pytest.approx(2 * once.heat_btu_per_h)
    assert twice.room_temp_f == pytest.approx(once.room_temp_f)


def test_measured_houses_are_predicted_within_a_fifth():
    results = validate_house.compare_houses()
    assert len(results) == 6
    assert results["error_pct"].abs().max() < 20
    assert results["error_pct"].abs().mean() < 14


def test_measured_air_leakage():
    errors = validate_house.compare_air_leakage()["error_pct"]
    assert errors.abs().mean() < 26 and abs(errors.mean()) < 10


def test_wide_leaky_house_without_insulation_settles():
    zone = dataclasses.replace(
        ZONE, width_ft=41, length_ft=99, stories=2, foundation=_create_foundation(FoundationType.HEATED_BASEMENT),
        walls=(Wall(WallSection(cavity_r=0, stud_depth_in=3.5)),), attic=AtticConstruction(insulation_r=0),
    )  # fmt: skip
    assert 1_500 < compute_zone_loss(zone, 15.0).total_btu_per_h / 68 < 2_600


def test_tkinter_is_left_alone():
    # A process of its own, because this one has imported the simulator already.
    program = """
import importlib.util, sys
real_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *rest: None if name == "tkinter" else real_find_spec(name, *rest)
import birches.house
assert "tkinter" not in sys.modules
from matplotlib import pyplot
pyplot.figure()
"""
    subprocess.run([sys.executable, "-c", program], check=True, cwd=pathlib.Path(__file__).parents[1])


def test_walls_lose_heat_side_by_side():
    def compute_walls(*walls):
        return compute_zone_loss(dataclasses.replace(ZONE, walls=walls), LEAKAGE).walls_btu_per_h

    empty, filled = WallSection(0, 3.5), WallSection(13, 3.5)
    all_empty, all_filled = compute_walls(Wall(empty)), compute_walls(Wall(filled))
    half = compute_walls(Wall(empty, 0.5), Wall(filled, 0.5))
    assert half == pytest.approx((all_empty + all_filled) / 2, rel=0.005)
    # The order does not matter, and neither does splitting a wall in two.
    assert compute_walls(Wall(filled, 0.5), Wall(empty, 0.5)) == pytest.approx(half, rel=0.005)
    assert compute_walls(Wall(empty, 0.5), Wall(filled, 0.25), Wall(filled, 0.25)) == pytest.approx(half, rel=0.005)
    assert compute_walls(Wall(filled, 0.3), Wall(filled, 0.7)) == pytest.approx(all_filled, rel=0.005)


def test_rooms_together_lose_what_the_house_loses():
    house = dataclasses.replace(ZONE, width_ft=28, length_ft=32)
    room = dataclasses.replace(house, width_ft=14, length_ft=16, shared_wall_ft=30)
    whole = compute_zone_loss(house, LEAKAGE).total_btu_per_h
    assert 4 * compute_zone_loss(room, LEAKAGE).total_btu_per_h == pytest.approx(whole, rel=0.03)


def test_foam_above_the_ground_saves_less_than_foam_on_the_whole_foundation_wall():
    def compute_loss(**changes):
        foundation = dataclasses.replace(ZONE.foundation, **({"wall_r": 0} | changes))
        return compute_zone_loss(dataclasses.replace(ZONE, foundation=foundation), LEAKAGE).total_btu_per_h

    bare, above, whole = compute_loss(), compute_loss(above_ground_wall_r=10), compute_loss(wall_r=10)
    assert whole < above < bare
    assert compute_loss(above_ground_wall_r=0) == bare
    assert compute_loss(wall_r=10, above_ground_wall_r=10) == whole
