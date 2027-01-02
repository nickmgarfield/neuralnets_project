"""Tests of heating through a power outage."""

import dataclasses
import importlib.util

import numpy as np
import pytest

import birches
from birches import (
    CondensingBoiler,
    ElectricHeater,
    Furnace,
    HeaterGroup,
    HeaterOnBackup,
    HeatPump,
    HeatPumpSystemType,
    OilBoiler,
    ZoneHeater,
    compute_holding_temp,
    compute_hours_above,
    compute_supply_hours,
)
from birches.common.units import BTU_PER_KWH

HEATERS = {
    "heat pump": HeatPump(41_000, system_type=None),
    "installed heat pump": HeatPump(41_000, HeatPumpSystemType.DUCTED, field_factor=0.8),
    "two heat pumps": HeaterGroup(HeatPump(22_000, system_type=None), count=2),
    "oil boiler": OilBoiler(85_000),
    "propane boiler": CondensingBoiler(60_000),
    "furnace": Furnace(60_000, 0.95),
    "baseboards": ElectricHeater(60_000),
}
LOSS_BTU_PER_H_PER_F = 467.0
needs_simulator = pytest.mark.skipif(importlib.util.find_spec("ochre") is None, reason="needs OCHRE")


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_no_heater_runs_without_electricity(heater):
    off = HeaterOnBackup(heater, max_power_kw=0.0)
    result = off.run_at_load([0.0, 20_000.0], outdoor_temp_f=10.0)
    assert np.all(off.compute_max_heat([10.0, 40.0]) == 0)
    assert not np.any([result.heat_btu_per_h, result.power_kw, result.fuel_btu_per_h])
    np.testing.assert_array_equal(result.unmet_load_btu_per_h, [0.0, 20_000.0])
    assert compute_holding_temp(off, heat_loss_btu_per_h_per_f=LOSS_BTU_PER_H_PER_F, outdoor_temp_f=10.0) == 10


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_ample_supply_changes_nothing(heater):
    on_grid = heater.run_at_load([0.0, 9_000.0, 90_000.0], outdoor_temp_f=10.0, room_temp_f=65.0)
    backed_up = HeaterOnBackup(heater, max_power_kw=100.0)
    for values, expected in zip(
        backed_up.run_at_load([0.0, 9_000.0, 90_000.0], outdoor_temp_f=10.0, room_temp_f=65.0), on_grid, strict=True
    ):
        np.testing.assert_allclose(values, expected)
    np.testing.assert_array_equal(backed_up.compute_max_heat(10.0), heater.compute_max_heat(10.0))


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
@pytest.mark.parametrize("max_power_kw", [0.03, 0.25, 1.0, 3.0])
def test_supply_is_never_exceeded_and_never_wasted(heater, max_power_kw):
    backed_up = HeaterOnBackup(heater, max_power_kw=max_power_kw)
    temps_f = np.array([-5.0, 20.0, 45.0])
    most = backed_up.compute_max_heat(temps_f)
    running_kw = heater.compute_running_power(most, outdoor_temp_f=temps_f)
    is_on = most > 0
    assert np.all(running_kw[is_on] <= max_power_kw)
    assert np.all(most <= heater.compute_max_heat(temps_f))
    # A little more heat would take more than the supply gives, unless the heater itself is the limit.
    is_limited = most < heater.compute_max_heat(temps_f)
    more_kw = heater.compute_running_power(most + 50.0, outdoor_temp_f=temps_f)
    assert np.all(more_kw[is_limited] > max_power_kw)
    result = backed_up.run_at_load(200_000.0, outdoor_temp_f=temps_f)
    np.testing.assert_allclose(result.heat_btu_per_h, most)
    np.testing.assert_allclose(result.heat_btu_per_h + result.unmet_load_btu_per_h, 200_000.0)
    assert np.all(result.power_kw <= max_power_kw + 1e-9)
    assert np.all(backed_up.compute_running_power(200_000.0, outdoor_temp_f=temps_f) <= max_power_kw)


def test_burner_runs_fully_or_not_at_all():
    boiler = OilBoiler(85_000)
    running_kw = boiler.burner_power_kw + boiler.circulator_power_kw
    assert HeaterOnBackup(boiler, running_kw).compute_max_heat(10.0) == 85_000
    # Its average draw at this load is a third of that, which a smaller supply could give, but not all at once.
    too_small = HeaterOnBackup(boiler, 0.9 * running_kw)
    assert boiler.run_at_load(20_000.0, outdoor_temp_f=10.0).power_kw < 0.5 * running_kw
    assert too_small.compute_max_heat(10.0) == 0
    # That supply still fires the burner, so the boiler stays hot, but no water carries its heat to the rooms.
    stays_hot = too_small.run_at_load(20_000.0, outdoor_temp_f=10.0)
    assert stays_hot.heat_btu_per_h == 0 and stays_hot.unmet_load_btu_per_h == 20_000
    assert stays_hot.fuel_btu_per_h == boiler.run_at_load(0.0).fuel_btu_per_h > 0
    cold = HeaterOnBackup(boiler, 0.9 * boiler.burner_power_kw).run_at_load(20_000.0, outdoor_temp_f=10.0)
    assert cold.fuel_btu_per_h == 0 and cold.power_kw == 0


def test_heat_pump_slows_down_to_what_the_supply_gives():
    heat_pump = HeatPump(41_000, system_type=None)
    heats = [float(HeaterOnBackup(heat_pump, kw).compute_max_heat(5.0)) for kw in (0.5, 1.0, 2.0, 3.0, 10.0)]
    assert heats[0] == 0  # Less than its lowest speed takes.
    assert heats == sorted(heats) and len(set(heats)) == 5
    assert heats[-1] == heat_pump.compute_max_heat(5.0)
    assert HeaterOnBackup(heat_pump, 0.5).run_at_load(9_000.0, outdoor_temp_f=5.0).power_kw == heat_pump.idle_power_kw
    assert HeaterOnBackup(heat_pump, 0.01).run_at_load(9_000.0, outdoor_temp_f=5.0).power_kw == 0


def test_baseboards_turn_the_supply_into_heat():
    baseboards = HeaterOnBackup(ElectricHeater(60_000), max_power_kw=2.0)
    assert baseboards.compute_max_heat(5.0) == pytest.approx(2.0 * BTU_PER_KWH, rel=1e-4)
    room_temp_f = compute_holding_temp(baseboards, heat_loss_btu_per_h_per_f=LOSS_BTU_PER_H_PER_F, outdoor_temp_f=5.0)
    assert room_temp_f == pytest.approx(5.0 + 2.0 * BTU_PER_KWH / LOSS_BTU_PER_H_PER_F, abs=0.01)


def test_backup_goes_where_a_heater_goes():
    group = HeaterGroup(HeaterOnBackup(HeatPump(22_000, system_type=None), max_power_kw=1.0), count=2)
    both = HeaterOnBackup(HeaterGroup(HeatPump(22_000, system_type=None), count=2), max_power_kw=2.0)
    assert group.energy_source is both.energy_source is birches.EnergySource.ELECTRICITY
    assert group.compute_max_heat(5.0) == pytest.approx(float(both.compute_max_heat(5.0)), rel=1e-3)
    assert both.compute_max_heat([[5.0], [30.0]], room_temp_f=[50.0, 60.0, 70.0]).shape == (2, 3)


def test_missing_weather_gives_missing_results():
    backed_up = HeaterOnBackup(HeatPump(41_000, system_type=None), max_power_kw=1.0)
    most = backed_up.compute_max_heat([np.nan, 20.0])
    result = backed_up.run_at_load(30_000.0, outdoor_temp_f=[np.nan, 20.0])
    assert np.isnan([most[0], result.heat_btu_per_h[0], result.power_kw[0], result.unmet_load_btu_per_h[0]]).all()
    assert most[1] == backed_up.compute_max_heat(20.0) == result.heat_btu_per_h[1]
    room_temps_f = compute_holding_temp(
        backed_up, heat_loss_btu_per_h_per_f=LOSS_BTU_PER_H_PER_F, outdoor_temp_f=[np.nan, 20.0]
    )
    assert np.isnan(room_temps_f[0]) and 20 < room_temps_f[1] < 68


def test_house_settles_where_loss_and_heat_are_equal():
    backed_up = HeaterOnBackup(HeatPump(41_000, system_type=None), max_power_kw=1.5)
    outdoor_temps_f = np.array([-10.0, 5.0, 30.0, 55.0])
    room_temps_f = compute_holding_temp(
        backed_up, heat_loss_btu_per_h_per_f=LOSS_BTU_PER_H_PER_F, outdoor_temp_f=outdoor_temps_f, setting_f=68.0
    )
    assert np.all(np.diff(room_temps_f) > 0) and room_temps_f[-1] == 68
    is_cool = room_temps_f < 68
    heat = backed_up.compute_max_heat(outdoor_temps_f, room_temp_f=room_temps_f)
    np.testing.assert_allclose(
        heat[is_cool], LOSS_BTU_PER_H_PER_F * (room_temps_f - outdoor_temps_f)[is_cool], rtol=1e-3
    )


def test_house_without_heat_ends_as_cold_as_outdoors_unless_something_warms_it():
    house = {"heat_loss_btu_per_h_per_f": 500.0, "outdoor_temp_f": 10.0}
    assert compute_holding_temp(None, **house) == 10
    assert compute_holding_temp(None, gains_btu_per_h=10_000.0, **house) == pytest.approx(30.0, abs=0.01)
    assert compute_holding_temp(None, gains_btu_per_h=90_000.0, **house) == 68
    assert compute_holding_temp(None, gains_btu_per_h=90_000.0, setting_f=72.0, **house) == 72
    assert compute_holding_temp(None, heat_loss_btu_per_h_per_f=500.0, outdoor_temp_f=80.0) == 68


@pytest.mark.parametrize(
    "arguments",
    [
        {"heat_loss_btu_per_h_per_f": 0.0},
        {"heat_loss_btu_per_h_per_f": np.nan},
        {"gains_btu_per_h": -1.0},
        {"setting_f": np.nan},
    ],
)
def test_impossible_houses_are_rejected(arguments):
    house = {"heat_loss_btu_per_h_per_f": 500.0, "outdoor_temp_f": 10.0} | arguments
    with pytest.raises(ValueError, match=next(iter(arguments))):
        compute_holding_temp(None, **house)


def test_battery_lasts_until_the_hour_that_empties_it():
    assert compute_supply_hours(0.25, energy_kwh=13.5) == 54
    assert compute_supply_hours(0.0, energy_kwh=13.5) == np.inf
    assert compute_supply_hours([1.0, 1.0, 2.0, 2.0], energy_kwh=3.0) == 2.5
    assert compute_supply_hours([1.0, 1.0, 2.0, 2.0], energy_kwh=0.5) == 0.5
    assert compute_supply_hours([0.0, 0.0, 2.0], energy_kwh=1.0) == 2.5
    # It outlasts the hours given, and nothing says for how long.
    assert compute_supply_hours([1.0, 1.0], energy_kwh=2.0) == np.inf
    assert compute_supply_hours(np.array(1.0), energy_kwh=0.0) == 0
    for power_kw, energy_kwh in ((-1.0, 5.0), (1.0, -5.0), ([1.0, np.nan], 5.0), ([[1.0, 2.0]], 5.0)):
        with pytest.raises(ValueError, match="power_kw|energy_kwh"):
            compute_supply_hours(power_kw, energy_kwh)


def test_hours_above_count_up_to_the_first_cold_one():
    assert compute_hours_above([60.0, 50.0, 41.0, 39.0, 42.0], threshold_f=40.0) == 3
    assert compute_hours_above([60.0, 50.0], threshold_f=40.0) == np.inf
    assert compute_hours_above([40.0, 50.0], threshold_f=40.0) == 0
    np.testing.assert_array_equal(compute_hours_above([[60.0, 31.0], [60.0, 33.0]]), [1.0, np.inf])
    with pytest.raises(ValueError, match="room_temp_f"):
        compute_hours_above([60.0, np.nan])


@needs_simulator
def test_simulated_house_cools_toward_its_holding_temperature():
    from birches.house import Building, HouseSimulation, Site, UnlistedWindows, compute_zone_loss
    from birches.house.building import TYPICAL_ZONE

    zone = dataclasses.replace(TYPICAL_ZONE, name="house", unlisted_windows=UnlistedWindows(1.0, 0.12))
    building, site = Building((zone,), air_changes_at_50_pa=9.0), Site.from_constant_weather(5.0, hour_count=150)
    setting_f = np.full((1, 120), 68.0)
    room_temps_f, power_kw = {}, {}
    for name, heaters in {
        "nothing": [],
        "heat pump": [ZoneHeater(HeaterOnBackup(HeatPump(41_000, system_type=None), max_power_kw=1.0), [0])],
        "boiler": [ZoneHeater(HeaterOnBackup(OilBoiler(85_000), max_power_kw=0.5), [0])],
    }.items():
        simulation = HouseSimulation(building, site, heaters=heaters)
        simulation.warm_up(24)
        result = simulation.run_hours(setting_f)
        room_temps_f[name], power_kw[name] = result.room_temp_f[0], result.equipment.power_kw

    assert np.all(room_temps_f["boiler"] > 67.9)
    assert np.all(room_temps_f["nothing"] < room_temps_f["heat pump"])
    assert compute_hours_above(room_temps_f["nothing"]) < compute_hours_above(room_temps_f["heat pump"], 40.0)
    assert compute_hours_above(room_temps_f["boiler"]) == np.inf
    assert np.all(power_kw["heat pump"] <= 1.0 + 1e-9) and np.all(power_kw["boiler"] < 0.3)
    assert 10 < compute_supply_hours(power_kw["heat pump"][0], energy_kwh=13.5) < 16
    assert compute_supply_hours(power_kw["boiler"][0], energy_kwh=13.5) > 100

    loss_btu_per_h_per_f = compute_zone_loss(zone, 9.0, 5.0).total_btu_per_h / (68.0 - 5.0)
    held_f = compute_holding_temp(
        HeaterOnBackup(HeatPump(41_000, system_type=None), max_power_kw=1.0),
        heat_loss_btu_per_h_per_f=loss_btu_per_h_per_f,
        outdoor_temp_f=5.0,
    )
    # After five days the house is within a few degrees of where it settles, and still on its way down.
    assert held_f < room_temps_f["heat pump"][-1] < held_f + 4
    assert room_temps_f["nothing"][-1] < 5.0 + 4
