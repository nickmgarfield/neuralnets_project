"""Tests of what every heater promises, whatever its kind."""

import numpy as np
import pytest

from birches import (
    CondensingBoiler,
    DuctSystem,
    ElectricHeater,
    EnergySource,
    Furnace,
    HeaterGroup,
    HeaterOnBackup,
    HeatPump,
    HeatPumpSystemType,
    OilBoiler,
)
from birches.heat_pump import refrigerant

HEATERS = {
    "heat pump": HeatPump(20_000, system_type=None),
    "installed heat pump": HeatPump(20_000, HeatPumpSystemType.DUCTED, field_factor=0.8),
    "three heat pumps": HeaterGroup(HeatPump(20_000, system_type=None), count=3),
    "oil boiler": OilBoiler(100_000, hot_water_load_btu_per_h=2_000),
    "furnace": Furnace(60_000, 0.95),
    "ducted furnace": Furnace(60_000, 0.95, ducts=DuctSystem.from_house(1600)),
    "propane boiler": CondensingBoiler(85_000),
    "baseboards": ElectricHeater(30_000),
    "boiler on a generator": HeaterOnBackup(OilBoiler(100_000), max_power_kw=1.0),
}
# Heaters whose performance depends on the weather.
WEATHER_DEPENDENT = ("heat pump", "installed heat pump", "three heat pumps", "ducted furnace")
TEMPS_F = np.array([[5.0], [40.0]])
LOADS_BTU_PER_H = np.array([0.0, 6_000.0, 15_000.0, 200_000.0])


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_heat_and_unmet_load_add_up_to_the_load(heater):
    result = heater.run_at_load(LOADS_BTU_PER_H, outdoor_temp_f=TEMPS_F, room_temp_f=68.0)
    max_heat = heater.compute_max_heat(TEMPS_F, room_temp_f=68.0)
    assert result.heat_btu_per_h.shape == (2, 4) and max_heat.shape == (2, 1)
    np.testing.assert_allclose(result.heat_btu_per_h + result.unmet_load_btu_per_h, np.tile(LOADS_BTU_PER_H, (2, 1)))
    np.testing.assert_allclose(result.heat_btu_per_h, np.minimum(LOADS_BTU_PER_H, max_heat))


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_more_heat_takes_more_energy(heater):
    result = heater.run_at_load([0.0, 3_000.0, 6_000.0, 12_000.0], outdoor_temp_f=TEMPS_F, room_temp_f=68.0)
    assert np.all(np.diff(result.energy_btu_per_h) > 0)
    assert np.all((result.fuel_btu_per_h[:, 1:] > 0) == (heater.energy_source is not EnergySource.ELECTRICITY))


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_negative_load_is_rejected(heater):
    with pytest.raises(ValueError, match="negative"):
        heater.run_at_load(-1.0, outdoor_temp_f=32.0)


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_missing_load_gives_missing_results(heater):
    result = heater.run_at_load([np.nan, 6_000.0], outdoor_temp_f=30.0)
    assert np.isnan([result.heat_btu_per_h[0], result.energy_btu_per_h[0], result.unmet_load_btu_per_h[0]]).all()
    assert result.energy_btu_per_h[1] == pytest.approx(
        float(heater.run_at_load(6_000.0, outdoor_temp_f=30.0).energy_btu_per_h)
    )


@pytest.mark.parametrize("name", WEATHER_DEPENDENT)
def test_missing_weather_gives_missing_results(name):
    heater = HEATERS[name]
    result = heater.run_at_load(6_000.0, outdoor_temp_f=[np.nan, 30.0])
    assert np.isnan([result.heat_btu_per_h[0], result.energy_btu_per_h[0], heater.compute_max_heat(np.nan)]).all()
    assert result.energy_btu_per_h[1] == pytest.approx(
        float(heater.run_at_load(6_000.0, outdoor_temp_f=30.0).energy_btu_per_h)
    )


def test_missing_hour_does_not_slow_the_others():
    # The solver would otherwise wait for the missing hour until its last step.
    steps = 0
    solve = refrigerant.compute_isentropic_work

    def count(*args):
        nonlocal steps
        steps += 1
        return solve(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(refrigerant, "compute_isentropic_work", count)
        HeatPump(20_000, system_type=None).compute_steady_cop(6_000.0, outdoor_temp_f=np.array([10.0, 30.0]))
        without_gap, steps = steps, 0
        HeatPump(20_000, system_type=None).compute_steady_cop(6_000.0, outdoor_temp_f=np.array([10.0, np.nan]))
    assert steps <= without_gap


def test_group_shares_the_load():
    one, three = HeatPump(20_000, system_type=None), HEATERS["three heat pumps"]
    assert three.run_at_load(30_000, outdoor_temp_f=20.0).power_kw == pytest.approx(
        3 * one.run_at_load(10_000, outdoor_temp_f=20.0).power_kw
    )
    assert three.run_at_load(30_000, outdoor_temp_f=20.0).cop == pytest.approx(
        one.run_at_load(10_000, outdoor_temp_f=20.0).cop
    )


def test_efficiency_means_the_same_for_all_heaters():
    load = 6_000.0
    boiler, pump = (
        heater.run_at_load(load, outdoor_temp_f=30)
        for heater in (OilBoiler(100_000), HeatPump(20_000, HeatPumpSystemType.DUCTED, field_factor=0.8))
    )
    for result in (boiler, pump):
        assert result.efficiency == pytest.approx(load / result.energy_btu_per_h)
    assert boiler.efficiency < boiler.fuel_efficiency < 1 < pump.efficiency
    assert pump.efficiency == pump.cop
    # A ratio that does not apply is no number, and never one that looks like an answer.
    assert np.isnan(boiler.cop) and np.isnan(pump.fuel_efficiency)


def test_temperatures_cannot_be_mistaken_for_loads():
    for name in ("run_at_load", "run_at_speed", "compute_steady_cop", "compute_required_speed"):
        with pytest.raises(TypeError, match="positional"):
            getattr(HeatPump(20_000, system_type=None), name)(1.0, 20)


def test_fractional_group_is_a_larger_heater():
    group, larger = HeaterGroup(ElectricHeater(5_000), 1.5), ElectricHeater(7_500)
    np.testing.assert_allclose(group.run_at_load(9_000, outdoor_temp_f=30), larger.run_at_load(9_000))


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_results_are_arrays_even_for_one_number(heater):
    result = heater.run_at_load(6_000, outdoor_temp_f=30)
    values = (*result, result.energy_btu_per_h, result.efficiency, result.cop, heater.compute_max_heat(30))
    assert all(type(value) is np.ndarray and value.shape == () for value in values)
    in_list = heater.run_at_load([6_000, 7_000], outdoor_temp_f=30)
    assert all(type(value) is np.ndarray and value.shape == (2,) for value in in_list)


@pytest.mark.parametrize("heater", HEATERS.values(), ids=HEATERS)
def test_running_draws_at_least_the_average(heater):
    loads = np.array([0.0, 3_000.0, 6_000.0, 12_000.0, 200_000.0])
    average_kw = heater.run_at_load(loads, outdoor_temp_f=TEMPS_F, room_temp_f=68.0).power_kw
    running_kw = heater.compute_running_power(loads, outdoor_temp_f=TEMPS_F, room_temp_f=68.0)
    assert type(running_kw) is np.ndarray and running_kw.shape == (2, 5)
    assert np.all(running_kw >= average_kw - 1e-9)
    assert np.all(np.diff(running_kw) >= -1e-9)
    # A heater that never rests draws its average.
    np.testing.assert_allclose(running_kw[:, -1], average_kw[:, -1])
    assert np.isnan(heater.compute_running_power(np.nan, outdoor_temp_f=30.0))
    with pytest.raises(ValueError, match="negative"):
        heater.compute_running_power(-1.0, outdoor_temp_f=30.0)


def test_burner_draws_the_same_at_any_load():
    boiler, furnace = OilBoiler(100_000), Furnace(60_000, 0.95)
    for heater, running_kw in ((boiler, boiler.burner_power_kw + boiler.circulator_power_kw), (furnace, 0.472)):
        draws_kw = heater.compute_running_power([3_000.0, 30_000.0], outdoor_temp_f=20.0)
        assert draws_kw == pytest.approx([running_kw, running_kw], rel=0.001)
    # A boiler without a load still fires to stay hot, but its water rests.
    assert boiler.compute_running_power(0.0) == boiler.burner_power_kw
    assert furnace.compute_running_power(0.0, outdoor_temp_f=20.0) == 0


def test_heat_pump_below_its_lowest_output_draws_that_of_this_output():
    heat_pump = HeatPump(20_000, system_type=None)
    lowest_btu_per_h = heat_pump.min_heat_fraction * heat_pump.nominal_heat_btu_per_h
    at_lowest_kw = heat_pump.run_at_load(lowest_btu_per_h, outdoor_temp_f=30.0).power_kw
    assert heat_pump.compute_running_power(lowest_btu_per_h / 4, outdoor_temp_f=30.0) == pytest.approx(at_lowest_kw)
    assert heat_pump.compute_running_power(0.0, outdoor_temp_f=30.0) == heat_pump.idle_power_kw
    assert heat_pump.compute_running_power(6_000.0, outdoor_temp_f=-30.0) == heat_pump.idle_power_kw
