"""Tests of the heat pump model, its calibration and its published accuracy."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from birches.common.units import BTU_PER_KWH, FAHRENHEIT_TO_RANKINE
from birches.heat_pump import HeatPump, cycle, refrigerant
from birches.heat_pump.heat_pump import GENERIC_CONSTANTS, GENERIC_LOG_SPREAD
from studies import calibrate_heat_pump, fit_refrigerant, validate_heat_pump

HEAT_PUMP = HeatPump(20_000, system_type=None)
FROST_FREE_HEAT_PUMP = HeatPump(20_000, system_type=None, has_frost_losses=False)
TYPICAL_AIR_CAPACITY_RATE = 0.031


def test_generic_constants_match_a_fresh_calibration():
    population = calibrate_heat_pump.calibrate_population(calibrate_heat_pump.load_lab_tests())
    assert population.constants == pytest.approx(GENERIC_CONSTANTS, rel=0.02)
    assert population.log_spread == pytest.approx(GENERIC_LOG_SPREAD, abs=0.03)


def test_saved_validation_results_can_be_reproduced():
    saved_results = pd.read_csv(validate_heat_pump.RESULTS_PATH)
    saved_unit_results = saved_results[saved_results["unit"] == "ORNL-6"]
    new_unit_results = validate_heat_pump.evaluate_unit("ORNL-6")
    for column in ("calibrated_cop", "calibrated_heat"):
        np.testing.assert_allclose(new_unit_results[column], saved_unit_results[column], atol=0.003)


def test_saved_validation_results_meet_published_accuracy():
    results = pd.read_csv(validate_heat_pump.RESULTS_PATH)
    assert results["calibrated_heat"].abs().mean() < 0.05
    assert results["calibrated_cop"].abs().median() < 0.05
    assert np.sqrt((results["calibrated_cop"] ** 2).mean()) < 0.10


def test_cold_max_heat_beats_straight_line():
    errors = pd.concat(
        [validate_heat_pump.evaluate_cold_max_heat("ORNL-5"), validate_heat_pump.evaluate_cold_max_heat("ORNL-7b")]
    )
    assert errors["model"].abs().max() < 0.06
    assert errors["straight_line"].abs().min() > 0.06


def test_uncalibrated_model_matches_independent_data():
    errors = validate_heat_pump.compute_marsik_errors()
    assert abs(errors.mean()) < 0.06
    assert np.sqrt((errors**2).mean()) < 0.15


def test_lab_tests_are_complete_and_plausible():
    tests = calibrate_heat_pump.load_lab_tests(steady_only=False)
    assert tests["unit"].nunique() == 13
    assert len(tests) == 255
    assert tests["cop"].between(0.7, 10).all()
    assert tests["airflow_fraction"].between(0.2, 1.2).all()


def test_refrigerant_polynomials_match_coolprop():
    exact = fit_refrigerant.compute_exact_properties()
    evaporating_temps_f, condensing_temps_f = exact.evaporating_temps_f, exact.condensing_temps_f
    # Only enthalpy differences have physical meaning.
    reference_enthalpy = refrigerant.compute_liquid_enthalpy(86.0)

    assert refrigerant.compute_suction_density(evaporating_temps_f) == pytest.approx(exact.suction_densities, rel=0.005)
    assert refrigerant.compute_saturation_pressure(evaporating_temps_f) == pytest.approx(
        exact.evaporating_pressures, rel=0.005
    )
    assert refrigerant.compute_saturation_pressure(condensing_temps_f) == pytest.approx(
        exact.condensing_pressures, rel=0.005
    )
    assert refrigerant.compute_liquid_enthalpy(condensing_temps_f) == pytest.approx(exact.liquid_enthalpies, rel=0.002)
    assert refrigerant.compute_suction_enthalpy(evaporating_temps_f) - reference_enthalpy == pytest.approx(
        exact.suction_enthalpies - reference_enthalpy, rel=0.002
    )

    evaporating_grid, condensing_grid = np.meshgrid(evaporating_temps_f, condensing_temps_f, indexing="ij")
    is_realistic = condensing_grid - evaporating_grid > 7
    assert refrigerant.compute_isentropic_work(
        evaporating_grid[is_realistic], condensing_grid[is_realistic]
    ) == pytest.approx(exact.isentropic_works[is_realistic], rel=0.005)


def test_solution_satisfies_the_cycle_equations():
    heat_fraction, outdoor_temp_f, room_temp_f, air_capacity_rate = 0.5, 14.0, 70.0, 0.028
    result = cycle.solve_cycle(
        GENERIC_CONSTANTS,
        heat_fraction=heat_fraction,
        outdoor_temp_f=outdoor_temp_f,
        room_temp_f=room_temp_f,
        airflow_fraction=1.0,
        air_capacity_rate=air_capacity_rate,
    )
    work = result.power_fraction - GENERIC_CONSTANTS.standby_power

    # Repeat the calculation by hand, starting from the solution.
    effectiveness = 1 - np.exp(-GENERIC_CONSTANTS.indoor_coil_conductance / air_capacity_rate)
    condensing_temp_f = room_temp_f + heat_fraction / (effectiveness * air_capacity_rate)
    outdoor_heat = heat_fraction - work
    evaporating_temp_f = outdoor_temp_f - outdoor_heat / GENERIC_CONSTANTS.outdoor_coil_conductance
    refrigerant_flow = outdoor_heat / (
        refrigerant.compute_suction_enthalpy(evaporating_temp_f)
        - refrigerant.compute_liquid_enthalpy(condensing_temp_f)
    )
    pressure_ratio = refrigerant.compute_saturation_pressure(
        condensing_temp_f
    ) / refrigerant.compute_saturation_pressure(evaporating_temp_f)
    ideal_work = refrigerant_flow * refrigerant.compute_isentropic_work(evaporating_temp_f, condensing_temp_f)
    loss_factor = GENERIC_CONSTANTS.work_factor * (1 + GENERIC_CONSTANTS.work_loss * (pressure_ratio / 6) ** 3)
    assert work == pytest.approx(ideal_work * loss_factor, rel=1e-4)


def test_solver_converges_for_unusual_units_and_weather():
    random = np.random.default_rng(0)
    heat_fractions = np.sort(random.uniform(0.05, 1.5, 2000))
    outdoor_temps_f = random.uniform(-31, 61, 2000)
    for _ in range(20):
        variation = 2 * GENERIC_LOG_SPREAD * random.normal(size=6)
        constants = cycle.HeatPumpConstants(*np.exp(np.log(GENERIC_CONSTANTS) + variation))
        varied_weather, fixed_weather = (
            cycle.solve_cycle(
                constants,
                heat_fraction=heat_fractions,
                outdoor_temp_f=temp_f,
                room_temp_f=70.0,
                airflow_fraction=1.0,
                air_capacity_rate=TYPICAL_AIR_CAPACITY_RATE,
            )
            for temp_f in (outdoor_temps_f, -4.0)
        )
        assert np.all(np.isfinite(varied_weather.power_fraction))
        assert np.all(varied_weather.power_fraction > constants.standby_power)
        assert np.all(varied_weather.displacement > 0)
        # run_at_speed() relies on more heat always needing more speed.
        assert np.all(np.diff(fixed_weather.displacement) > -1e-9)


@pytest.mark.parametrize("load_btu_per_h", [2_700, 6_800, np.inf])
def test_cop_stays_below_the_carnot_limit(load_btu_per_h):
    outdoor_temps_f = np.linspace(-13, 59, 81)
    carnot_cop = (70 + FAHRENHEIT_TO_RANKINE) / (70 - outdoor_temps_f)
    assert np.all(FROST_FREE_HEAT_PUMP.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temps_f).cop < carnot_cop)


@pytest.mark.parametrize("load_btu_per_h", [2_700, 6_800])
def test_cop_rises_with_outdoor_temperature(load_btu_per_h):
    outdoor_temps_f = np.linspace(-13, 59, 81)
    assert np.all(np.diff(FROST_FREE_HEAT_PUMP.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temps_f).cop) > 0)


def test_cop_improves_with_cooler_room_more_airflow_and_part_load():
    assert (
        HEAT_PUMP.run_at_load(7_000, outdoor_temp_f=23, room_temp_f=64).cop
        > HEAT_PUMP.run_at_load(7_000, outdoor_temp_f=23, room_temp_f=73).cop
    )
    assert (
        HEAT_PUMP.run_at_load(10_000, outdoor_temp_f=23, airflow_fraction=1.0).cop
        > HEAT_PUMP.run_at_load(10_000, outdoor_temp_f=23, airflow_fraction=0.5).cop
    )
    assert HEAT_PUMP.run_at_load(10_000, outdoor_temp_f=32).cop > HEAT_PUMP.run_at_load(np.inf, outdoor_temp_f=32).cop


def test_calibration_recovers_a_known_unit():
    true_constants = cycle.HeatPumpConstants(0.078, 0.067, 2.0, 0.02, 1.6, 0.8)
    true_unit = HeatPump(20_000, system_type=None, constants=true_constants)
    outdoor_temps_f = np.array([47, 47, 17, 17, -4])
    heats_btu_per_h = np.array([20_000, 6_000, 13_000, 6_800, 10_000])
    calibrated = HEAT_PUMP.calibrate_to_tests(
        outdoor_temp_f=outdoor_temps_f,
        heat_btu_per_h=heats_btu_per_h,
        cop=true_unit.compute_steady_cop(heats_btu_per_h, outdoor_temp_f=outdoor_temps_f),
    )

    def compute_error(heat_pump):
        return abs(
            np.log(
                heat_pump.compute_steady_cop(8_500, outdoor_temp_f=10)
                / true_unit.compute_steady_cop(8_500, outdoor_temp_f=10)
            )
        )

    assert compute_error(calibrated) < 0.03 < compute_error(HEAT_PUMP)


def test_speed_and_heat_are_consistent():
    outdoor_temps_f = np.array([-4.0, 17.0, 47.0])
    speeds = [0.4, 0.9, 1.0]
    result = HEAT_PUMP.run_at_speed(speeds, outdoor_temp_f=outdoor_temps_f)
    assert HEAT_PUMP.compute_required_speed(result.heat_btu_per_h, outdoor_temp_f=outdoor_temps_f) == pytest.approx(
        speeds, rel=1e-3
    )
    assert result.cop == pytest.approx(
        HEAT_PUMP.compute_steady_cop(result.heat_btu_per_h, outdoor_temp_f=outdoor_temps_f), rel=1e-6
    )


def test_max_heat_equals_nominal_heat_at_the_nominal_temperature():
    assert HEAT_PUMP.compute_max_heat(47) == pytest.approx(20_000, rel=1e-3)


def test_max_heat_passes_through_data_sheet_points():
    heat_pump = FROST_FREE_HEAT_PUMP.calibrate_max_heat(
        outdoor_temp_f=[47, 5, 17], max_heat_btu_per_h=[20_000, 15_000, 17_000]
    )
    assert heat_pump.compute_max_heat([5, 17, 47]) == pytest.approx([15_000, 17_000, 20_000], rel=2e-3)
    assert heat_pump.compute_max_heat(-4) < 15_000
    assert heat_pump.compute_max_heat(5, room_temp_f=61) > heat_pump.compute_max_heat(5, room_temp_f=75)


def test_heat_power_and_unmet_load_add_up():
    loads_btu_per_h = np.array([0, 1_000, 10_000, 30_000])
    result = HEAT_PUMP.run_at_load(loads_btu_per_h, outdoor_temp_f=32)
    np.testing.assert_allclose(result.heat_btu_per_h + result.unmet_load_btu_per_h, loads_btu_per_h)
    np.testing.assert_allclose(result.heat_btu_per_h[1:] / (result.power_kw[1:] * BTU_PER_KWH), result.cop[1:])


def test_idle_unit_draws_its_idle_power():
    result = HEAT_PUMP.run_at_load(0, outdoor_temp_f=[32, -30])
    assert result.power_kw == pytest.approx([HEAT_PUMP.idle_power_kw] * 2)
    assert np.all(result.cop == 0)


def test_power_rises_smoothly_from_idle_to_continuous_running():
    min_heat_btu_per_h = HEAT_PUMP.min_heat_fraction * HEAT_PUMP.nominal_heat_btu_per_h
    power_kw = HEAT_PUMP.run_at_load(np.linspace(0, 1.2, 200) * min_heat_btu_per_h, outdoor_temp_f=32).power_kw
    assert np.all(np.diff(power_kw) > 0) and np.diff(power_kw).max() < 0.01
    without_idle = dataclasses.replace(HEAT_PUMP, idle_power_kw=0.0)
    # The measured cycling loss covers the idle draw except at the smallest loads.
    assert (
        without_idle.run_at_load(0.6 * min_heat_btu_per_h, outdoor_temp_f=32).cop
        == HEAT_PUMP.run_at_load(0.6 * min_heat_btu_per_h, outdoor_temp_f=32).cop
    )
    assert (
        without_idle.run_at_load(0.05 * min_heat_btu_per_h, outdoor_temp_f=32).cop
        > HEAT_PUMP.run_at_load(0.05 * min_heat_btu_per_h, outdoor_temp_f=32).cop
    )


def test_cycling_lowers_cop():
    min_heat_btu_per_h = HEAT_PUMP.min_heat_fraction * HEAT_PUMP.nominal_heat_btu_per_h
    assert (
        HEAT_PUMP.run_at_load(1_000, outdoor_temp_f=32).cop
        < HEAT_PUMP.run_at_load(min_heat_btu_per_h, outdoor_temp_f=32).cop
    )


def test_unit_is_off_below_the_shutoff_temperature():
    assert HEAT_PUMP.run_at_load(10_000, outdoor_temp_f=-20).unmet_load_btu_per_h == 10_000


@pytest.mark.parametrize(
    "arguments",
    [
        {"nominal_heat_btu_per_h": 0},
        {"nominal_heat_btu_per_h": 20_000, "min_heat_fraction": 1.5},
        {"nominal_heat_btu_per_h": 20_000, "full_airflow_cfm": 0},
        {"nominal_heat_btu_per_h": 20_000, "nominal_speed": 0},
        {"nominal_heat_btu_per_h": 20_000, "top_speed_temps_f": (0, 10), "top_speed_fractions": (1,)},
        {"nominal_heat_btu_per_h": 20_000, "top_speed_temps_f": (10, 0), "top_speed_fractions": (1, 1)},
    ],
)
def test_invalid_heat_pump_is_rejected(arguments):
    with pytest.raises(ValueError):
        HeatPump(**{"system_type": None} | arguments)


def test_invalid_conditions_are_rejected():
    with pytest.raises(ValueError):
        HEAT_PUMP.run_at_load(-1, outdoor_temp_f=32)
    with pytest.raises(ValueError):
        HEAT_PUMP.run_at_speed(0, outdoor_temp_f=32)
    with pytest.raises(ValueError):
        HEAT_PUMP.calibrate_to_tests(outdoor_temp_f=[32], heat_btu_per_h=[1], cop=[0])
