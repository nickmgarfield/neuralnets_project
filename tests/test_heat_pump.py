"""Tests of the heat pump model, its calibration and its published accuracy."""

import numpy as np
import pandas as pd
import pytest

from model import calibrate, cycle, refrigerant, validate
from model.heat_pump import GENERIC_CONSTANTS, GENERIC_LOG_SPREAD, HeatPump
from model.units import BTU_PER_KWH

HEAT_PUMP = HeatPump(nominal_heat_btu_per_h=20_000)
FROST_FREE_HEAT_PUMP = HeatPump(nominal_heat_btu_per_h=20_000, has_frost_losses=False)
TYPICAL_AIR_CAPACITY_RATE = 0.055


def test_generic_constants_match_a_fresh_calibration():
    population = calibrate.calibrate_population(calibrate.load_lab_tests())
    assert population.constants == pytest.approx(GENERIC_CONSTANTS, rel=0.02)
    assert population.log_spread == pytest.approx(GENERIC_LOG_SPREAD, abs=0.03)


def test_saved_validation_results_can_be_reproduced():
    saved_results = pd.read_csv(validate.RESULTS_PATH)
    saved_unit_results = saved_results[saved_results["unit"] == "ORNL-6"]
    new_unit_results = validate.evaluate_unit("ORNL-6")
    for column in ("calibrated_cop", "calibrated_heat"):
        np.testing.assert_allclose(new_unit_results[column], saved_unit_results[column], atol=0.003)


def test_saved_validation_results_meet_published_accuracy():
    results = pd.read_csv(validate.RESULTS_PATH)
    assert results["calibrated_heat"].abs().mean() < 0.05
    assert results["calibrated_cop"].abs().median() < 0.05
    assert np.sqrt((results["calibrated_cop"] ** 2).mean()) < 0.10


def test_cold_max_heat_beats_straight_line():
    errors = pd.concat([validate.evaluate_cold_max_heat("ORNL-5"), validate.evaluate_cold_max_heat("ORNL-7b")])
    assert errors["model"].abs().max() < 0.06
    assert errors["straight_line"].abs().min() > 0.06


def test_uncalibrated_model_matches_independent_data():
    errors = validate.compute_marsik_errors()
    assert abs(errors.mean()) < 0.06
    assert np.sqrt((errors**2).mean()) < 0.15


def test_lab_tests_are_complete_and_plausible():
    tests = calibrate.load_lab_tests(steady_only=False)
    assert tests["unit"].nunique() == 13
    assert len(tests) == 255
    assert tests["cop"].between(0.7, 10).all()
    assert tests["airflow_fraction"].between(0.2, 1.2).all()


def test_refrigerant_polynomials_match_coolprop():
    pytest.importorskip("CoolProp")
    exact = refrigerant.compute_exact_properties()
    evaporating_temps_c, condensing_temps_c = exact.evaporating_temps_c, exact.condensing_temps_c
    # Only enthalpy differences have physical meaning.
    reference_enthalpy = refrigerant.liquid_enthalpy(30.0)

    assert refrigerant.suction_density(evaporating_temps_c) == pytest.approx(exact.suction_densities, rel=0.005)
    assert refrigerant.saturation_pressure(evaporating_temps_c) == pytest.approx(exact.evaporating_pressures, rel=0.005)
    assert refrigerant.saturation_pressure(condensing_temps_c) == pytest.approx(exact.condensing_pressures, rel=0.005)
    assert refrigerant.liquid_enthalpy(condensing_temps_c) == pytest.approx(exact.liquid_enthalpies, rel=0.002)
    assert refrigerant.suction_enthalpy(evaporating_temps_c) - reference_enthalpy == pytest.approx(
        exact.suction_enthalpies - reference_enthalpy, rel=0.002
    )

    evaporating_grid, condensing_grid = np.meshgrid(evaporating_temps_c, condensing_temps_c, indexing="ij")
    is_realistic = condensing_grid - evaporating_grid > 4
    assert refrigerant.isentropic_work(evaporating_grid[is_realistic], condensing_grid[is_realistic]) == pytest.approx(
        exact.isentropic_works[is_realistic], rel=0.005
    )


def test_solution_satisfies_the_cycle_equations():
    heat_fraction, outdoor_temp_c, indoor_temp_c, air_capacity_rate = 0.5, -10.0, 21.0, 0.05
    result = cycle.solve_cycle(GENERIC_CONSTANTS, heat_fraction, outdoor_temp_c, indoor_temp_c, 1.0, air_capacity_rate)
    work = result.power_fraction - GENERIC_CONSTANTS.standby_power

    # Repeat the calculation by hand, starting from the solution.
    effectiveness = 1 - np.exp(-GENERIC_CONSTANTS.indoor_coil_conductance / air_capacity_rate)
    condensing_temp_c = indoor_temp_c + heat_fraction / (effectiveness * air_capacity_rate)
    outdoor_heat = heat_fraction - work
    evaporating_temp_c = outdoor_temp_c - outdoor_heat / GENERIC_CONSTANTS.outdoor_coil_conductance
    refrigerant_flow = outdoor_heat / (
        refrigerant.suction_enthalpy(evaporating_temp_c) - refrigerant.liquid_enthalpy(condensing_temp_c)
    )
    pressure_ratio = refrigerant.saturation_pressure(condensing_temp_c) / refrigerant.saturation_pressure(
        evaporating_temp_c
    )
    ideal_work = refrigerant_flow * refrigerant.isentropic_work(evaporating_temp_c, condensing_temp_c)
    loss_factor = GENERIC_CONSTANTS.work_factor * (1 + GENERIC_CONSTANTS.work_loss * (pressure_ratio / 6) ** 3)
    assert work == pytest.approx(ideal_work * loss_factor, rel=1e-4)


def test_solver_converges_for_unusual_units_and_weather():
    random = np.random.default_rng(0)
    heat_fractions = np.sort(random.uniform(0.05, 1.5, 2000))
    outdoor_temps_c = random.uniform(-35, 16, 2000)
    for _ in range(20):
        variation = 2 * GENERIC_LOG_SPREAD * random.normal(size=6)
        constants = cycle.UnitConstants(*np.exp(np.log(GENERIC_CONSTANTS) + variation))
        varied_weather, fixed_weather = (
            cycle.solve_cycle(constants, heat_fractions, temp_c, 21.0, 1.0, TYPICAL_AIR_CAPACITY_RATE)
            for temp_c in (outdoor_temps_c, -20.0)
        )
        assert np.all(np.isfinite(varied_weather.power_fraction))
        assert np.all(varied_weather.power_fraction > constants.standby_power)
        assert np.all(varied_weather.displacement > 0)
        # run_at_speed() relies on more heat always needing more speed.
        assert np.all(np.diff(fixed_weather.displacement) > -1e-9)


@pytest.mark.parametrize("load_btu_per_h", [2_700, 6_800, np.inf])
def test_cop_stays_below_the_carnot_limit(load_btu_per_h):
    outdoor_temps_c = np.linspace(-25, 15, 81)
    carnot_cop = (21 + 273.15) / (21 - outdoor_temps_c)
    assert np.all(FROST_FREE_HEAT_PUMP.compute_cop(outdoor_temps_c, load_btu_per_h) < carnot_cop)


@pytest.mark.parametrize("load_btu_per_h", [2_700, 6_800])
def test_cop_rises_with_outdoor_temperature(load_btu_per_h):
    outdoor_temps_c = np.linspace(-25, 15, 81)
    assert np.all(np.diff(FROST_FREE_HEAT_PUMP.compute_cop(outdoor_temps_c, load_btu_per_h)) > 0)


def test_cop_improves_with_cooler_room_more_airflow_and_part_load():
    assert HEAT_PUMP.compute_cop(-5, 2.0, indoor_temp_c=18) > HEAT_PUMP.compute_cop(-5, 2.0, indoor_temp_c=23)
    assert HEAT_PUMP.compute_cop(-5, 3.0, airflow_fraction=1.0) > HEAT_PUMP.compute_cop(-5, 3.0, airflow_fraction=0.5)
    assert HEAT_PUMP.compute_cop(0, load_btu_per_h=10_000) > HEAT_PUMP.compute_cop(0)


def test_calibration_recovers_a_known_unit():
    true_constants = cycle.UnitConstants(0.14, 0.12, 2.0, 0.02, 1.6, 0.8)
    true_unit = HeatPump(nominal_heat_btu_per_h=20_000, constants=true_constants)
    outdoor_temps_c = np.array([8.3, 8.3, -8.3, -8.3, -20])
    heats_btu_per_h = np.array([20_000, 6_000, 13_000, 6_800, 10_000])
    calibrated = HEAT_PUMP.calibrate_to_tests(
        outdoor_temps_c, heats_btu_per_h, true_unit.compute_steady_cop(heats_btu_per_h, outdoor_temps_c)
    )

    def compute_error(heat_pump):
        return abs(np.log(heat_pump.compute_steady_cop(8_500, -12) / true_unit.compute_steady_cop(8_500, -12)))

    assert compute_error(calibrated) < 0.03 < compute_error(HEAT_PUMP)


def test_speed_and_heat_are_consistent():
    outdoor_temps_c = np.array([-20.0, -8.0, 8.3])
    speeds = [0.4, 0.9, 1.0]
    result = HEAT_PUMP.run_at_speed(speeds, outdoor_temps_c)
    assert HEAT_PUMP.compute_required_speed(result.heat_btu_per_h, outdoor_temps_c) == pytest.approx(speeds, rel=1e-3)
    assert result.cop == pytest.approx(HEAT_PUMP.compute_steady_cop(result.heat_btu_per_h, outdoor_temps_c), rel=1e-6)


def test_max_heat_equals_nominal_heat_at_the_nominal_temperature():
    assert HEAT_PUMP.compute_max_heat(8.3) == pytest.approx(20_000, rel=1e-3)


def test_max_heat_passes_through_data_sheet_points():
    heat_pump = FROST_FREE_HEAT_PUMP.calibrate_max_heat(
        outdoor_temp_c=[8.3, -15, -8.3], max_heat_btu_per_h=[20_000, 15_000, 17_000]
    )
    assert heat_pump.compute_max_heat([-15, -8.3, 8.3]) == pytest.approx([15_000, 17_000, 20_000], rel=2e-3)
    assert heat_pump.compute_max_heat(-20) < 15_000
    assert heat_pump.compute_max_heat(-15, indoor_temp_c=16) > heat_pump.compute_max_heat(-15, indoor_temp_c=24)


def test_heat_power_and_unmet_load_add_up():
    loads_btu_per_h = np.array([0, 1_000, 10_000, 30_000])
    result = HEAT_PUMP.run_at_load(loads_btu_per_h, outdoor_temp_c=0.0)
    np.testing.assert_allclose(result.heat_btu_per_h + result.unmet_load_btu_per_h, loads_btu_per_h)
    np.testing.assert_allclose(result.heat_btu_per_h[1:] / (result.power_kw[1:] * BTU_PER_KWH), result.cop[1:])


def test_no_load_uses_no_power():
    result = HEAT_PUMP.run_at_load(0, outdoor_temp_c=0.0)
    assert result.power_kw == 0
    assert np.isnan(result.cop)


def test_cycling_lowers_cop():
    min_heat_btu_per_h = HEAT_PUMP.min_heat_fraction * HEAT_PUMP.nominal_heat_btu_per_h
    assert HEAT_PUMP.compute_cop(0, load_btu_per_h=1_000) < HEAT_PUMP.compute_cop(0, load_btu_per_h=min_heat_btu_per_h)


def test_unit_is_off_below_the_shutoff_temperature():
    assert HEAT_PUMP.run_at_load(10_000, outdoor_temp_c=-30).unmet_load_btu_per_h == 10_000


@pytest.mark.parametrize(
    "arguments",
    [
        {"nominal_heat_btu_per_h": 0},
        {"nominal_heat_btu_per_h": 20_000, "min_heat_fraction": 1.5},
        {"nominal_heat_btu_per_h": 20_000, "full_airflow_m3_per_h": 0},
        {"nominal_heat_btu_per_h": 20_000, "nominal_speed": 0},
        {"nominal_heat_btu_per_h": 20_000, "top_speed_temps_c": (0, 10), "top_speed_fractions": (1,)},
        {"nominal_heat_btu_per_h": 20_000, "top_speed_temps_c": (10, 0), "top_speed_fractions": (1, 1)},
    ],
)
def test_invalid_heat_pump_is_rejected(arguments):
    with pytest.raises(ValueError):
        HeatPump(**arguments)


def test_invalid_conditions_are_rejected():
    with pytest.raises(ValueError):
        HEAT_PUMP.run_at_load(-1, outdoor_temp_c=0)
    with pytest.raises(ValueError):
        HEAT_PUMP.run_at_speed(0, outdoor_temp_c=0)
    with pytest.raises(ValueError):
        HEAT_PUMP.calibrate_to_tests(outdoor_temp_c=[0], heat_btu_per_h=[1], cop=[0])
