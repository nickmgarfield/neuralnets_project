"""Tests of the oil boiler model, its calibration and its published accuracy."""

import numpy as np
import pytest

from model import validate_boiler
from model.boiler import DESIGN_WATER_TEMP_C, BoilerControl, OilBoiler

BOILER = OilBoiler(nominal_heat_btu_per_h=100_000, steady_efficiency=0.80, idle_loss_fraction=0.02)


@pytest.fixture(scope="module")
def tests():
    return validate_boiler.load_boiler_tests()


@pytest.fixture(scope="module")
def units():
    return validate_boiler.load_boiler_units()


def test_transcribed_efficiencies_match_the_source():
    tests = validate_boiler.load_boiler_tests(representative_only=False)
    calculated = 100 * tests["heat_btu_per_h"] / tests["fuel_btu_per_h"]
    np.testing.assert_allclose(calculated, tests["reported_efficiency_pct"], atol=0.3)


def test_efficiency_at_full_load_is_steady_efficiency():
    assert BOILER.run_at_load(100_000).efficiency == pytest.approx(0.80)


def test_idle_fuel_use_is_idle_loss():
    result = BOILER.run_at_load(0.0)
    assert result.fuel_btu_per_h == pytest.approx(0.02 * 100_000 / 0.80)
    assert result.efficiency == 0


def test_efficiency_rises_with_load():
    assert np.all(np.diff(BOILER.run_at_load(np.linspace(0, 100_000, 50)).efficiency) > 0)


def test_heating_and_hot_water_loads_add():
    assert BOILER.run_at_load(17_000, 3_000).fuel_btu_per_h == pytest.approx(BOILER.run_at_load(20_000).fuel_btu_per_h)


def test_excess_load_is_unmet():
    result = BOILER.run_at_load(120_000)
    assert result.heat_btu_per_h == pytest.approx(100_000)
    assert result.unmet_load_btu_per_h == pytest.approx(20_000)


def test_cooler_water_reduces_idle_loss():
    hot = BOILER.run_at_load(0.0, water_temp_c=DESIGN_WATER_TEMP_C).fuel_btu_per_h
    cool = BOILER.run_at_load(0.0, water_temp_c=54.0).fuel_btu_per_h
    assert 0 < cool < hot / 2


def test_circulator_runs_only_for_heating():
    heating = BOILER.run_at_load(17_000).power_kw
    hot_water = BOILER.run_at_load(0.0, 17_000).power_kw
    assert heating - hot_water == pytest.approx(17_000 / 100_000 * BOILER.circulator_power_kw)


def test_negative_load_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        BOILER.run_at_load(-1.0)


def test_invalid_efficiency_is_rejected():
    with pytest.raises(ValueError, match="steady_efficiency"):
        OilBoiler(nominal_heat_btu_per_h=100_000, steady_efficiency=84.0)


def test_calibration_recovers_a_known_boiler():
    heat_btu_per_h = np.array([0.0, 10_000, 33_000, 100_000])
    fitted = OilBoiler(100_000).calibrate_to_tests(heat_btu_per_h, BOILER.run_at_load(heat_btu_per_h).fuel_btu_per_h)
    assert fitted.steady_efficiency == pytest.approx(0.80, abs=1e-3)
    assert fitted.idle_loss_fraction == pytest.approx(0.02, abs=1e-4)


def test_calibration_needs_two_tests():
    with pytest.raises(ValueError, match="two tests"):
        BOILER.calibrate_to_tests([10.0], [12.0])


def test_typical_constants_match_a_fresh_calibration(tests, units):
    fitted = validate_boiler.fit_units(tests, units)
    combustion_gap = (fitted["combustion_pct"] / 100 - fitted["steady_efficiency"]).median()
    for control in BoilerControl:
        boiler = OilBoiler.from_inspection(100_000, combustion_efficiency=0.84, control=control)
        typical_idle_loss = fitted.loc[fitted["control"] == control.value, "idle_loss_fraction"].median()
        assert boiler.idle_loss_fraction == pytest.approx(typical_idle_loss, abs=2e-4)
        assert boiler.steady_efficiency == pytest.approx(0.84 - combustion_gap, abs=2e-3)
    oil = fitted[fitted["fuel"] == "oil"]
    assert OilBoiler(100_000).steady_efficiency == pytest.approx(oil["steady_efficiency"].median(), abs=2e-3)


def test_part_load_errors_meet_published_accuracy(tests, units):
    results = validate_boiler.evaluate_part_load(tests, units)
    assert results["calibrated"].abs().median() < 0.03
    assert results["two_test"].abs().median() < 0.04
    assert results["label"].abs().median() > 0.15


def test_annual_efficiency_matches_the_source(units):
    hours = validate_boiler.compute_source_full_load_hours(units, 3)
    predicted = validate_boiler.compute_annual_efficiency(units["steady_pct"] / 100, units["idle_pct"] / 100, hours)
    differences = (100 * predicted - units["annual_3x_pct"]).dropna()
    assert differences.abs().max() < 1.0


def test_annual_efficiency_agrees_with_hourly_simulation():
    hourly_load_btu_per_h = np.maximum(40_000 * np.cos(np.linspace(0, 2 * np.pi, 8760)), 0) + 1_700
    simulated = hourly_load_btu_per_h.sum() / BOILER.run_at_load(hourly_load_btu_per_h).fuel_btu_per_h.sum()
    annual = validate_boiler.compute_annual_efficiency(0.80, 0.02, hourly_load_btu_per_h.sum() / 100_000)
    assert annual == pytest.approx(simulated)


def test_older_boilers_follow_the_model():
    assert validate_boiler.evaluate_older_boilers().abs().max().max() < 0.03
