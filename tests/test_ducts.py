"""Tests of the duct model and its predictions for homes."""

import numpy as np
import pytest

from model import validate_ducts
from model.ducts import DuctLocation, DuctSystem
from model.units import BTU_PER_KWH

BASEMENT = DuctSystem.from_house(150.0, DuctLocation.BASEMENT)


def test_losses_and_delivery_account_for_all_heat():
    result = BASEMENT.run(50_000, 1500.0, [-20.0, 0.0, 15.0])
    total = result.delivery_efficiency + result.leakage_loss + result.conduction_loss + result.return_loss
    np.testing.assert_allclose(total, 1.0)


def test_delivery_matches_register_heat():
    system = DuctSystem(30.0, 10.0, supply_leakage=0.1, return_leakage=0.05, insulation_r=4.0)
    result = system.run(50_000, 1500.0, -5.0)
    capacity = 1.2 * 1.006 / 3600 * BTU_PER_KWH * 1500.0
    duct_space_temp_c = 20.0 - 0.4 * 25.0
    kept = np.exp(-30.0 * 10.7639 * 1.8 / (system.bare_duct_r + 4.0 * system.insulation_effectiveness) / capacity)
    register_temp_c = duct_space_temp_c + kept * (result.supply_temp_c - duct_space_temp_c)
    # Leaked air is replaced at room temperature, so only the air that arrives counts, above room temperature.
    register_heat_btu_per_h = 0.9 * capacity * (register_temp_c - 20.0)
    assert result.delivery_efficiency == pytest.approx(register_heat_btu_per_h / 50_000)


def test_perfect_ducts_lose_nothing():
    system = DuctSystem(0.0, 0.0, supply_leakage=0.0, return_leakage=0.0)
    assert system.run(50_000, 1500.0, -20.0).distribution_efficiency == pytest.approx(1.0)


def test_ducts_in_heated_space_waste_nothing():
    system = DuctSystem.from_house(150.0, DuctLocation.HEATED_SPACE)
    assert system.run(50_000, 1500.0, -20.0).distribution_efficiency == pytest.approx(1.0)


def test_sealing_and_insulation_help():
    improved = DuctSystem.from_house(150.0, DuctLocation.BASEMENT, is_sealed=True, insulation_r=8.0)
    conditions = (50_000, 1500.0, -5.0)
    assert improved.run(*conditions).distribution_efficiency > BASEMENT.run(*conditions).distribution_efficiency


def test_low_airflow_wastes_more():
    efficiency = validate_ducts.compute_low_airflow_losses(BASEMENT, [1.0, 0.7, 0.4])
    assert np.all(np.diff(efficiency) < 0)


@pytest.mark.parametrize("arguments", [(0.0, 1500.0), (50_000, 0.0)])
def test_nonpositive_heat_or_airflow_is_rejected(arguments):
    with pytest.raises(ValueError, match="positive"):
        BASEMENT.run(*arguments, outdoor_temp_c=0.0)


def test_impossible_leakage_is_rejected():
    with pytest.raises(ValueError, match="Leakage"):
        DuctSystem(30.0, 10.0, supply_leakage=1.0)


def test_default_resistances_match_the_fit():
    fitted = validate_ducts.fit_duct_resistance(validate_ducts.load_duct_benchmarks(), validate_ducts.load_duct_tests())
    assert fitted["bare_duct_r"] == pytest.approx(BASEMENT.bare_duct_r, abs=0.02)
    assert fitted["insulation_effectiveness"] == pytest.approx(BASEMENT.insulation_effectiveness, abs=0.01)


def test_benchmark_cases_are_reproduced():
    benchmarks = validate_ducts.load_duct_benchmarks()
    errors = 100 * validate_ducts.predict_benchmarks(benchmarks) - benchmarks["delivery_pct"]
    assert errors.abs().max() < 5


def test_homes_are_predicted_better_than_by_their_average():
    results = validate_ducts.evaluate_duct_tests(validate_ducts.load_duct_tests())
    spread = (results["delivery_pct"] - results["delivery_pct"].mean()).abs().mean()
    assert results["error"].abs().mean() < 7.5 < spread


def test_transcribed_averages_match_the_source():
    averages = validate_ducts.load_duct_tests().groupby("stage")["delivery_pct"].mean()
    assert averages["before"] == pytest.approx(64, abs=0.6)
    assert averages["after"] == pytest.approx(76, abs=0.6)


def test_recovery_default_matches_homes():
    recovery = validate_ducts.evaluate_recovery(validate_ducts.load_duct_home_efficiency())
    assert recovery["recovered"].mean() == pytest.approx(DuctLocation.CRAWLSPACE.value, abs=0.01)


@pytest.mark.parametrize("supply_share", [0.35, 0.65])
@pytest.mark.parametrize("pressure_share", [0.35, 0.7])
def test_cold_homes_are_predicted_without_fitting(supply_share, pressure_share):
    homes = validate_ducts.load_cold_homes().loc[["all"]]
    predicted = validate_ducts.predict_cold_homes(homes, supply_share, pressure_share)
    errors = predicted - homes[["delivery_pct", "system_pct"]]
    assert errors.abs().to_numpy().max() < 7


def test_benefit_of_sealing_cold_homes_is_not_exaggerated():
    homes = validate_ducts.load_cold_homes()
    predicted = validate_ducts.predict_cold_homes(homes)["system_pct"]
    measured_gain = homes["system_pct"]["after_sealing"] - homes["system_pct"]["before_sealing"]
    assert 0 < predicted["after_sealing"] - predicted["before_sealing"] < measured_gain
