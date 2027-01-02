"""Tests of the wood stove model and the data behind it."""

import dataclasses

import numpy as np
import pytest

from birches import EnergySource, stove
from birches.stove import StoveType, WoodStove
from studies import validate_stove

NONCATALYTIC = WoodStove.from_type(StoveType.NONCATALYTIC, field_factor=1)
BURN_RATES_LB_PER_H = np.array([1.3, 2.2, 4.4, 8.8])


@pytest.fixture(scope="module")
def tests():
    return validate_stove.load_stove_tests()


@pytest.fixture(scope="module")
def surface_tests():
    return validate_stove.load_surface_tests()


@pytest.mark.parametrize("stove_type", StoveType)
def test_energy_is_conserved(stove_type):
    point = WoodStove.from_type(stove_type, field_factor=1).run_at_burn_rate(BURN_RATES_LB_PER_H)
    total = point.efficiency + point.chemical_loss + point.latent_loss + point.sensible_loss
    np.testing.assert_allclose(total, 1.0)
    np.testing.assert_allclose(point.heat_btu_per_h, point.efficiency * point.fuel_btu_per_h)


def test_faster_burning_is_cleaner_but_heats_the_flue():
    point = NONCATALYTIC.run_at_burn_rate(BURN_RATES_LB_PER_H)
    assert np.all(np.diff(point.chemical_loss) < 0)
    assert np.all(np.diff(point.flue_temp_f) > 0)


def test_wet_wood_is_less_efficient():
    dry, wet = (
        float(NONCATALYTIC.run_at_burn_rate(3.0, wood_moisture=moisture).efficiency) for moisture in (0.15, 0.35)
    )
    assert wet < dry


def test_latent_loss_of_oven_dry_wood():
    # 0.54 lb of water at 1,049 Btu/lb from 8,510 Btu of wood.
    assert stove.compute_latent_loss(0.0) == pytest.approx(0.54 * 1_049 / 8_510)


def test_surface_flux_is_zero_at_room_temperature():
    assert stove.compute_surface_heat_flux(70.0, 70.0) == pytest.approx(0.0)


def test_surface_flux_at_500_f():
    # Radiation 0.9 * 1.714e-9 * (959.67^4 - 529.67^4) = 1,187 and convection 0.217 * 430^(4/3) = 704 Btu/h per ft2.
    assert float(stove.compute_surface_heat_flux(500.0, 70.0)) == pytest.approx(1_891, rel=0.005)


def test_zero_burn_rate_is_rejected():
    with pytest.raises(ValueError):
        NONCATALYTIC.run_at_burn_rate(0.0)


@pytest.mark.parametrize("moisture", [-0.1, 1.0])
def test_invalid_moisture_is_rejected(moisture):
    with pytest.raises(ValueError):
        NONCATALYTIC.run_at_burn_rate(1.0, wood_moisture=moisture)


def test_reported_losses_add_up_to_reported_efficiency(tests):
    usable = tests[tests["note"] == ""]
    remainder = 1 - usable["chemical_loss"] - usable["latent_loss"] - usable["sensible_loss"]
    np.testing.assert_allclose(remainder, usable["efficiency"], atol=0.031)


def test_reported_flue_loss_matches_flow_and_temperature(tests):
    capacity = stove.compute_flue_capacity(tests["burn_rate_lb_per_h"], tests["flue_flow_lb_per_h"], tests["moisture"])
    fuel_btu_per_h = tests["burn_rate_lb_per_h"] * stove.WOOD_HEATING_VALUE_BTU_PER_LB
    np.testing.assert_allclose(capacity * tests["flue_rise_f"] / fuel_btu_per_h, tests["sensible_loss"], atol=0.035)


@pytest.mark.parametrize("stove_type", StoveType)
def test_constants_match_the_tests(tests, stove_type):
    training = tests[(tests["study"] == "arb") & (tests["type"] == stove_type)]
    fitted = dataclasses.astuple(validate_stove.fit_stove(training))
    np.testing.assert_allclose(
        dataclasses.astuple(WoodStove.from_type(stove_type, field_factor=1)), fitted, rtol=0.005, atol=0.005
    )


def test_conductance_matches_the_tests(tests):
    coefficient, exponent, _ = validate_stove.fit_conductance(tests[tests["study"] == "arb"])
    assert coefficient == pytest.approx(stove.CONDUCTANCE_COEFFICIENT, abs=0.005)
    assert exponent == pytest.approx(stove.CONDUCTANCE_EXPONENT, abs=0.001)


def test_efficiency_of_unseen_study(tests):
    results = validate_stove.evaluate_efficiency(tests)
    errors = results.loc[results["study"] == "doe", "error_points"]
    assert errors.abs().mean() < 4


def test_flue_temperature_of_unseen_stove(surface_tests):
    results = validate_stove.evaluate_surface_tests(surface_tests)
    assert (results["predicted_flue_f"] - results["flue_f"]).abs().mean() < 22


def test_surface_area_does_not_depend_on_burn_rate(surface_tests):
    area_ft2 = validate_stove.evaluate_surface_tests(surface_tests)["area_ft2"]
    assert area_ft2.std() / area_ft2.mean() < 0.15


def test_field_factors_match_the_field_data():
    factors = validate_stove.evaluate_homes().set_index("stove_type")["factor"]
    assert factors["conventional"] == pytest.approx(stove.CONVENTIONAL_FIELD_FACTOR, abs=0.005)
    assert factors["certified"] == pytest.approx(stove.CERTIFIED_FIELD_FACTOR, abs=0.005)


def test_certification_reproduces_airflow_and_combustion():
    stove_from_report = WoodStove.from_certification([1.0, 3.0], [12.0, 8.0], [0.95, 0.93])
    point = stove_from_report.run_at_burn_rate(np.array([1.0, 3.0]))
    np.testing.assert_allclose(point.flue_flow_lb_per_h, [13.0, 27.0])
    np.testing.assert_allclose(point.chemical_loss, 0.06)


def test_certified_efficiency_from_airflow():
    results = validate_stove.evaluate_certification(validate_stove.load_certification_tests())
    assert (results["report"] - results["efficiency_pct"]).abs().mean() < 3.5


def test_reported_heat_matches_wood_burned():
    runs = validate_stove.load_certification_tests()
    fuel_btu_per_h = runs["burn_rate_lb_per_h"] * stove.WOOD_HEATING_VALUE_BTU_PER_LB
    np.testing.assert_allclose(fuel_btu_per_h * runs["efficiency"], runs["heat_btu_per_h"], rtol=0.06)


@pytest.mark.parametrize("stove_type", StoveType)
def test_stoves_do_worse_at_home(stove_type):
    laboratory = WoodStove.from_type(stove_type, field_factor=1)
    home = WoodStove.from_type(stove_type)
    in_laboratory, at_home = laboratory.run_at_burn_rate(3.0), home.run_at_burn_rate(3.0)
    assert at_home.efficiency == pytest.approx(home.field_factor * in_laboratory.efficiency)
    assert at_home.fuel_btu_per_h == in_laboratory.fuel_btu_per_h
    assert home.energy_source is EnergySource.WOOD
    assert home.field_factor < 1


def test_certified_stove_is_modeled_at_home_unless_told_otherwise():
    runs = ([1.0, 3.0], [12.0, 8.0], [0.95, 0.93])
    home, laboratory = WoodStove.from_certification(*runs), WoodStove.from_certification(*runs, field_factor=1)
    ratio = home.run_at_burn_rate(2.0).heat_btu_per_h / laboratory.run_at_burn_rate(2.0).heat_btu_per_h
    assert ratio == pytest.approx(stove.CERTIFIED_FIELD_FACTOR)


def test_moisture_and_room_temperature_may_be_arrays():
    moistures, room_temps_f = [0.15, 0.35], [60.0, 80.0]
    together = NONCATALYTIC.run_at_burn_rate(3.0, wood_moisture=moistures, room_temp_f=room_temps_f)
    alone = [
        NONCATALYTIC.run_at_burn_rate(3.0, wood_moisture=moisture, room_temp_f=temp_f)
        for moisture, temp_f in zip(moistures, room_temps_f, strict=True)
    ]
    np.testing.assert_allclose(np.array(together), np.array(alone).T)
    assert all(type(value) is np.ndarray for value in alone[0])
    with pytest.raises(ValueError, match="moisture content of 90% is too wet to burn"):
        NONCATALYTIC.run_at_burn_rate(3.0, wood_moisture=[0.2, 0.9])
