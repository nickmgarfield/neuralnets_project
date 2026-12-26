"""Tests of the wood stove model and the data behind it."""

import dataclasses

import numpy as np
import pytest

from model import stove, validate_stove
from model.stove import StoveBody, StoveType, WoodStove

NONCATALYTIC = WoodStove.from_type(StoveType.NONCATALYTIC)
BODY = StoveBody(mass_kg=177.0, surface_area_m2=1.4)
BURN_RATES_KG_H = np.array([0.6, 1.0, 2.0, 4.0])


@pytest.fixture(scope="module")
def tests():
    return validate_stove.load_stove_tests()


@pytest.fixture(scope="module")
def surface_tests():
    return validate_stove.load_surface_tests()


@pytest.mark.parametrize("stove_type", StoveType)
def test_energy_is_conserved(stove_type):
    point = WoodStove.from_type(stove_type).run_at_burn_rate(BURN_RATES_KG_H)
    total = point.efficiency + point.chemical_loss + point.latent_loss + point.sensible_loss
    np.testing.assert_allclose(total, 1.0)
    np.testing.assert_allclose(point.heat_kw, point.efficiency * point.fuel_kw)


def test_faster_burning_is_cleaner_but_heats_the_flue():
    point = NONCATALYTIC.run_at_burn_rate(BURN_RATES_KG_H)
    assert np.all(np.diff(point.chemical_loss) < 0)
    assert np.all(np.diff(point.flue_temp_c) > 0)


def test_wet_wood_is_less_efficient():
    dry, wet = (float(NONCATALYTIC.run_at_burn_rate(1.5, moisture).efficiency) for moisture in (0.15, 0.35))
    assert wet < dry


def test_latent_loss_of_oven_dry_wood():
    # 0.54 kg of water at 2.44 MJ/kg from 19.8 MJ of wood.
    assert stove.compute_latent_loss(0.0) == pytest.approx(0.54 * 2.44 / 19.8)


def test_surface_flux_is_zero_at_room_temperature():
    assert stove.compute_surface_heat_flux(21.0, 21.0) == pytest.approx(0.0)


def test_surface_flux_at_500_f():
    # Radiation 0.9 * 5.67e-8 * (533.2^4 - 294.2^4) = 3.74 and convection 1.5 * 239^(4/3) = 2.22 kW/m2.
    assert float(stove.compute_surface_heat_flux(260.0, 21.0)) == pytest.approx(5.97, abs=0.03)


def test_match_rating_reaches_the_rating():
    rated = NONCATALYTIC.match_rating(0.75, rated_burn_rates_kg_h=(1.0, 3.0))
    assert rated.run_at_burn_rate(np.array([1.0, 3.0])).efficiency.mean() == pytest.approx(0.75)


def test_impossible_rating_is_rejected():
    with pytest.raises(ValueError):
        NONCATALYTIC.match_rating(0.95)


def test_zero_burn_rate_is_rejected():
    with pytest.raises(ValueError):
        NONCATALYTIC.run_at_burn_rate(0.0)


@pytest.mark.parametrize("moisture", [-0.1, 1.0])
def test_invalid_moisture_is_rejected(moisture):
    with pytest.raises(ValueError):
        NONCATALYTIC.run_at_burn_rate(1.0, moisture)


def test_fire_delivers_the_heat_of_its_loads():
    fire = stove.simulate_fire(NONCATALYTIC, BODY, [4.0, 4.0], 1.5, wood_moisture=0.2, cooling_h=48.0)
    expected_kwh = 2 * 1.5 * float(NONCATALYTIC.run_at_burn_rate(4.0 * 0.8 / 1.5, 0.2).heat_kw)
    assert fire.heat_kw.sum() / 60 == pytest.approx(expected_kwh, rel=0.01)
    assert fire.surface_temp_c[-1] == pytest.approx(stove.DEFAULT_ROOM_TEMP_C, abs=2.0)


def test_heavier_stove_has_a_steadier_surface():
    swings = []
    for mass_kg in (100.0, 300.0):
        fire = stove.simulate_fire(NONCATALYTIC, StoveBody(mass_kg, 1.4), [3.0] * 5, 1.5)
        last_load = (fire.time_h >= 6.0) & (fire.time_h < 7.5)
        swings.append(np.ptp(fire.surface_temp_c[last_load]))
    assert swings[1] < swings[0]


def test_reported_losses_add_up_to_reported_efficiency(tests):
    usable = tests[tests["note"] == ""]
    remainder = 1 - usable["chemical_loss"] - usable["latent_loss"] - usable["sensible_loss"]
    np.testing.assert_allclose(remainder, usable["efficiency"], atol=0.031)


def test_reported_flue_loss_matches_flow_and_temperature(tests):
    capacity = stove.compute_flue_capacity(tests["burn_rate_kg_h"], tests["flue_flow_g_s"], tests["moisture"])
    fuel_kw = tests["burn_rate_kg_h"] * stove.WOOD_HEATING_VALUE_KWH_PER_KG
    np.testing.assert_allclose(capacity * tests["flue_rise_c"] / fuel_kw, tests["sensible_loss"], atol=0.035)


@pytest.mark.parametrize("stove_type", StoveType)
def test_constants_match_the_tests(tests, stove_type):
    training = tests[(tests["study"] == "arb") & (tests["type"] == stove_type)]
    fitted = dataclasses.astuple(validate_stove.fit_stove(training))
    np.testing.assert_allclose(stove.STOVE_CONSTANTS[stove_type], fitted, atol=0.01)


def test_conductance_matches_the_tests(tests):
    coefficient, exponent, _ = validate_stove.fit_conductance(tests[tests["study"] == "arb"])
    assert coefficient == pytest.approx(stove.CONDUCTANCE_COEFFICIENT, abs=0.01)
    assert exponent == pytest.approx(stove.CONDUCTANCE_EXPONENT, abs=0.001)


def test_efficiency_of_unseen_study(tests):
    results = validate_stove.evaluate_efficiency(tests)
    errors = results.loc[results["study"] == "doe", "error_points"]
    assert errors.abs().mean() < 4


def test_flue_temperature_of_unseen_stove(surface_tests):
    results = validate_stove.evaluate_surface_tests(surface_tests)
    assert (results["predicted_flue_c"] - results["flue_c"]).abs().mean() < 12


def test_surface_area_does_not_depend_on_burn_rate(surface_tests):
    area_m2 = validate_stove.evaluate_surface_tests(surface_tests)["area_m2"]
    assert area_m2.std() / area_m2.mean() < 0.15


def test_burn_shape_matches_the_tests(surface_tests):
    assert np.median(validate_stove.fit_burn_shape(surface_tests)) == pytest.approx(stove.BURN_SHAPE_EXPONENT, abs=0.05)


def test_home_factors_match_the_field_data():
    factors = validate_stove.evaluate_homes().set_index("stove_type")["factor"]
    assert factors["conventional"] == pytest.approx(stove.CONVENTIONAL_HOME_FACTOR, abs=0.005)
    assert factors["certified"] == pytest.approx(stove.CERTIFIED_HOME_FACTOR, abs=0.005)
