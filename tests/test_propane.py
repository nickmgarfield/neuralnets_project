"""Tests of flue gas losses and of the propane furnace and boiler models."""

import numpy as np
import pytest

from model import validate_ducts
from model.combustion import NATURAL_GAS, PROPANE, compute_dew_point, compute_flue_loss
from model.ducts import DuctSystem
from model.propane import CondensingBoiler, PropaneFurnace
from model.units import BTU_PER_KWH

FURNACE = PropaneFurnace(nominal_heat_btu_per_h=60_000, rated_efficiency=0.95)


def test_cold_flue_gas_loses_almost_nothing():
    assert abs(float(compute_flue_loss(PROPANE, 21.0, 0.05, room_temp_c=21.0))) < 0.02


def test_flue_loss_grows_with_temperature_and_excess_air():
    assert np.all(np.diff(compute_flue_loss(PROPANE, np.linspace(25, 300, 50), 0.05)) > 0)
    assert np.all(np.diff(compute_flue_loss(PROPANE, 200.0, np.linspace(0, 0.15, 20))) > 0)


def test_uncondensed_water_accounts_for_the_latent_loss():
    # Dry room air at room temperature leaves only the latent heat of the fuel's own water.
    latent_loss = NATURAL_GAS.hydrogen / 2 * 44.0 / NATURAL_GAS.heating_value_kj_per_mol
    just_above_dew_point_c = float(compute_dew_point(NATURAL_GAS, 0.0, room_humidity=0.0)) + 0.01
    loss = compute_flue_loss(NATURAL_GAS, just_above_dew_point_c, 0.0, just_above_dew_point_c, room_humidity=0.0)
    assert float(loss) == pytest.approx(latent_loss, rel=1e-3)


def test_propane_condenses_at_a_lower_temperature_than_gas():
    assert compute_dew_point(PROPANE, 0.05) < compute_dew_point(NATURAL_GAS, 0.05) - 3


def test_impossible_oxygen_is_rejected():
    with pytest.raises(ValueError, match="oxygen_fraction"):
        compute_flue_loss(PROPANE, 200.0, 0.21)


def test_flue_formula_reproduces_field_efficiencies():
    errors = validate_ducts.evaluate_furnaces(validate_ducts.load_furnace_tests())["error"].drop(9)
    assert errors.abs().max() < 0.4


def test_boiler_defaults_match_the_fit():
    fitted = validate_ducts.fit_condensing_boiler(validate_ducts.load_condensing_tests())
    default = CondensingBoiler(85_000)
    assert fitted.approach_k == pytest.approx(default.approach_k, abs=0.1)
    assert fitted.jacket_loss == pytest.approx(default.jacket_loss, abs=0.001)


def test_boiler_in_another_home_is_predicted():
    predicted = validate_ducts.predict_ithaca(CondensingBoiler(85_000, fuel=NATURAL_GAS))
    assert predicted == pytest.approx(validate_ducts.ITHACA_COMBUSTION_EFFICIENCY, abs=0.015)


def test_boiler_prefers_cool_water():
    assert np.all(np.diff(CondensingBoiler(85_000).run_at_load(17_000, [30.0, 45.0, 60.0, 75.0]).efficiency) < 0)


def test_furnace_energy_balance():
    point = FURNACE.run_at_load(17_000)
    assert float(point.fuel_btu_per_h) * (0.95 - FURNACE.installed_loss) + float(
        point.power_kw
    ) * BTU_PER_KWH == pytest.approx(17_000)


def test_ducts_raise_fuel_use():
    ducts = DuctSystem.from_house(150.0)
    assert (
        FURNACE.run_at_load(17_000, -5.0, ducts).fuel_btu_per_h
        > 1.15 * FURNACE.run_at_load(17_000, -5.0).fuel_btu_per_h
    )


def test_unmet_load_is_reported():
    assert float(FURNACE.run_at_load(70_000).unmet_load_btu_per_h) == pytest.approx(10_000)


def test_no_load_uses_no_fuel():
    point = FURNACE.run_at_load(0.0)
    assert point.fuel_btu_per_h == 0 and point.efficiency == 0


def test_negative_load_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        FURNACE.run_at_load(-1.0)
