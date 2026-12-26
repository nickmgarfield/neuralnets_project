"""Tests of the installed heat pump model and the field data behind it."""

import numpy as np
import pytest

from model import installed, validate_installed
from model.heat_pump import HeatPump
from model.installed import InstalledHeatPump, SystemType
from model.units import BTU_PER_KWH

HEAT_PUMP = HeatPump(nominal_heat_btu_per_h=20_000)
REFERENCE_TEMP_C = -3.6


@pytest.fixture(scope="module")
def comparison():
    return validate_installed.run_field_comparison()


def test_factor_scales_cop_at_reference_temperature():
    laboratory = HEAT_PUMP.run_at_load(10_000, REFERENCE_TEMP_C)
    result = InstalledHeatPump(HEAT_PUMP, field_factor=0.8).run_at_load(10_000, REFERENCE_TEMP_C)
    assert result.cop == pytest.approx(0.8 * laboratory.cop)
    assert result.heat_btu_per_h / (result.power_kw * BTU_PER_KWH) == pytest.approx(result.cop)


def test_heat_output_is_unchanged():
    result = InstalledHeatPump(HEAT_PUMP, field_factor=0.5).run_at_load(300_000, -10.0)
    assert result.heat_btu_per_h == pytest.approx(HEAT_PUMP.compute_max_heat(-10.0))
    assert result.unmet_load_btu_per_h == pytest.approx(300_000 - result.heat_btu_per_h)


def test_no_load_uses_no_power():
    result = InstalledHeatPump(HEAT_PUMP, field_factor=0.8).run_at_load(0.0, 0.0)
    assert result.power_kw == 0
    assert np.isnan(result.cop)


@pytest.mark.parametrize("system_type", SystemType)
def test_better_percentile_uses_less_power(system_type):
    power_kw = [
        InstalledHeatPump.from_system_type(HEAT_PUMP, system_type, percentile).run_at_load(10_000, 0.0).power_kw
        for percentile in (25, 40, 50, 75)
    ]
    assert np.all(np.diff(power_kw) < 0)


@pytest.mark.parametrize("percentile", [24, 76])
def test_unsupported_percentile_is_rejected(percentile):
    with pytest.raises(ValueError):
        InstalledHeatPump.from_system_type(HEAT_PUMP, SystemType.DUCTED, percentile)


def test_nonpositive_factor_is_rejected():
    with pytest.raises(ValueError):
        InstalledHeatPump(HEAT_PUMP, field_factor=0.0)


@pytest.mark.parametrize("system_type", [SystemType.DUCTLESS_MULTI_ZONE, SystemType.DUCTED])
def test_factors_match_the_field_data(comparison, system_type):
    _, summary = comparison
    factors = summary.loc[summary["system_type"] == system_type.value, "field_factor"]
    np.testing.assert_allclose(installed.FIELD_FACTORS[system_type], factors.quantile([0.25, 0.5, 0.75]), atol=0.01)


def test_single_zone_factors_match_the_field_data(comparison):
    _, summary = comparison
    is_single_zone = summary["system_type"] == SystemType.DUCTLESS_SINGLE_ZONE.value
    median = summary.loc[is_single_zone, "field_factor"].median()
    maine_cops = validate_installed.load_maine_unit_cops()
    expected = median * np.quantile(maine_cops, [0.25, 0.5, 0.75]) / np.median(maine_cops)
    np.testing.assert_allclose(installed.FIELD_FACTORS[SystemType.DUCTLESS_SINGLE_ZONE], expected, atol=0.01)


def test_temperature_factors_match_the_field_data(comparison):
    hours, _ = comparison
    effect = validate_installed.compute_temperature_effect(hours)
    np.testing.assert_allclose(installed.TEMPERATURE_FACTORS, effect["median"], atol=0.01)
    np.testing.assert_allclose(installed.FACTOR_TEMPS_C, effect["outdoor_temp_c"], atol=0.1)


def test_factors_remove_bias_in_held_out_homes(comparison):
    _, summary = comparison
    errors = validate_installed.evaluate_held_out(summary)
    assert errors["laboratory"].mean() < -0.25
    assert abs(errors["installed"].mean()) < 0.05


def test_maine_efficiency_is_predicted_within_a_tenth():
    maine = validate_installed.evaluate_maine()
    assert np.log(maine["installed_cop"] / maine["cop"]).abs().median() < 0.10


def test_measured_efficiencies_are_plausible(comparison):
    _, summary = comparison
    assert summary["field_cop"].between(1, 6).all()
