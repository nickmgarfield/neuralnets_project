"""Tests of heat pumps in real homes and the field data behind them."""

import dataclasses

import numpy as np
import pytest

from birches.common.units import BTU_PER_KWH
from birches.heat_pump import HeatPump, HeatPumpSystemType, compute_field_factor, field_factors
from studies import validate_installed

HEAT_PUMP = HeatPump(20_000, system_type=None)
REFERENCE_TEMP_F = field_factors.FACTOR_TEMPS_F[2]


@pytest.fixture(scope="module")
def comparison():
    return validate_installed.run_field_comparison()


def _install(**changes):
    return dataclasses.replace(HEAT_PUMP, system_type=HeatPumpSystemType.DUCTED, **changes)


def test_factor_scales_cop_at_reference_temperature():
    laboratory = HEAT_PUMP.run_at_load(10_000, outdoor_temp_f=REFERENCE_TEMP_F)
    result = _install(field_factor=0.8).run_at_load(10_000, outdoor_temp_f=REFERENCE_TEMP_F)
    assert result.cop == pytest.approx(0.8 * laboratory.cop)
    assert result.heat_btu_per_h / (result.power_kw * BTU_PER_KWH) == pytest.approx(result.cop)


def test_heat_output_is_unchanged():
    result = _install(field_factor=0.5).run_at_load(300_000, outdoor_temp_f=14.0)
    assert result.heat_btu_per_h == pytest.approx(HEAT_PUMP.compute_max_heat(14.0))
    assert result.unmet_load_btu_per_h == pytest.approx(300_000 - result.heat_btu_per_h)


def test_idle_power_is_corrected_like_the_rest():
    result = _install(field_factor=0.8).run_at_load(0.0, outdoor_temp_f=25.4)
    assert result.power_kw == pytest.approx(HEAT_PUMP.idle_power_kw / 0.8)
    assert result.cop == 0


@pytest.mark.parametrize("system_type", HeatPumpSystemType)
def test_better_percentile_uses_less_power(system_type):
    power_kw = [
        HeatPump(20_000, system_type, field_factor=compute_field_factor(system_type, percentile))
        .run_at_load(10_000, outdoor_temp_f=32.0)
        .power_kw
        for percentile in (25, 40, 50, 75)
    ]
    assert np.all(np.diff(power_kw) < 0)


@pytest.mark.parametrize("percentile", [24, 76])
def test_unsupported_percentile_is_rejected(percentile):
    with pytest.raises(ValueError):
        compute_field_factor(HeatPumpSystemType.DUCTED, percentile)


@pytest.mark.parametrize("system_type", HeatPumpSystemType)
def test_default_is_the_median_home(system_type):
    default, median = (
        HeatPump(20_000, system_type, field_factor=factor).run_at_load(10_000, outdoor_temp_f=10.0).power_kw
        for factor in (None, compute_field_factor(system_type))
    )
    assert default == median


def test_system_type_is_required():
    with pytest.raises(TypeError, match="system_type"):
        HeatPump(20_000)


def test_data_sheet_methods_give_laboratory_performance():
    home, tests = (
        _install(),
        {"outdoor_temp_f": [47, 17, 47], "heat_btu_per_h": [2e4, 1.6e4, 5e3], "cop": [3.4, 2.5, 4.6]},
    )
    assert home.compute_steady_cop(10_000, outdoor_temp_f=17) == HEAT_PUMP.compute_steady_cop(10_000, outdoor_temp_f=17)
    assert home.run_at_speed(0.5, outdoor_temp_f=17) == HEAT_PUMP.run_at_speed(0.5, outdoor_temp_f=17)
    # Calibrating at home or in the laboratory finds the same constants, and the result stays at home.
    calibrated = home.calibrate_to_tests(**tests)
    assert calibrated.constants == HEAT_PUMP.calibrate_to_tests(**tests).constants
    assert calibrated.system_type is HeatPumpSystemType.DUCTED


@pytest.mark.parametrize("system_type", [HeatPumpSystemType.DUCTLESS_MULTI_ZONE, HeatPumpSystemType.DUCTED])
def test_factors_match_the_field_data(comparison, system_type):
    _, summary = comparison
    factors = summary.loc[summary["system_type"] == system_type.value, "field_factor"]
    np.testing.assert_allclose(field_factors.FIELD_FACTORS[system_type], factors.quantile([0.25, 0.5, 0.75]), atol=0.01)


def test_single_zone_factors_match_the_field_data(comparison):
    _, summary = comparison
    is_single_zone = summary["system_type"] == HeatPumpSystemType.DUCTLESS_SINGLE_ZONE.value
    median = summary.loc[is_single_zone, "field_factor"].median()
    maine_cops = validate_installed.load_maine_unit_cops()
    expected = median * np.quantile(maine_cops, [0.25, 0.5, 0.75]) / np.median(maine_cops)
    np.testing.assert_allclose(
        field_factors.FIELD_FACTORS[HeatPumpSystemType.DUCTLESS_SINGLE_ZONE], expected, atol=0.01
    )


def test_temperature_factors_match_the_field_data(comparison):
    hours, _ = comparison
    effect = validate_installed.compute_temperature_effect(hours)
    np.testing.assert_allclose(field_factors.TEMPERATURE_FACTORS, effect["median"], atol=0.01)
    np.testing.assert_allclose(field_factors.FACTOR_TEMPS_F, effect["outdoor_temp_f"], atol=0.1)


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
