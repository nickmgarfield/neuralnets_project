"""Tests of the greenhouse gases from heating."""

import numpy as np
import pytest

import birches
from birches import EnergySource, WoodCarbon, compute_emissions, emissions


@pytest.mark.parametrize(
    ("source", "kg_per_mmbtu"),
    [
        (EnergySource.OIL, 74.4),
        (EnergySource.KEROSENE, 75.6),
        (EnergySource.PROPANE, 63.3),
        (EnergySource.NATURAL_GAS, 53.2),
    ],
)
def test_fossil_fuels_match_their_emission_factors(source, kg_per_mmbtu):
    assert compute_emissions(source, 1e6) == pytest.approx(2.2046 * kg_per_mmbtu, rel=0.001)


@pytest.mark.parametrize(
    ("wood_carbon", "kg_per_mmbtu"), [(WoodCarbon.NEUTRAL, 9.0), (WoodCarbon.REGROWTH, 37.1), (WoodCarbon.STACK, 102.8)]
)
def test_wood_depends_on_how_its_carbon_is_counted(wood_carbon, kg_per_mmbtu):
    assert compute_emissions(EnergySource.WOOD, 1e6, wood_carbon=wood_carbon) == pytest.approx(
        2.2046 * kg_per_mmbtu, rel=0.002
    )


def test_wood_carbon_does_not_affect_oil():
    amounts = {compute_emissions(EnergySource.OIL, 1e6, wood_carbon=choice).item() for choice in WoodCarbon}
    assert len(amounts) == 1


def test_wood_from_slower_forests_warms_more():
    amounts = [compute_emissions(EnergySource.WOOD, 1e6, regrowth_years=years) for years in (1, 35, 70, 100)]
    assert np.all(np.diff(amounts) > 0)


@pytest.mark.parametrize("regrowth_years", [0, 101, float("nan")])
def test_unsupported_regrowth_is_rejected(regrowth_years):
    with pytest.raises(ValueError):
        compute_emissions(EnergySource.WOOD, 1e6, regrowth_years=regrowth_years)


def test_electricity_depends_on_the_grid():
    assert compute_emissions(EnergySource.ELECTRICITY, 0.0, 1000) == pytest.approx(565)
    marginal = emissions.NEW_ENGLAND_MARGINAL_GRID_LB_PER_KWH
    assert compute_emissions(EnergySource.ELECTRICITY, 0.0, 1000, grid_lb_per_kwh=marginal) == pytest.approx(928)
    with pytest.raises(ValueError):
        compute_emissions(EnergySource.ELECTRICITY, 1.0, 1000)


def test_heaters_give_hourly_emissions():
    load, outdoor = np.full(3, 20_000.0), np.array([10.0, 30.0, 50.0])
    boiler, pump = birches.OilBoiler(100_000), birches.HeatPump(40_000, system_type=None)
    oil, electric = boiler.run_at_load(load, outdoor_temp_f=outdoor), pump.run_at_load(load, outdoor_temp_f=outdoor)
    boiler_lb = compute_emissions(boiler.energy_source, oil.fuel_btu_per_h, oil.power_kw)
    pump_lb = compute_emissions(pump.energy_source, electric.fuel_btu_per_h, electric.power_kw)
    assert boiler_lb.shape == (3,)
    assert np.all(boiler_lb > 2 * pump_lb)
