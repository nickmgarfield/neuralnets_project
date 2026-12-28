"""Tests of the comparison of heating systems."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from comparison import carbon, compare, installation, resilience
from comparison.demand import Demand, compute_demands, convert_typical_year
from comparison.systems import SYSTEMS
from model.building import Building
from studies import EXAMPLE_DIR

_LATITUDE, _LONGITUDE = 44.3, -69.8


def _make_typical_year():
    """Creates a weather file in the style of ResStock, in Eastern Standard Time, with half of the clear-sky sun."""
    hours = np.arange(8760)
    temp_c = 7 - 14 * np.cos(2 * np.pi * (hours / 8760 - 0.05)) - 4 * np.cos(2 * np.pi * (hours % 24 - 3) / 24)
    elevation = np.sin(np.radians(45)) * np.sin(np.radians(-23) * np.cos(2 * np.pi * hours / 8760)) + np.cos(
        np.radians(45)
    ) * -np.cos(2 * np.pi * (hours % 24 + 0.75) / 24)
    sun = np.clip(450 * elevation, 0, None)
    return pd.DataFrame(
        {
            "time": hours,
            "temp": temp_c,
            "humidity": 70.0,
            "wind": 3.0,
            "direction": 0,
            "ghi": sun,
            "dni": sun,
            "dhi": sun / 2,
        }
    )


@pytest.fixture(scope="module")
def cold_demand():
    """A steady need for heat that grows with the cold."""
    temps_f = np.linspace(-14, 70, 8760)
    return Demand(np.maximum(0, 60 - temps_f) * 500, temps_f)


def _run(key, demand, percentile=50):
    return next(system for system in SYSTEMS if system.key == key).run(demand, percentile)


def test_time_zone_is_found_from_the_sun():
    weather = convert_typical_year(_make_typical_year(), _LATITUDE, _LONGITUDE)
    assert weather.index[0].hour == 5
    assert 0 < weather["cloud"].mean() < 1


def test_each_system_delivers_the_heat(cold_demand):
    needed_kwh = cold_demand.total_btu / 3412
    baseboard = _run("baseboard", cold_demand).amounts["electricity_kwh"]
    assert baseboard == pytest.approx(needed_kwh, rel=0.001)
    assert 2 < baseboard / _run("ductless", cold_demand).amounts["electricity_kwh"] < 4
    assert 0.6 < cold_demand.total_btu / (_run("oil", cold_demand).amounts["oil_gallon"] * 138_500) < 0.85
    # Both boilers are the same but for the fuel.
    gas, propane = _run("gas", cold_demand).amounts["gas_therm"], _run("propane", cold_demand).amounts["propane_gallon"]
    assert gas * 100_000 == pytest.approx(propane * 91_452, rel=0.05)


def test_baseboards_help_heat_pumps_only_in_the_worst_cold(cold_demand):
    assert 0 < _run("ductless", cold_demand).backup_share < 0.1


def test_good_installation_uses_less(cold_demand):
    good, poor = (_run("ducted", cold_demand, percentile).amounts["electricity_kwh"] for percentile in (75, 25))
    assert good < poor


def test_place_without_winter_needs_almost_nothing():
    demand = Demand(np.zeros(8760), np.full(8760, 80.0))
    for system in SYSTEMS:
        assert sum(system.run(demand, 50).amounts.values()) == 0


def test_prices_say_where_they_come_from():
    maine, illinois = compare.load_prices("ME"), compare.load_prices("IL")
    assert set(maine.dollars) == set(compare.FUELS)
    assert maine.areas == {} and illinois.areas["oil_gallon"] == "Midwest"
    with pytest.raises(ValueError, match="no prices for PR"):
        compare.load_prices("PR")


def test_house_needs_heat_mostly_in_winter():
    building = Building.load(EXAMPLE_DIR / "house.toml")
    weather = convert_typical_year(_make_typical_year(), _LATITUDE, _LONGITUDE)
    (demand,) = compute_demands([building], weather, _LATITUDE, _LONGITUDE)
    by_month = demand.heat_btu_per_h[:8736].reshape(12, -1).sum(axis=1)
    assert by_month[0] == by_month.max() and by_month[6] < 0.05 * by_month[0]
    assert 40e6 < demand.total_btu < 160e6


def test_equipment_is_counted_for_its_price(cold_demand):
    ductless, ducted = _run("ductless", cold_demand), _run("ducted", cold_demand)
    assert ductless.quantity == ductless.pieces >= 2
    assert ducted.quantity == pytest.approx(ductless.refrigerant_tons, rel=0.4)
    assert _run("oil", cold_demand).refrigerant_tons == 0


def test_cold_night_power_ranks_the_systems(cold_demand):
    # Warm enough for a heat pump to run.
    demand = cold_demand._replace(outdoor_temp_f=cold_demand.outdoor_temp_f + 15)
    power = {system.key: system.run(demand, 50).cold_night_kw for system in SYSTEMS}
    assert power["wood"] == 0 and power["oil"] < 1
    assert power["oil"] < power["ductless"] < power["ducted"] < power["baseboard"]
    assert power["baseboard"] == pytest.approx(demand.design_heat_btu_per_h / 3412, rel=0.01)


@pytest.mark.parametrize("system", SYSTEMS, ids=lambda system: system.key)
def test_installation_is_a_range(system, cold_demand):
    use = system.run(cold_demand, 50)
    cost = installation.estimate(system.key, use.quantity, use.pieces, "VT")
    assert 0 < cost.low < cost.middle < cost.high < 60_000
    assert 10 <= cost.life_years <= 30


def test_maine_uses_its_own_price_for_ductless():
    maine, vermont = (installation.estimate("ductless", 2, 2, state) for state in ("ME", "VT"))
    assert maine.middle == maine.low == vermont.low == 10_000


def test_greenhouse_gas_of_fuels():
    factors = carbon.load_factors("23011", "ME")
    assert factors.region == "ISONE"
    assert factors.electricity_low <= factors.fuels["electricity_kwh"] <= factors.electricity_high
    per_million_btu = {
        "gas": factors.fuels["gas_therm"] / 0.1,
        "propane": factors.fuels["propane_gallon"] / 0.0915,
        "oil": factors.fuels["oil_gallon"] / 0.1385,
        "wood": factors.wood["chimney"] / 22,
    }
    assert list(per_million_btu) == sorted(per_million_btu, key=per_million_btu.get)
    # The standard for home energy ratings has 147 lb for gas, with an older estimate of the leaks.
    assert 147 < per_million_btu["gas"] < 170
    assert factors.wood["leftover"] < factors.wood["mixed"] < factors.wood["chimney"]


def test_every_state_has_grid_data_and_shocks():
    for state in compare.load_state_codes():
        factors, shocks = carbon.load_factors("", state), resilience.load_shocks(state)
        assert 0.1 < factors.fuels["electricity_kwh"] < 1.5
        assert sum(factors.sources.values()) == pytest.approx(1, abs=0.01)
        assert 0 <= resilience.compute_variety(factors.sources) < 1
        assert 0 < shocks.outage_hours <= shocks.worst_outage_hours
        assert set(shocks.rises) == set(compare.FUELS)
        assert all(0 < rise < 1 for rise in shocks.rises.values())


def test_stored_fuel_lasts_longer_in_a_small_house():
    small, large = (resilience.compute_stored_days({"oil_gallon": gallons}, 0.25) for gallons in (300, 1200))
    assert large == pytest.approx(24)
    assert small == 4 * large
    assert resilience.compute_stored_days({"electricity_kwh": 9000}, 0.25) == 0


def test_insulation_buys_time_in_an_outage():
    building = Building.load(EXAMPLE_DIR / "house.toml")
    weather = convert_typical_year(_make_typical_year(), _LATITUDE, _LONGITUDE)
    zones = tuple(
        dataclasses.replace(
            zone, walls=dataclasses.replace(zone.walls, cavity_r=30), attic=dataclasses.replace(zone.attic, insulation_r=60)
        )
        for zone in building.zones
    )  # fmt: skip
    tight = dataclasses.replace(building, zones=zones, air_changes_at_50_pa=1.0)
    before, after = (
        resilience.compute_hours_of_safety(house, weather, _LATITUDE, _LONGITUDE) for house in (building, tight)
    )
    assert 0 < before[50] < before[40] < 48
    assert after[50] > before[50]
