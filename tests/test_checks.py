"""Tests that impossible values are refused, instead of giving a believable result."""

import re

import numpy as np
import pytest

from birches import (
    CalibrationWarning,
    CondensingBoiler,
    DuctSystem,
    ElectricHeater,
    EnergySource,
    Furnace,
    HeaterGroup,
    HeaterOnBackup,
    HeatPump,
    HeatPumpSystemType,
    OilBoiler,
    StoveType,
    WoodStove,
    compute_emissions,
)
from birches.common import checks, records
from birches.fuel import OIL, Fuel, GasComposition
from birches.house import (
    AtticConstruction,
    Building,
    FoundationConstruction,
    FoundationType,
    Opening,
    OpeningType,
    RatedWindow,
    SinglePane,
    UnlistedWindows,
    Wall,
    WallSection,
    Zone,
)

HEAT_PUMP = HeatPump(20_000, system_type=None)
NAN = float("nan")
RATINGS = {"outdoor_temp_f": [47, 17, 47], "heat_btu_per_h": [20_000, 16_000, 5_000], "cop": [3.4, 2.5, 4.6]}
BURN_RUNS = {
    "dry_burn_rates_lb_per_h": [2.0, 4.0, 8.0],
    "air_fuel_ratios": [15.0, 12.0, 10.0],
    "combustion_efficiencies": [0.93, 0.95, 0.96],
}


@pytest.mark.parametrize(
    ("create", "arguments"),
    [
        (HeatPump, {"system_type": None, "nominal_heat_btu_per_h": NAN}),
        (HeatPump, {"system_type": None, "nominal_heat_btu_per_h": np.inf}),
        (HeatPump, {"system_type": None, "nominal_heat_btu_per_h": 20_000, "idle_power_kw": -0.1}),
        (
            HeatPump,
            {"system_type": None, "nominal_heat_btu_per_h": 20_000, "top_speed_temps_f": (), "top_speed_fractions": ()},
        ),
        (
            HeatPump,
            {
                "system_type": None,
                "nominal_heat_btu_per_h": 20_000,
                "constants": HEAT_PUMP.constants._replace(work_factor=-1),
            },
        ),
        (HeatPump, {"nominal_heat_btu_per_h": 20_000, "system_type": HeatPumpSystemType.DUCTED, "field_factor": 0}),
        (HeatPump, {"nominal_heat_btu_per_h": 20_000, "system_type": None, "field_factor": 0.8}),
        (HeatPump, {"nominal_heat_btu_per_h": 20_000, "system_type": "ducted"}),
        (HeaterGroup, {"unit": HEAT_PUMP, "count": NAN}),
        (ElectricHeater, {"max_heat_btu_per_h": -5}),
        (HeaterOnBackup, {"heater": HEAT_PUMP, "max_power_kw": -1}),
        (HeaterOnBackup, {"heater": HEAT_PUMP, "max_power_kw": NAN}),
        (OilBoiler, {"nominal_heat_btu_per_h": NAN}),
        (OilBoiler, {"nominal_heat_btu_per_h": 100_000, "water_temp_f": 900}),
        (OilBoiler, {"nominal_heat_btu_per_h": 100_000, "burner_power_kw": -1}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": -5}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "oxygen_fraction": 0.5}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "jacket_loss": 3}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "jacket_loss": 0.99}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "idle_loss_fraction": 1}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "return_water_temp_f": 400}),
        (Furnace, {"nominal_heat_btu_per_h": 60_000, "rated_efficiency": 95}),
        (Furnace, {"nominal_heat_btu_per_h": 60_000, "rated_efficiency": 0.95, "fan_power_kw_per_cfm": -1}),
        (
            WoodStove,
            dict(zip(("flue_leak_lb_per_h", "flue_gas_lb_per_lb"), (-1, -2), strict=True))
            | {"clean_chemical_loss": 3, "smolder_chemical_loss": 4, "field_factor": 1},
        ),
        (
            WoodStove,
            {
                "flue_leak_lb_per_h": 5,
                "flue_gas_lb_per_lb": 9,
                "clean_chemical_loss": 0.6,
                "smolder_chemical_loss": 0.6,
                "field_factor": 1,
            },
        ),
        (WoodStove.from_type, {"stove_type": StoveType.NONCATALYTIC, "field_factor": 0}),
        (DuctSystem, {"supply_area_ft2": 100, "return_area_ft2": 50, "bare_duct_r": 0}),
        (DuctSystem, {"supply_area_ft2": 100, "return_area_ft2": 50, "insulation_effectiveness": 2}),
        (DuctSystem.from_house, {"floor_area_ft2": -1600}),
        (Fuel, {"source": EnergySource.OIL, "unit": "gallon", "btu_per_unit": -1}),
        (GasComposition, {"carbon": -3, "hydrogen": 8, "heating_value_btu_per_lb_mol": 954_100}),
        (CondensingBoiler, {"nominal_heat_btu_per_h": 60_000, "fuel": OIL}),
        (Zone, {"name": "a", "width_ft": -10, "length_ft": 5}),
        (Zone, {"name": "a", "width_ft": 20, "length_ft": 30, "shared_wall_ft": 101}),
        (Zone, {"name": "a", "stories": 0}),
        (Zone, {"name": "a", "glazing": 0.3}),
        (WallSection, {"cavity_r": -13}),
        (WallSection, {"stud_depth_in": 0}),
        (Wall, {"area_share": 0}),
        (Wall, {"area_share": 1.2}),
        (Zone, {"name": "house", "walls": (Wall(area_share=0.6), Wall(area_share=0.6))}),
        (Zone, {"name": "house", "walls": ()}),
        (RatedWindow, {"rated_u_factor": -0.3}),
        (RatedWindow, {"rated_u_factor": 0.3, "rated_solar_heat_gain": 1.3}),
        (RatedWindow, {"rated_u_factor": 0.3, "rated_air_leakage_cfm_per_ft2": -1}),
        (SinglePane, {"storm": True}),
        (AtticConstruction, {"insulation_r": NAN}),
        (FoundationConstruction, {"kind": FoundationType.SLAB, "depth_ft": -2}),
        (Opening, {"kind": OpeningType.WINDOW, "width_ft": -3, "height_ft": 4}),
        (Opening, {"kind": OpeningType.WINDOW, "width_ft": 3, "height_ft": 4, "count": 0}),
        (UnlistedWindows, {"window_share": 12}),
        (Building, {"zones": (), "sealed_leak_share": 1.5}),
        (Building, {"zones": (), "air_changes_at_50_pa": -1}),
        (Building, {"zones": (), "year_built": 19}),
    ],
)
def test_impossible_equipment_and_buildings_are_rejected(create, arguments):
    with pytest.raises(ValueError):
        create(**arguments)


def test_impossible_values_in_a_file_name_their_place():
    with pytest.raises(ValueError, match="house: sealed_leak_share must be between 0 and 1, but is 1.5"):
        records.from_dict(Building, {"zones": [], "sealed_leak_share": 1.5}, "house")


def test_error_names_the_value():
    with pytest.raises(ValueError, match=re.escape("jacket_loss must be between 0 and 1, but is 3.")):
        CondensingBoiler(60_000, jacket_loss=3)


def test_unknown_values_are_allowed():
    checks.check_positive(width_ft=None)
    assert Zone("a").width_ft is None


@pytest.mark.parametrize("speed", [0, -1, 100])
def test_speed_out_of_range_is_rejected(speed):
    with pytest.raises(ValueError, match="speed"):
        HEAT_PUMP.run_at_speed(speed, outdoor_temp_f=47)


def test_missing_speed_gives_a_missing_result():
    result = HEAT_PUMP.run_at_speed([NAN, 1.0, 1.0], outdoor_temp_f=[47, NAN, 47])
    assert np.isnan(result.heat_btu_per_h).tolist() == np.isnan(result.power_kw).tolist() == [True, True, False]
    assert np.isnan(HEAT_PUMP.compute_max_heat(NAN))


def test_max_heat_stops_at_the_limit_of_the_model():
    heat_pump = HEAT_PUMP.calibrate_max_heat(outdoor_temp_f=[47], max_heat_btu_per_h=[58_000])
    assert heat_pump.compute_max_heat([47, 70]) == pytest.approx([58_000, 60_000], rel=1e-4)


def test_impossible_amounts_have_no_emissions():
    with pytest.raises(ValueError, match="negative"):
        compute_emissions(EnergySource.OIL, -1.0, 0.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cop": [34, 25, 46]}, "percentage"),
        ({"cop": [3.4, NAN, 4.6]}, "cop"),
        ({"heat_btu_per_h": [20_000, 160_000, 5_000]}, "3 times the nominal heat"),
        ({"speed": [1.0, -1.0, 0.2]}, "speed"),
        ({"max_heat_btu_per_h": [20_000]}, "together"),
        ({"max_heat_outdoor_temp_f": [5, 5], "max_heat_btu_per_h": [14_000, 13_000]}, "repeat a temperature"),
        ({"max_heat_outdoor_temp_f": [5], "max_heat_btu_per_h": [0]}, "positive"),
    ],
)
def test_impossible_heat_pump_tests_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        HEAT_PUMP.calibrate_to_tests(**RATINGS | change)


@pytest.mark.parametrize("cop", [[0.34, 0.25, 0.46], [3.4, 8.5, 4.6]], ids=["wrong unit", "typing error"])
def test_poor_heat_pump_fit_is_reported(cop):
    with pytest.warns(CalibrationWarning, match="misses the tests"):
        HEAT_PUMP.calibrate_to_tests(**RATINGS | {"cop": cop})


def test_better_than_ideal_heat_pump_is_reported():
    with pytest.warns(CalibrationWarning, match="ideal"):
        HEAT_PUMP.calibrate_to_tests(**RATINGS | {"cop": [9, 8, 9]})


@pytest.mark.filterwarnings("error")
def test_one_call_calibrates_constants_and_max_heat():
    max_heat = {"outdoor_temp_f": [47, 17, 5], "max_heat_btu_per_h": [20_000, 16_000, 14_000]}
    in_two_steps = HEAT_PUMP.calibrate_to_tests(**RATINGS).calibrate_max_heat(**max_heat)
    at_once = HEAT_PUMP.calibrate_to_tests(
        **RATINGS, max_heat_outdoor_temp_f=[5, 47, 17], max_heat_btu_per_h=[14_000, 20_000, 16_000]
    )
    assert at_once == in_two_steps
    assert np.all(np.abs(at_once.compute_test_errors(**RATINGS)) < 0.02)


def test_wrong_order_of_calibrations_is_reported():
    with pytest.warns(CalibrationWarning, match="before its constants"):
        HEAT_PUMP.calibrate_max_heat(outdoor_temp_f=[47, 5], max_heat_btu_per_h=[20_000, 14_000]).calibrate_to_tests(
            **RATINGS
        )


@pytest.mark.parametrize(
    ("heat_btu_per_h", "fuel_btu_per_h", "message"),
    [
        ([0, 130_000], [1_500, 155_000], "nominal heat"),
        ([0, 90_000], [1_500, 80_000], "more heat than its fuel"),
        ([90_000, 91_000], [110_000, 111_000], "different heat outputs"),
        ([0, NAN], [1_500, 110_000], "heat_btu_per_h"),
        ([0, 90_000], [0, 110_000], "fuel_btu_per_h"),
    ],
)
def test_unsuitable_boiler_tests_are_rejected(heat_btu_per_h, fuel_btu_per_h, message):
    with pytest.raises(ValueError, match=message):
        OilBoiler(100_000).calibrate_to_tests(heat_btu_per_h=heat_btu_per_h, fuel_btu_per_h=fuel_btu_per_h)


@pytest.mark.parametrize(
    "start",
    [OilBoiler(100_000, idle_loss_fraction=0), OilBoiler(100_000, hot_water_load_btu_per_h=2_000)],
    ids=["without idle loss", "with hot water"],
)
def test_boiler_calibration_does_not_depend_on_the_start(start):
    true = OilBoiler(105_000, steady_efficiency=0.8, idle_loss_fraction=0.01)
    heat_btu_per_h = [0, 30_000, 105_000]  # The burner gives 5% more than its nominal heat.
    fitted = start.calibrate_to_tests(
        heat_btu_per_h=heat_btu_per_h, fuel_btu_per_h=true.run_at_load(heat_btu_per_h).fuel_btu_per_h
    )
    assert fitted.steady_efficiency == pytest.approx(0.8, abs=2e-3)
    assert fitted.hot_water_load_btu_per_h == start.hot_water_load_btu_per_h


def test_poor_boiler_fit_is_reported():
    with pytest.warns(CalibrationWarning, match="test 2"):
        OilBoiler(100_000).calibrate_to_tests(
            heat_btu_per_h=[0, 20_000, 60_000, 100_000], fuel_btu_per_h=[1_500, 260_000, 75_000, 125_000]
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"combustion_efficiencies": [90, 91, 92]}, "fractions"),
        ({"dry_burn_rates_lb_per_h": [4.0, 4.0, 4.0]}, "different burn rates"),
        ({"dry_burn_rates_lb_per_h": [0.0, 4.0, 8.0]}, "positive"),
        ({"air_fuel_ratios": [15.0, 12.0]}, "Each run"),
    ],
)
def test_unsuitable_stove_runs_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        WoodStove.from_certification(**BURN_RUNS | change)


def test_stove_never_gets_a_negative_leak():
    # A straight line through these runs would fall below zero at low burn rates.
    stove = WoodStove.from_certification(**BURN_RUNS | {"air_fuel_ratios": [8.0, 12.0, 16.0]})
    assert stove.flue_leak_lb_per_h == 0
    assert np.isfinite(stove.run_at_burn_rate([0.2, 1.0, 8.0]).efficiency).all()


def test_unfinished_fit_is_reported():
    class Unfinished:
        success = False
        message = "The maximum number of function evaluations is exceeded."

    with pytest.raises(RuntimeError, match="maximum number"):
        checks.check_convergence(Unfinished)
