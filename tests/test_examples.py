"""Tests of the programs in examples/."""

import functools
import importlib.util
import pathlib
import runpy
import subprocess
import sys

import numpy as np
import pytest

from studies import load_table

_PATH = pathlib.Path(__file__).parents[1] / "examples" / "compare_heaters.py"
_EXAMPLE = runpy.run_path(str(_PATH))
_OUTAGE_PATH = _PATH.with_name("ride_out_outage.py")
_OUTAGE = runpy.run_path(str(_OUTAGE_PATH))
_REPLACEMENT_PATH = _PATH.with_name("replace_old_heaters.py")
_REPLACEMENT = runpy.run_path(str(_REPLACEMENT_PATH))
_BACKUP_PATH = _PATH.with_name("choose_backup_power.py")
_BACKUP = runpy.run_path(str(_BACKUP_PATH))
_RENOVATION_PATH = _PATH.with_name("renovate_old_house.py")
needs_simulator = pytest.mark.skipif(importlib.util.find_spec("ochre") is None, reason="needs OCHRE")


@functools.cache
def _load_renovation():
    return runpy.run_path(str(_RENOVATION_PATH))


def test_comparison_agrees_with_the_paper():
    # Table 2 of docs/emissions-model.md, in lb of equivalent CO2.
    published = {
        "Ductless heat pumps": 3_200, "Central heat pump": 4_300, "Natural gas boiler": 8_800, "Propane boiler": 10_200,
        "Electric baseboards": 10_300, "Oil boiler": 14_900, "Wood stove": 8_100,
    }  # fmt: skip
    bills = _EXAMPLE["compare_heaters"]()
    assert {name: emissions_lb for name, (_, emissions_lb) in bills.items()} == pytest.approx(published, rel=0.04)


def test_baseboards_pay_for_the_heat_and_heat_pumps_for_less():
    dollars = {name: cost for name, (cost, _) in _EXAMPLE["compare_heaters"]().items()}
    heat_btu = _EXAMPLE["HOURS"] @ _EXAMPLE["compute_load"]()
    assert dollars["Electric baseboards"] == pytest.approx(heat_btu / 3412 * 0.303, rel=0.001)
    assert 2 < dollars["Electric baseboards"] / dollars["Ductless heat pumps"] < 4


def test_hours_are_those_of_the_weather():
    temps_f, middles_f = load_table("augusta_weather.csv")["outdoor_temp_f"], _EXAMPLE["OUTDOOR_TEMPS_F"]
    edges_f = np.append(middles_f - 2.5, middles_f[-1] + 2.5)
    assert temps_f.min() > edges_f[0]
    np.testing.assert_array_equal(np.histogram(temps_f[temps_f < edges_f[-1]], edges_f)[0], _EXAMPLE["HOURS"])


def _run(path):
    """Runs a program and checks that examples/README.md shows what it prints."""
    output = subprocess.run([sys.executable, path], capture_output=True, text=True, check=True).stdout.splitlines()
    assert "\n".join(f"    {line}".rstrip() for line in output) in _PATH.with_name("README.md").read_text(
        encoding="utf-8"
    )
    return output


def test_program_prints_the_table_of_the_examples_page():
    output = _run(_PATH)
    dollars = [float(line.split("$")[1].split()[0].replace(",", "")) for line in output[3:]]
    assert dollars == sorted(dollars)


def test_outage_prints_the_table_of_the_examples_page():
    output = _run(_OUTAGE_PATH)
    assert [line.split("  ")[0] for line in output[-2:]] == ["Wood stove", "No heat"]


def test_outage_agrees_with_the_heaters():
    rows = _OUTAGE["ride_out_outage"]()
    draws_kw, room_temps_f, hours = (
        dict(zip(rows, values, strict=True)) for values in zip(*rows.values(), strict=True)
    )
    # Burners draw a few hundred W and keep the house warm for days. Heat from electricity empties the battery in hours.
    for name in ("Oil boiler", "Natural gas boiler", "Propane furnace"):
        assert draws_kw[name] < 0.6 and room_temps_f[name] == 68 and hours[name] > 48
    for name in ("Ductless heat pumps", "Central heat pump", "Electric baseboards"):
        assert draws_kw[name] > 3 and hours[name] < 6
    assert room_temps_f["Electric baseboards"] < room_temps_f["Central heat pump"] < 68
    # The battery gives the baseboards all it can, and they turn it into heat.
    loss_btu_per_h_per_f = _OUTAGE["DESIGN_LOAD_BTU_PER_H"] / (_OUTAGE["BALANCE_TEMP_F"] - _OUTAGE["DESIGN_TEMP_F"])
    assert room_temps_f["Electric baseboards"] == pytest.approx(
        _OUTAGE["OUTDOOR_TEMP_F"] + _OUTAGE["BATTERY_KW"] * 3412 / loss_btu_per_h_per_f, abs=0.1
    )
    assert hours["Electric baseboards"] == pytest.approx(_OUTAGE["BATTERY_KWH"] / _OUTAGE["BATTERY_KW"], rel=0.001)
    assert room_temps_f["No heat"] == _OUTAGE["OUTDOOR_TEMP_F"] < room_temps_f["Wood stove"] < 68


@needs_simulator
def test_renovation_prints_the_tables_of_the_examples_page():
    output = _run(_RENOVATION_PATH)
    assert output[3].startswith("As built") and output[-1].startswith("Low-e storm windows")


@needs_simulator
def test_each_renovation_lowers_its_own_part_of_the_loss():
    example = _load_renovation()
    parts, steps = example["PARTS"], example["STEPS"]
    by_step = np.array([by_zone.sum(axis=0) for by_zone in example["renovate_old_house"]().values()])
    assert np.all(np.diff(by_step.sum(axis=1)) < 0)
    for step, part in enumerate(("walls", "ceilings", "walls", "foundation"), start=1):
        saved = by_step[step - 1] - by_step[step]
        assert saved[parts.index(part)] > 0.8 * saved.sum(), steps[step]
    # Insulation leaves the leaks alone, and a wall that has cellulose gains little from better insulation.
    assert np.ptp(by_step[:, parts.index("air_leakage")]) == 0
    saved = -np.diff(by_step.sum(axis=1))
    assert saved[2] < 0.02 * saved[0]


@needs_simulator
def test_renovated_house_is_the_one_described():
    example = _load_renovation()
    as_built, today = example["create_house"](0), example["create_house"]()
    assert [zone.name for zone in today.zones][:2] == ["Southwest rooms", "Southeast rooms"]
    assert sum(zone.floor_area_ft2 for zone in today.zones) == 2 * 28 * 32 + 16 * 22
    # The outdoor walls of the rooms are those of the house: its perimeter, less where the ell meets it downstairs.
    main = today.zones[:4]
    assert sum(zone.exposed_perimeter_ft for zone in main) == 2 * (28 + 32) - 16
    assert sum(zone.exposed_perimeter_ft for zone in today.zones[4:]) == 2 * 22 + 16
    # Each south room has the cellulose wall first, and then its part of the south wall on each floor.
    south_ft2 = sum(wall.area_share * zone.gross_wall_area_ft2 for zone in main for wall in zone.walls[1:])
    assert south_ft2 == pytest.approx(32 * main[0].height_ft)
    assert all(wall.section.cavity_r == 0 for zone in as_built.zones for wall in zone.walls)
    assert today.list_unknowns() == [] and today == type(today).from_dict(today.to_dict())
    assert example["compute_yearly_cost"](20_000.0) < example["compute_yearly_cost"](40_000.0)
    # Fourteen windows in the main house and three in the ell, which also has the door.
    windows = [item for zone in today.zones for item in zone.openings if item.kind.value == "window"]
    assert sum(item.count for item in windows) == 17
    assert sum(item.count for item in windows if item.side.value == "east") == 6
    assert [item.kind.value for item in today.zones[4].openings] == ["door"]
    assert today.zones[0].foundation.above_ground_wall_r == 13 and as_built.zones[0].foundation.above_ground_wall_r == 0


@needs_simulator
def test_next_renovations_save_where_they_should():
    example = _load_renovation()
    parts = example["PARTS"]
    today = example["compute_losses"](example["create_house"]()).sum(axis=0)
    saved = {
        name: today - example["compute_losses"](house).sum(axis=0)
        for name, (_, house) in example["list_options"]().items()
    }
    costs = {name: cost for name, (cost, _) in example["list_options"]().items()}
    assert all(cost > 0 for cost in costs.values()) and all(by_part.sum() > 0 for by_part in saved.values())
    for start, part in (("Basement", "foundation"), ("Attic,", "ceilings"), ("Attic air", "air_leakage")):
        for name, by_part in saved.items():
            if name.startswith(start):
                assert by_part[parts.index(part)] > 0.8 * by_part.sum(), name
    for name in ("Storm windows", "Low-e storm windows"):
        # Less conduction saves most of it, and less air leakage the rest.
        conduction, leakage = (saved[name][parts.index(part)] for part in ("openings", "air_leakage"))
        assert conduction > leakage > 0.2 * conduction and conduction + leakage == pytest.approx(
            saved[name].sum(), rel=0.01
        )
    assert saved["Low-e storm windows"].sum() > saved["Storm windows"].sum()
    # Thicker batts save more and cost more. The four attic materials save about the same.
    thin, thick = (saved[f'Basement ceiling, {size}" mineral wool'].sum() for size in ("5.5", "7.25"))
    assert thin < thick < 1.3 * thin
    attic = [by_part.sum() for name, by_part in saved.items() if name.startswith("Attic,")]
    assert len(attic) == 4 and max(attic) < 1.1 * min(attic)
    assert costs['Attic, add 9" cellulose'] < costs['Attic, add 7.25" mineral wool']


@needs_simulator
def test_storm_windows_reduce_conduction_and_air_leakage():
    example = _load_renovation()
    single, storm, low_e = example["compare_windows"]().values()
    # Conduction follows the U-factors, and air leakage falls by the measured 46%.
    assert storm[0] / single[0] == pytest.approx(0.55 / 0.78, abs=0.06)
    assert low_e[0] < storm[0]
    assert storm[1] / single[1] == pytest.approx(0.54, abs=0.02) and low_e[1] == pytest.approx(storm[1])
    savings = example["compare_options"]()
    assert savings["Storm windows"][0] == pytest.approx(sum(single) - sum(storm), rel=0.05)


def test_figures_of_the_examples_are_there():
    figures = {path.name for path in (_PATH.parent / "figures").glob("*.png")}
    assert figures == {
        "compare_heaters.png", "ride_out_outage.png", "renovate_history.png", "renovate_next.png",
        "backup_cost.png", "backup_outages.png", "backup_temps.png",
        "renovate_windows.png", "replace_cost.png", "replace_emissions.png", "replace_expected.png",
    }  # fmt: skip


def test_replacement_prints_the_table_of_the_examples_page():
    output = _run(_REPLACEMENT_PATH)
    assert output[0] == "Energy use per year:" and output[-1].startswith("Savings by 2035")


def test_every_set_of_heaters_gives_the_same_heat():
    load, hours = _REPLACEMENT["compute_load"](), _REPLACEMENT["HOURS"]
    heat_btu = hours @ load
    assert load[_REPLACEMENT["OUTDOOR_TEMPS_F"] == 2.5] == pytest.approx(49_800 * 57.5 / 63)
    new, old, boiler = _REPLACEMENT["compute_yearly_use"]().values()
    electricity, kerosene, propane, wood = (
        _REPLACEMENT["EnergySource"][name] for name in ("ELECTRICITY", "KEROSENE", "PROPANE", "WOOD")
    )
    # Kerosene at 87% less the loss of installation, and space heaters that turn all electricity into heat.
    share = _REPLACEMENT["SPACE_HEATER_SHARE"]
    assert old[kerosene] * 135_000 * 0.83 == pytest.approx((1 - share) * heat_btu, rel=0.03)
    assert old[electricity] * 3412 > share * heat_btu
    # A condensing boiler returns 80% to 97% of the heat in its propane.
    assert 0.8 < heat_btu / (boiler[propane] * 91_452) < 0.97
    # The stove gives about 60% of the heat in its wood, and the heat pumps deliver the rest at a COP of 2 to 4.
    stove_btu = 0.63 * new[wood] * 22e6
    assert new[wood] == 2 and 2 < (heat_btu - stove_btu) / (new[electricity] * 3412) < 4


def test_prices_are_those_of_each_winter_and_then_rise():
    prices, electricity = _REPLACEMENT["list_prices"](), _REPLACEMENT["EnergySource"]["ELECTRICITY"]
    assert list(prices[electricity][:6]) == list(_REPLACEMENT["ELECTRICITY_PRICES"][1:])
    assert prices[electricity][6:] == pytest.approx(0.294 * 1.02 ** np.arange(1, 10))
    expected = _REPLACEMENT["list_prices"](2020)
    assert expected[electricity] == pytest.approx(0.173 * 1.02 ** np.arange(1, 16))
    kerosene = _REPLACEMENT["EnergySource"]["KEROSENE"]
    assert prices[kerosene][0] == pytest.approx(2.18 + 0.80)
    with pytest.raises(ValueError, match="last_known_winter"):
        _REPLACEMENT["list_prices"](2019)


def test_new_heaters_cost_more_at_first_and_emit_less_always():
    totals = _REPLACEMENT["replace_old_heaters"]()
    new, old, boiler = (totals[name] for name in _REPLACEMENT["INSTALL_COSTS"])
    assert old[0][0] < boiler[0][0] < new[0][0]
    assert new[0][-1] < old[0][-1] < boiler[0][-1]
    assert np.all(new[1] < 0.5 * boiler[1]) and np.all(boiler[1] < old[1])
    assert all(np.all(np.diff(dollars) > 0) for dollars, _ in totals.values())
    # Prices rose faster than 2% a year, so everything cost more than expected.
    expected = _REPLACEMENT["replace_old_heaters"](2020)
    assert all(totals[name][0][5] > expected[name][0][5] for name in totals)
    use = _REPLACEMENT["compute_yearly_use"]()
    for name, (_, emissions_lb) in totals.items():
        assert emissions_lb[-1] == pytest.approx(15 * _REPLACEMENT["compute_yearly_emissions"](use[name]))


def test_backup_prints_the_table_of_the_examples_page():
    output = _run(_BACKUP_PATH)
    assert output[0].startswith("Outages per Central Maine Power customer") and output[-1].startswith(
        "Standby generator"
    )


def test_only_the_stove_heats_without_a_generator():
    held = _BACKUP["compute_held_temps"]()
    outdoors, loss = _BACKUP["OUTAGE_TEMP_F"], _BACKUP["HEAT_LOSS_BTU_PER_H_PER_F"]
    none = {name: by_backup["No generator"] for name, by_backup in held.items()}
    assert none["Kerosene heaters"] == none["Propane boiler"] == outdoors
    assert none["Heat pumps and wood stove"] == pytest.approx(outdoors + _BACKUP["STOVE_HEAT_BTU_PER_H"] / loss)
    for by_backup in held.values():
        assert by_backup["No generator"] <= by_backup["Portable generator"] <= by_backup["Standby generator"] == 68


def test_portable_generator_covers_what_the_heaters_draw():
    load = _BACKUP["HEAT_LOSS_BTU_PER_H_PER_F"] * (68 - _BACKUP["OUTAGE_TEMP_F"])
    power_kw = _BACKUP["BACKUPS"]["Portable generator"][0] - _BACKUP["OTHER_POWER_KW"]
    for name, (heater, stove_btu_per_h) in _BACKUP["HEATERS"].items():
        draw_kw = heater.compute_running_power(load - stove_btu_per_h, outdoor_temp_f=_BACKUP["OUTAGE_TEMP_F"])
        assert draw_kw < power_kw, name


def test_outage_hours_are_the_reported_ones_and_then_their_average():
    hours = _BACKUP["list_outage_hours"]()
    assert len(hours) == 16 and hours[:6] == pytest.approx(_BACKUP["OUTAGE_MINUTES"][-6:] / 60)
    assert hours[6:] == pytest.approx(_BACKUP["OUTAGE_MINUTES"].mean() / 60)
    assert len(_BACKUP["OUTAGE_YEARS"]) == len(_BACKUP["OUTAGE_MINUTES"]) == len(_BACKUP["OUTAGE_COUNTS"])


def test_backup_costs_add_up():
    spent, hours = _BACKUP["choose_backup_power"](), _BACKUP["list_outage_hours"]()
    assert np.all(spent["No generator"] == 0)
    _, install, yearly, fuel_per_h = _BACKUP["BACKUPS"]["Standby generator"]
    assert spent["Standby generator"][-1] == pytest.approx(install + 16 * yearly + fuel_per_h * hours.sum())
    assert np.all(spent["Portable generator"] < spent["Standby generator"])
