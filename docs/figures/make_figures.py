"""Draws the figures of the papers in docs/.

Usage: python -m docs.figures.make_figures [path/to/neep.xlsx]

Run `python -m studies.validate_heat_pump` first. The brand figure is only drawn if the NEEP
spreadsheet is given; see studies/makers.py for where to get it.
"""

import dataclasses
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from birches import stove
from birches.boiler import BoilerControl, CondensingBoiler, OilBoiler
from birches.common.units import AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM
from birches.fuel import NATURAL_GAS, PROPANE
from birches.furnace import DuctLocation, DuctSystem
from birches.heat_pump import HeatPump, HeatPumpSystemType, refrigerant
from birches.house import Building, Site, UnlistedWindows, ZoneSimulation
from birches.house.building import TYPICAL_ZONE
from birches.stove import StoveType, WoodStove
from studies import (
    calibrate_heat_pump,
    fit_refrigerant,
    makers,
    validate_boiler,
    validate_ducts,
    validate_heat_pump,
    validate_house,
    validate_installed,
    validate_stove,
)

_FIGURES_DIR = pathlib.Path(__file__).parent

_BLUE = "#257de0"
_ORANGE = "#f47230"
_AQUA = "#00b894"
_DARK_GRAY = "#191919"
_GRAY = "#666666"
_LIGHT_GRAY = "#e4e4e4"

_STYLE = {
    "font.size": 10,
    "text.color": _DARK_GRAY,
    "axes.labelcolor": _GRAY,
    "xtick.color": _GRAY,
    "ytick.color": _GRAY,
    "axes.edgecolor": _LIGHT_GRAY,
    "axes.grid": True,
    "grid.color": _LIGHT_GRAY,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "lines.linewidth": 2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
}
_DOT_STYLE = {"s": 42, "edgecolor": "white", "linewidth": 1}
_REFERENCE_LINE_STYLE = {"color": _GRAY, "linewidth": 1.5, "linestyle": (0, (6, 4))}


def _save(figure, name: str) -> None:
    figure.savefig(_FIGURES_DIR / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _infer_flow_per_revolution(tests: pd.DataFrame, heat_pump: HeatPump) -> pd.DataFrame:
    """Infers the refrigerant pumped per revolution from measured heat and power.

    Args:
        tests: Tests of one unit at known compressor speeds.
        heat_pump: The calibrated unit, which supplies the coil temperatures.

    Returns:
        The pressure ratio in each test, and the volume pumped per revolution
        relative to its median at low pressure ratios.
    """
    constants = heat_pump.constants
    heat_fraction = tests["heat_btu_per_h"] / heat_pump.nominal_heat_btu_per_h
    compressor_work = heat_fraction / tests["cop"] - constants.standby_power
    outdoor_heat = heat_fraction - compressor_work

    air_capacity_rate = AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM * tests["airflow_scfm"] / heat_pump.nominal_heat_btu_per_h
    conductance = constants.indoor_coil_conductance * np.sqrt(tests["airflow_fraction"])
    effectiveness = 1 - np.exp(-conductance / air_capacity_rate)
    condensing_temp_f = tests["indoor_temp_f"] + heat_fraction / (effectiveness * air_capacity_rate)
    evaporating_temp_f = tests["outdoor_temp_f"] - outdoor_heat / constants.outdoor_coil_conductance

    evaporating_pressure = pd.Series(refrigerant.compute_saturation_pressure(evaporating_temp_f), index=tests.index)
    pressure_ratio = refrigerant.compute_saturation_pressure(condensing_temp_f) / evaporating_pressure
    suction_density = fit_refrigerant.compute_exact_density(
        evaporating_temp_f + refrigerant.SUPERHEAT_F, evaporating_pressure
    )
    refrigerant_flow = outdoor_heat / (
        refrigerant.compute_suction_enthalpy(evaporating_temp_f)
        - refrigerant.compute_liquid_enthalpy(condensing_temp_f)
    )
    volume_per_revolution = refrigerant_flow / suction_density / tests["speed_hz"]
    typical_volume = volume_per_revolution[pressure_ratio < 5].median()
    return pd.DataFrame({"pressure_ratio": pressure_ratio, "relative_flow": volume_per_revolution / typical_volume})


def draw_flow_per_revolution() -> None:
    """Draws how the flow per compressor revolution falls with pressure ratio."""
    tests = calibrate_heat_pump.load_lab_tests()
    heat_pumps = calibrate_heat_pump.calibrate_population(tests).heat_pumps
    flow_by_unit = {
        unit: _infer_flow_per_revolution(unit_tests, heat_pumps[unit])
        for unit, unit_tests in tests[tests["speed_hz"].notna()].groupby("unit")
    }
    carrier = flow_by_unit.pop("Carrier")
    others = pd.concat(flow_by_unit.values())

    figure, axes = plt.subplots(figsize=(7, 4))
    for flow, color, label in ((others, _BLUE, "Nine other configurations"), (carrier, _ORANGE, "Carrier 25VNA0")):
        axes.scatter(flow["pressure_ratio"], flow["relative_flow"], color=color, label=label, **_DOT_STYLE)
    axes.set(
        xlabel="Pressure ratio across the compressor",
        ylabel="Flow per revolution, 1 = unit's\nmedian below a ratio of 5",
        ylim=(0, 1.6),
    )
    axes.legend(loc="upper right")
    _save(figure, "flow.png")


def draw_heat_predictions(results: pd.DataFrame) -> None:
    """Draws predicted against measured heat output.

    Args:
        results (pd.DataFrame): Predictions for the tests at known speed.
    """
    results = results[results["calibrated_heat"].notna()]
    measured_btu_per_h = results["heat_btu_per_h"]
    predicted_btu_per_h = measured_btu_per_h * np.exp(results["calibrated_heat"])
    limits = (0, 60_000)
    ticks = range(0, 60_001, 20_000)

    figure, axes = plt.subplots(figsize=(5, 4.6))
    axes.plot(limits, limits, **_REFERENCE_LINE_STYLE)
    axes.scatter(measured_btu_per_h, predicted_btu_per_h, color=_BLUE, **_DOT_STYLE)
    axes.set(
        xlabel="Measured heat, Btu/h",
        ylabel="Predicted heat, Btu/h",
        xlim=limits,
        ylim=limits,
        xticks=ticks,
        yticks=ticks,
        aspect="equal",
    )
    axes.xaxis.set_major_formatter("{x:,.0f}")
    axes.yaxis.set_major_formatter("{x:,.0f}")
    _save(figure, "heat.png")


def draw_error_by_unit(results: pd.DataFrame) -> None:
    """Draws the mean COP error of each calibrated unit.

    Args:
        results (pd.DataFrame): Predictions for all tests.
    """
    errors_by_unit = results["calibrated_cop"].abs().groupby(results["unit"])
    mean_errors = 100 * errors_by_unit.mean().sort_values(ascending=False)
    test_counts = errors_by_unit.size()
    labels = [f"{unit} ({test_counts[unit]} tests)" for unit in mean_errors.index]
    target = 5

    figure, axes = plt.subplots(figsize=(7, 4.3))
    axes.barh(labels, mean_errors, height=0.62, color=_BLUE)
    for position, error in enumerate(mean_errors):
        label_background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
        axes.text(error + 0.15, position, f"{error:.1f}", va="center", bbox=label_background, zorder=3)
    axes.axvline(target, **_REFERENCE_LINE_STYLE)
    axes.text(target + 0.15, len(mean_errors) - 0.45, "5% target", color=_GRAY)
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="Mean COP error, %")
    _save(figure, "by_unit.png")


def draw_operating_map() -> None:
    """Draws COP against outdoor temperature at three loads."""
    heat_pump = HeatPump(20_000, system_type=None)
    outdoor_temps_f = np.linspace(-13, 53, 200)
    figure, axes = plt.subplots(figsize=(7, 4))
    for load_btu_per_h, label, color in (
        (5_000, "5,000 Btu/h", _BLUE),
        (10_000, "10,000 Btu/h", _ORANGE),
        (np.inf, "Maximum", _AQUA),
    ):
        axes.plot(
            outdoor_temps_f,
            heat_pump.run_at_load(load_btu_per_h, outdoor_temp_f=outdoor_temps_f).cop,
            color=color,
            label=label,
        )
    axes.set(xlabel="Outdoor temperature, °F", ylabel="COP", ylim=(0, None))
    axes.legend(title="Heat delivered", loc="upper left")
    _save(figure, "map.png")


def draw_brands(neep_path: str) -> None:
    """Draws the declared COP of ductless units by brand.

    Args:
        neep_path (str): Spreadsheet of the NEEP list.
    """
    cops_by_maker = makers.group_cold_cop_by_maker(makers.load_products(neep_path))
    sorted_makers = sorted(cops_by_maker, key=lambda maker: np.median(cops_by_maker[maker]))
    random = np.random.default_rng(0)

    figure, axes = plt.subplots(figsize=(7, 4.6))
    for position, maker in enumerate(sorted_makers):
        cops = cops_by_maker[maker]
        # Random vertical offsets keep the dots from hiding each other.
        offsets = random.uniform(-0.2, 0.2, len(cops))
        is_first = position == 0
        axes.scatter(
            cops, position + offsets, color=_BLUE, label="One outdoor unit" if is_first else None, **_DOT_STYLE
        )
        axes.plot(
            [np.median(cops)] * 2,
            [position - 0.35, position + 0.35],
            color=_ORANGE,
            linewidth=3,
            label="Brand median" if is_first else None,
        )
    axes.set_yticks(range(len(sorted_makers)), sorted_makers)
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="Declared COP at 5 °F, maximum output")
    axes.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2)
    _save(figure, "brands.png")


def draw_boiler_part_load() -> None:
    """Draws efficiency against load for three boilers, with their tests."""
    tests, units = validate_boiler.load_boiler_tests(), validate_boiler.load_boiler_units()
    heat_fractions = np.linspace(0.001, 1, 400)
    figure, axes = plt.subplots(figsize=(7, 4.2))
    for unit, color, label in (
        ("3", _AQUA, "Cooled after each call (unit 3)"),
        ("1", _BLUE, "Kept warm (unit 1)"),
        ("10", _ORANGE, "Kept warm, 22 years old (unit 10)"),
    ):
        unit_tests = tests[(tests["unit"] == unit) & (tests["heat_btu_per_h"] > 0)]
        nominal_heat_btu_per_h = unit_tests.loc[unit_tests["mode"] == "steady", "heat_btu_per_h"].mean()
        boiler = validate_boiler.calibrate_boiler(tests[tests["unit"] == unit], nominal_heat_btu_per_h)
        efficiency = boiler.run_at_load(heat_fractions * nominal_heat_btu_per_h).fuel_efficiency
        axes.plot(100 * heat_fractions, 100 * efficiency, color=color, label=label)
        axes.scatter(
            100 * unit_tests["heat_btu_per_h"] / nominal_heat_btu_per_h,
            100 * unit_tests["heat_btu_per_h"] / unit_tests["fuel_btu_per_h"],
            color=color,
            zorder=3,
            **_DOT_STYLE,
        )
    label_pct = units.loc["10", "afue_pct"]
    axes.axhline(label_pct, **_REFERENCE_LINE_STYLE)
    axes.text(101, label_pct + 1.5, "Label rating of units 1 and 10: 84%", color=_GRAY, ha="right")
    axes.set(xlabel="Heat output, % of maximum", ylabel="Efficiency, %", xlim=(0, 102), ylim=(0, 100))
    axes.legend(loc="lower right")
    _save(figure, "boiler_load.png")


def draw_boiler_label_gap() -> None:
    """Draws the label rating of each oil boiler against its annual efficiency."""
    tests, units = validate_boiler.load_boiler_tests(), validate_boiler.load_boiler_units()
    full_load_hours = validate_boiler.compute_source_full_load_hours(units, 3)
    fitted = validate_boiler.fit_units(tests, units)
    annual = validate_boiler.evaluate_annual_methods(fitted, full_load_hours).sort_values("annual_efficiency")
    labels = [f"{units.loc[unit, 'description'].capitalize()} ({unit})" for unit in annual.index]
    labels = [
        f"{label[:-1]}, {units.loc[unit, 'hot_water']} hot water)" if unit.startswith("12") else label
        for label, unit in zip(labels, annual.index, strict=True)
    ]
    positions = np.arange(len(annual))
    annual_pct = 100 * annual["annual_efficiency"]
    label_pct = units.loc[annual.index, "afue_pct"]

    figure, axes = plt.subplots(figsize=(7, 4))
    axes.hlines(positions, annual_pct, label_pct, color=_LIGHT_GRAY, linewidth=3)
    axes.scatter(annual_pct, positions, color=_BLUE, label="Annual, with hot water", zorder=3, **_DOT_STYLE)
    axes.scatter(label_pct, positions, color=_ORANGE, label="Label rating (AFUE)", zorder=3, **_DOT_STYLE)
    axes.set_yticks(positions, labels)
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="Efficiency, %", xlim=(50, 92))
    axes.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncols=2)
    _save(figure, "boiler_label.png")


def draw_boiler_size() -> None:
    """Draws annual efficiency against boiler size for three kinds of control."""
    size_ratios = np.linspace(1, 5, 100)
    hours_at_right_size = validate_boiler.compute_source_full_load_hours(validate_boiler.load_boiler_units(), 1)
    figure, axes = plt.subplots(figsize=(7, 4))
    for control, color, label in (
        (BoilerControl.COLD_START, _AQUA, "Cold start or purge"),
        (BoilerControl.TANK, _ORANGE, "Water heater or combined tank"),
        (BoilerControl.KEPT_WARM, _BLUE, "Kept warm"),
    ):
        boiler = OilBoiler.from_inspection(nominal_heat_btu_per_h=1.0, combustion_efficiency=0.84, control=control)
        efficiency = boiler.run_at_load(hours_at_right_size / size_ratios / 8760).fuel_efficiency
        axes.plot(size_ratios, 100 * efficiency, color=color, label=label)
    axes.set(
        xlabel="Boiler output divided by the most heat the house needs",
        ylabel="Annual efficiency, %",
        ylim=(50, 85),
        xticks=range(1, 6),
    )
    axes.legend(loc="lower left")
    _save(figure, "boiler_size.png")


def draw_field_factors(summary: pd.DataFrame) -> None:
    """Draws the field factor of every unit by type of system.

    Args:
        summary (pd.DataFrame): Result of validate_installed.summarize_units.
    """
    system_types = {
        HeatPumpSystemType.DUCTED: "Ducted",
        HeatPumpSystemType.DUCTLESS_MULTI_ZONE: "Ductless, multi-zone",
        HeatPumpSystemType.DUCTLESS_SINGLE_ZONE: "Ductless, single-zone",
    }
    random = np.random.default_rng(0)
    figure, axes = plt.subplots(figsize=(7, 3.6))
    for position, system_type in enumerate(system_types):
        units = summary[summary["system_type"] == system_type.value]
        for study, color, label in (
            ("cadmus", _BLUE, "Massachusetts, New York"),
            ("nrel", _ORANGE, "Washington, Montana"),
        ):
            factors = units.loc[units["study"] == study, "seasonal_factor"]
            offsets = random.uniform(-0.2, 0.2, len(factors))
            axes.scatter(100 * factors, position + offsets, color=color, label=label, zorder=3, **_DOT_STYLE)
        median = 100 * units["seasonal_factor"].median()
        axes.vlines(median, position - 0.33, position + 0.33, color=_DARK_GRAY, linewidth=2, zorder=4)
        axes.text(median, position + 0.36, f"median {median:.0f}%", ha="center", color=_DARK_GRAY, fontsize=9)
    axes.axvline(100, **_REFERENCE_LINE_STYLE)
    axes.set_yticks(range(len(system_types)), system_types.values())
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="COP in the home, % of laboratory model", xlim=(20, 170), ylim=(-0.5, 2.7))
    handles, labels = axes.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    axes.legend(unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(0, -0.15), ncols=2)
    _save(figure, "installed_factor.png")


def draw_maine_curve() -> None:
    """Draws metered, laboratory and installed COP of the Maine units against outdoor temperature."""
    maine = validate_installed.evaluate_maine()
    temp_f = maine["outdoor_temp_f"]
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.plot(temp_f, maine["laboratory_cop"], color=_ORANGE, label="Laboratory model")
    axes.plot(temp_f, maine["installed_cop"], color=_BLUE, label="Installed model")
    axes.scatter(temp_f, maine["cop"], color=_DARK_GRAY, label="Metered, 160 heat pumps", zorder=3, **_DOT_STYLE)
    axes.set(xlabel="Outdoor temperature, °F", ylabel="COP", ylim=(0, 6))
    axes.legend(loc="lower right")
    _save(figure, "installed_maine.png")


def draw_losses(summary: pd.DataFrame) -> None:
    """Draws the COP of each ducted home with and without its losses.

    Args:
        summary (pd.DataFrame): Result of validate_installed.summarize_units.
    """
    steps = validate_installed.split_shortfall(summary).sort_values("with_auxiliary")
    positions = np.arange(len(steps))
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.hlines(positions, steps["with_auxiliary"], steps["laboratory"], color=_LIGHT_GRAY, linewidth=3)
    for column, color, label in (
        ("laboratory", _ORANGE, "Laboratory model"),
        ("heating", _AQUA, "Measured while heating"),
        ("with_standby", _BLUE, "With defrost and standby"),
        ("with_auxiliary", _DARK_GRAY, "With resistance heat"),
    ):
        axes.scatter(steps[column], positions, color=color, label=label, zorder=3, **_DOT_STYLE)
    axes.set_yticks(positions, [f"Home {int(unit[-2:])}" for unit in steps.index])
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="Seasonal COP", xlim=(1, 4))
    axes.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2)
    _save(figure, "installed_losses.png")


def draw_stove_losses() -> None:
    """Draws where the energy in the wood goes at each burn rate."""
    burn_rate = np.linspace(1.0, 9.0, 200)
    point = WoodStove.from_type(StoveType.NONCATALYTIC, field_factor=1).run_at_burn_rate(burn_rate)
    figure, axes = plt.subplots(figsize=(7, 4.2))
    parts = (
        (point.efficiency, _BLUE),
        (point.latent_loss, _LIGHT_GRAY),
        (point.sensible_loss, _ORANGE),
        (point.chemical_loss, _GRAY),
    )
    axes.stackplot(
        burn_rate,
        *[100 * share for share, _ in parts],
        colors=[color for _, color in parts],
        edgecolor="white",
        linewidth=1.5,
    )
    axes.text(4.9, 35, "Heat to the room", color="white", ha="center", fontweight="bold")
    axes.text(4.9, 74.5, "Water vapor", color=_DARK_GRAY, ha="center", va="center")
    axes.text(7.6, 85.5, "Hot flue gas", color=_DARK_GRAY, ha="center", va="center")
    axes.text(2.0, 91, "Unburned smoke", color="white", ha="center", va="center")
    axes.set(xlabel="Burn rate, lb of dry wood per hour", ylabel="Share of the energy in the wood, %")
    axes.set(xlim=(1, 9), ylim=(0, 100))
    axes.grid(visible=False)
    _save(figure, "stove_losses.png")


def draw_stove_thermometer() -> None:
    """Draws the heat output of a tested stove against its surface temperature."""
    results = validate_stove.evaluate_surface_tests(validate_stove.load_surface_tests())
    surface_f = np.linspace(210, 520, 100)
    figure, axes = plt.subplots(figsize=(7, 4.2))
    curve_btu_per_h = stove.compute_surface_heat_flux(surface_f, 71) * results["area_ft2"].mean()
    axes.plot(surface_f, curve_btu_per_h, color=_BLUE, label="Radiation and convection from 20 ft²")
    axes.scatter(
        results["surface_f"],
        results["heat_btu_per_h"],
        color=_ORANGE,
        label="Stove model, from the wood burned",
        zorder=3,
        **_DOT_STYLE,
    )
    axes.set(xlabel="Average surface temperature, °F", ylabel="Heat output, Btu/h", ylim=(0, None))
    axes.legend(loc="upper left")
    axes.yaxis.set_major_formatter("{x:,.0f}")
    _save(figure, "stove_thermometer.png")


def draw_stove_griddle() -> None:
    """Draws the griddle temperature of the certified stove during a fast and a slow fire."""
    temps = validate_stove.load_certification_temps()
    figure, axes = plt.subplots(figsize=(7, 4.2))
    axes.axhspan(300, 500, color=_LIGHT_GRAY, alpha=0.6, linewidth=0)
    axes.text(7.95, 492, "300 to 500 °F", color=_GRAY, ha="right", va="top")
    for run, color, label in ((1, _ORANGE, "Fast fire, 49,400 Btu/h"), (2, _BLUE, "Slow fire, 12,900 Btu/h")):
        rows = temps[temps["run"] == run]
        axes.plot(rows["minutes"] / 60, rows["griddle_f"], color=color, label=label)
    axes.set(xlabel="Hours since loading", ylabel="Griddle temperature, °F", xlim=(0, 8), ylim=(200, 650))
    axes.legend(loc="upper right")
    _save(figure, "stove_griddle.png")


def draw_duct_retrofit() -> None:
    """Draws the measured delivery efficiency of each home's ducts before and after they were sealed and insulated."""
    tests = validate_ducts.load_duct_tests()
    homes = tests.pivot(index="house", columns="stage", values="delivery_pct").sort_values(["before", "after"])
    figure, axes = plt.subplots(figsize=(7, 5.2))
    positions = np.arange(len(homes))
    for position, home in zip(positions, homes.itertuples(), strict=True):
        axes.annotate(
            "",
            xy=(home.after, position),
            xytext=(home.before, position),
            arrowprops={"arrowstyle": "-|>", "color": _GRAY, "linewidth": 1.5, "shrinkA": 4, "shrinkB": 4},
        )
    axes.scatter(homes["before"], positions, color=_ORANGE, s=42, label="As found", zorder=3)
    axes.scatter(homes["after"], positions, color=_BLUE, s=42, label="Sealed and insulated", zorder=3)
    axes.set_yticks(positions, [f"Home {house}" for house in homes.index], fontsize=9)
    axes.grid(axis="y", visible=False)
    axes.set(xlabel="Measured delivery efficiency, %", xlim=(40, 100))
    axes.legend(loc="lower right")
    _save(figure, "duct_retrofit.png")


def draw_duct_homes() -> None:
    """Draws predicted against measured delivery efficiency, before and after the ducts were sealed and insulated."""
    results = validate_ducts.evaluate_duct_tests(validate_ducts.load_duct_tests())
    figure, panels = plt.subplots(1, 2, figsize=(7.4, 4), sharey=True, layout="constrained")
    for axes, stage, color, title in (
        (panels[0], "before", _ORANGE, "(a) As found"),
        (panels[1], "after", _BLUE, "(b) Sealed and insulated"),
    ):
        rows = results[results["stage"] == stage]
        axes.plot([40, 100], [40, 100], color=_GRAY, linewidth=1)
        axes.scatter(rows["delivery_pct"], rows["predicted_pct"], color=color, zorder=3, **_DOT_STYLE)
        axes.set(title=title, xlabel="Measured delivery efficiency, %", xlim=(40, 100), ylim=(40, 100), aspect=1)
    panels[0].set_ylabel("Predicted delivery efficiency, %")
    _save(figure, "duct_homes.png")


def draw_duct_airflow() -> None:
    """Draws distribution efficiency as a variable-speed heat pump slows down."""
    flow_fractions = np.linspace(0.3, 1.0, 50)
    figure, axes = plt.subplots(figsize=(7, 4.2))
    for is_sealed, insulation_r, color, label in (
        (True, 8.0, _BLUE, "Sealed, R-8 insulation"),
        (False, 0.0, _ORANGE, "Bare, unsealed"),
    ):
        system = DuctSystem.from_house(1600.0, DuctLocation.BASEMENT, is_sealed, insulation_r)
        efficiency = validate_ducts.compute_low_airflow_losses(system, flow_fractions)
        axes.plot(100 * flow_fractions, 100 * efficiency, color=color, label=label)
    axes.set(xlabel="Heat and airflow, % of full", ylabel="Distribution efficiency, %", ylim=(50, 100))
    axes.legend(loc="lower right")
    _save(figure, "duct_airflow.png")


def draw_condensing() -> None:
    """Draws the efficiency of a condensing boiler against water temperature for two fuels."""
    tests = validate_ducts.load_condensing_tests()
    water_temps_f = np.linspace(85, 180, 200)
    figure, axes = plt.subplots(figsize=(7, 4.2))
    for fuel, color, label in ((PROPANE, _ORANGE, "Propane, model"), (NATURAL_GAS, _BLUE, "Natural gas, model")):
        boiler = CondensingBoiler(85_000, fuel=fuel)
        efficiency = boiler.compute_steady_efficiency(water_temps_f)
        axes.plot(water_temps_f, 100 * efficiency, color=color, label=label)
    axes.scatter(tests["boiler_temp_f"], 100 * tests["efficiency"], color=_BLUE, s=36, label="Natural gas, measured")
    axes.set(xlabel="Water temperature, °F", ylabel="Steady efficiency, %", ylim=(84, 98))
    axes.legend(loc="upper right")
    _save(figure, "condensing_water.png")


def draw_house_air_leakage() -> None:
    """Draws predicted against measured air exchange of ten homes."""
    homes = validate_house.compare_air_leakage()
    figure, axes = plt.subplots(figsize=(5.2, 4.8))
    axes.plot([0, 0.8], [0, 0.8], color=_GRAY, linewidth=1)
    axes.scatter(homes["measured_ach"], homes["predicted_ach"], color=_BLUE, **_DOT_STYLE)
    axes.set(xlabel="Measured air changes per hour", ylabel="Predicted", xlim=(0, 0.75), ylim=(0, 0.75), aspect=1)
    _save(figure, "house_air_leakage.png")


def draw_whole_houses() -> None:
    """Draws predicted against measured heat loss of whole houses."""
    results = validate_house.compare_houses()
    figure, axes = plt.subplots(figsize=(5.2, 4.8))
    axes.plot([0, 1100], [0, 1100], color=_GRAY, linewidth=1)
    for source, color, label in (("nbs", _ORANGE, "Wood-frame house"), ("hud", _BLUE, "Manufactured houses")):
        rows = results.loc[source]
        axes.scatter(rows["measured_ua"], rows["predicted_ua"], color=color, label=label, **_DOT_STYLE)
    axes.set(xlabel="Measured heat loss, Btu/h per °F", ylabel="Predicted", xlim=(0, 1050), ylim=(0, 1050), aspect=1)
    axes.legend(loc="lower right")
    _save(figure, "whole_houses.png")


def draw_house_response() -> None:
    """Draws how a house cools without heat, and how a fire warms it."""
    zone = dataclasses.replace(
        TYPICAL_ZONE, width_ft=28, length_ft=32, ceiling_height_ft=8, shared_wall_ft=16,
        unlisted_windows=UnlistedWindows(wall_share=1, window_share=0.12),
    )  # fmt: skip
    air_changes = Building((zone,), year_built=1930).compute_air_changes(zone)
    # Two splits of 4 lb an hour, a fifth of which is water.
    fire = WoodStove.from_type(StoveType.NONCATALYTIC).run_at_burn_rate(6.4, wood_moisture=0.2).heat_btu_per_h
    figure, (coast_axes, fire_axes) = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    for axes, outdoor_temp_f, color in ((coast_axes, 10, _BLUE), (coast_axes, 30, _AQUA), (fire_axes, 30, _ORANGE)):
        simulation = ZoneSimulation(zone, air_changes, Site.from_constant_weather(outdoor_temp_f, hour_count=360))
        for _ in range(300):
            simulation.run_hour()
        temps_f = [simulation.room_temp_f]
        for hour in range(24):
            if axes is coast_axes:
                simulation.run_hour(0.0)
            else:
                simulation.run_hour(stove_btu_per_h=fire if hour < 6 else 0.0)
            temps_f.append(simulation.room_temp_f)
        axes.plot(temps_f, color=color, label=f"{outdoor_temp_f} °F outdoors")
    coast_axes.set(title="Heating stops", xlabel="hours since the heating stopped", ylabel="room temperature, °F")
    coast_axes.legend(loc="lower left")
    fire_axes.axvspan(0, 6, color=_LIGHT_GRAY, alpha=0.5, linewidth=0)
    fire_axes.text(0.3, 22, "fire is fed", color=_GRAY)
    fire_axes.set(title="Six-hour fire at 30 °F outdoors", xlabel="hours since the fire was lit")
    for axes in (coast_axes, fire_axes):
        axes.set(xticks=range(0, 25, 4), ylim=(15, 85))
    figure.tight_layout()
    _save(figure, "house_response.png")


def main() -> None:
    """Draws all the figures."""
    matplotlib.use("Agg")
    plt.rcParams.update(_STYLE)
    results = pd.read_csv(validate_heat_pump.RESULTS_PATH)
    draw_flow_per_revolution()
    draw_error_by_unit(results)
    draw_operating_map()
    draw_heat_predictions(results)
    draw_boiler_part_load()
    draw_boiler_label_gap()
    draw_boiler_size()
    _, field_summary = validate_installed.run_field_comparison()
    draw_field_factors(field_summary)
    draw_maine_curve()
    draw_losses(field_summary)
    draw_stove_losses()
    draw_stove_thermometer()
    draw_stove_griddle()
    draw_duct_retrofit()
    draw_duct_homes()
    draw_duct_airflow()
    draw_condensing()
    draw_house_air_leakage()
    draw_whole_houses()
    draw_house_response()
    if len(sys.argv) > 1:
        draw_brands(sys.argv[1])


if __name__ == "__main__":
    main()
