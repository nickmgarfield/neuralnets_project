"""Draws the figures in heat-pump-model.md.

Usage: python -m docs.make_figures [path/to/neep.xlsx]

Run `python -m model.validate` first. The brand figure is only drawn if the NEEP
spreadsheet is given; see model/makers.py for where to get it.
"""

import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd
from CoolProp import CoolProp
from matplotlib import pyplot as plt

from model import calibrate, makers, refrigerant, validate
from model.heat_pump import HeatPump

_FIGURES_DIR = pathlib.Path(__file__).parent / "figures"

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

_AIR_CAPACITY_KW_PER_K_PER_M3_PER_H = 0.3353e-3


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
    heat_fraction = tests["heat_kw"] / heat_pump.nominal_heat_kw
    compressor_work = heat_fraction / tests["cop"] - constants.standby_power
    outdoor_heat = heat_fraction - compressor_work

    air_capacity_rate = _AIR_CAPACITY_KW_PER_K_PER_M3_PER_H * tests["airflow_m3_per_h"] / heat_pump.nominal_heat_kw
    conductance = constants.indoor_coil_conductance * np.sqrt(tests["airflow_fraction"])
    effectiveness = 1 - np.exp(-conductance / air_capacity_rate)
    condensing_temp_c = tests["indoor_temp_c"] + heat_fraction / (effectiveness * air_capacity_rate)
    evaporating_temp_c = tests["outdoor_temp_c"] - outdoor_heat / constants.outdoor_coil_conductance

    evaporating_pressure = pd.Series(refrigerant.saturation_pressure(evaporating_temp_c), index=tests.index)
    pressure_ratio = refrigerant.saturation_pressure(condensing_temp_c) / evaporating_pressure
    suction_temp_k = evaporating_temp_c + refrigerant.SUPERHEAT_K + 273.15
    suction_density = CoolProp.PropsSI(
        "D", "T", suction_temp_k.to_numpy(), "P", evaporating_pressure.to_numpy(), "R410A"
    )
    refrigerant_flow = outdoor_heat / (
        refrigerant.suction_enthalpy(evaporating_temp_c) - refrigerant.liquid_enthalpy(condensing_temp_c)
    )
    volume_per_revolution = refrigerant_flow / suction_density / tests["speed_hz"]
    typical_volume = volume_per_revolution[pressure_ratio < 5].median()
    return pd.DataFrame({"pressure_ratio": pressure_ratio, "relative_flow": volume_per_revolution / typical_volume})


def draw_flow_per_revolution() -> None:
    """Draws how the flow per compressor revolution falls with pressure ratio."""
    tests = calibrate.load_lab_tests()
    heat_pumps = calibrate.calibrate_population(tests).heat_pumps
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
        title="Flow per revolution falls as the pressure ratio climbs",
        xlabel="Pressure ratio across the compressor",
        ylabel="Flow per revolution, 1 = unit's\nmedian below a ratio of 5",
        ylim=(0, 1.6),
    )
    axes.legend(loc="upper right")
    _save(figure, "flow.png")


def draw_heat_predictions(results: pd.DataFrame) -> None:
    """Draws predicted against measured heat output."""
    results = results[results["calibrated_heat"].notna()]
    measured_kw = results["heat_kw"]
    predicted_kw = measured_kw * np.exp(results["calibrated_heat"])
    limits = (0, 17)
    ticks = range(0, 17, 4)

    figure, axes = plt.subplots(figsize=(5, 4.6))
    axes.plot(limits, limits, **_REFERENCE_LINE_STYLE)
    axes.scatter(measured_kw, predicted_kw, color=_BLUE, **_DOT_STYLE)
    axes.set(
        title="Predicted against measured heat output",
        xlabel="Measured heat, kW",
        ylabel="Predicted heat, kW",
        xlim=limits,
        ylim=limits,
        xticks=ticks,
        yticks=ticks,
        aspect="equal",
    )
    _save(figure, "heat.png")


def draw_error_by_unit(results: pd.DataFrame) -> None:
    """Draws the mean COP error of each calibrated unit."""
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
    units_within_target = (mean_errors < target).sum()
    axes.set(
        title=f"{units_within_target} of {len(mean_errors)} units average under 5% COP error",
        xlabel="Mean COP error, %",
    )
    _save(figure, "by_unit.png")


def draw_operating_map() -> None:
    """Draws COP against outdoor temperature at three loads."""
    heat_pump = HeatPump(nominal_heat_kw=6.0)
    outdoor_temps_c = np.linspace(-25, 12, 200)
    figure, axes = plt.subplots(figsize=(7, 4))
    for load_kw, label, color in ((1.5, "1.5 kW", _BLUE), (3.0, "3 kW", _ORANGE), (np.inf, "Flat out", _AQUA)):
        axes.plot(outdoor_temps_c, heat_pump.compute_cop(outdoor_temps_c, load_kw), color=color, label=label)
    axes.set(
        title="COP depends on load as well as temperature",
        xlabel="Outdoor temperature, °C",
        ylabel="COP",
        ylim=(0, None),
    )
    axes.legend(title="Heat delivered", loc="upper left")
    _save(figure, "map.png")


def draw_brands(neep_path: str) -> None:
    """Draws the declared COP of ductless units by brand."""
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
    axes.set(
        title="Units differ more within a brand than between brands", xlabel="Declared COP at 5 °F, maximum output"
    )
    axes.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2)
    _save(figure, "brands.png")


def main() -> None:
    """Draws all the figures."""
    matplotlib.use("Agg")
    plt.rcParams.update(_STYLE)
    _FIGURES_DIR.mkdir(exist_ok=True)
    results = pd.read_csv(validate.RESULTS_PATH)
    draw_flow_per_revolution()
    draw_error_by_unit(results)
    draw_operating_map()
    draw_heat_predictions(results)
    if len(sys.argv) > 1:
        draw_brands(sys.argv[1])


if __name__ == "__main__":
    main()
