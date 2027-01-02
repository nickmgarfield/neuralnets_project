"""Draws the figures in examples/README.md.

Usage: python examples/make_figures.py

It needs matplotlib and `pip install "birches[house]"`, and saves the figures to examples/figures/. All numbers come
from the examples themselves.
"""

import pathlib
import runpy

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_EXAMPLES_DIR = pathlib.Path(__file__).parent
_FIGURES_DIR = _EXAMPLES_DIR / "figures"

_BLUE = "#257de0"
_ORANGE = "#f47230"
_AQUA = "#00b894"
_YELLOW = "#f2a600"
_MAGENTA = "#ee7fac"
_DARK_GRAY = "#191919"
_GRAY = "#666666"
_LIGHT_GRAY = "#e4e4e4"

_STYLE = {
    "font.size": 10,
    "text.color": _DARK_GRAY,
    "axes.labelcolor": _GRAY,
    "xtick.color": _GRAY,
    "ytick.color": _DARK_GRAY,
    "axes.edgecolor": _LIGHT_GRAY,
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": _LIGHT_GRAY,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
}
_BAR_HEIGHT = 0.55


def _load(name: str) -> dict:
    return runpy.run_path(str(_EXAMPLES_DIR / name))


def _save(figure: Figure, name: str) -> None:
    _FIGURES_DIR.mkdir(exist_ok=True)
    figure.savefig(_FIGURES_DIR / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _draw_bars(axes: Axes, names: list[str], values: list[float], labels: list[str], color: str = _BLUE) -> None:
    """Draws a horizontal bar chart from top to bottom, with a label at the end of each bar."""
    positions = np.arange(len(names))[::-1]
    axes.barh(positions, values, height=_BAR_HEIGHT, color=color)
    axes.set_yticks(positions, names)
    for position, value, label in zip(positions, values, labels, strict=True):
        axes.annotate(label, (max(value, 0), position), (5, 0), textcoords="offset points", va="center")
    axes.set_xlim(0, 1.18 * max(values))


def draw_heaters() -> None:
    """Draws the yearly energy cost and emissions of each heating system."""
    bills = _load("compare_heaters.py")["compare_heaters"]()
    names = list(bills)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    costs = [cost for cost, _ in bills.values()]
    _draw_bars(left, names, costs, [f"${cost:,.0f}" for cost in costs])
    left.set_title("Energy cost")
    left.set_xlabel("Dollars per year")
    emissions = [emissions_lb / 1000 for _, emissions_lb in bills.values()]
    _draw_bars(right, names, emissions, [f"{value:.1f}" for value in emissions], _ORANGE)
    right.set_title("Emissions")
    right.set_xlabel("Thousand lb of CO2 equivalent per year")
    figure.tight_layout()
    _save(figure, "compare_heaters.png")


def draw_outage() -> None:
    """Draws the indoor temperature that each heating system holds on a battery."""
    example = _load("ride_out_outage.py")
    held = example["ride_out_outage"]()
    names = list(held)
    temps_f = [room_temp_f for _, room_temp_f, _ in held.values()]
    labels = []
    for draw_kw, room_temp_f, hours in held.values():
        lasts = f"for {hours:.0f} hours" if np.isfinite(hours) and draw_kw else ""
        labels.append(f"{room_temp_f:.0f} F {lasts}".strip())
    figure, axes = plt.subplots(figsize=(7.5, 3.6))
    _draw_bars(axes, names, temps_f, labels)
    axes.axvline(32, color=_GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.text(33, -0.75, "Freezing", color=_GRAY, va="center")
    axes.set_ylim(-1.1, len(names) - 0.5)
    battery_kwh, battery_kw, outdoor_temp_f = (
        example[name] for name in ("BATTERY_KWH", "BATTERY_KW", "OUTDOOR_TEMP_F")
    )
    axes.set_title(f"Outage at {outdoor_temp_f:g} F outdoors with a {battery_kwh:g} kWh, {battery_kw:g} kW battery")
    axes.set_xlabel("Indoor temperature, F. The labels say how long the battery lasts.")
    axes.set_xlim(0, 95)
    _save(figure, "ride_out_outage.png")


def draw_renovations() -> None:
    """Draws the heat loss of the house after each past renovation, by component."""
    example = _load("renovate_old_house.py")
    losses = example["renovate_old_house"]()
    colors = dict(zip(example["PARTS"], (_BLUE, _ORANGE, _AQUA, _YELLOW, _MAGENTA), strict=True))
    positions = np.arange(len(losses))[::-1]
    figure, axes = plt.subplots(figsize=(8.5, 3.2))
    left = np.zeros(len(losses))
    by_part = np.array([by_zone.sum(axis=0) for by_zone in losses.values()]) / 1000
    for column, (part, color) in enumerate(colors.items()):
        label = example["PART_NAMES"].get(part, part).capitalize()
        axes.barh(
            positions, by_part[:, column], _BAR_HEIGHT, left, color=color, edgecolor="white", linewidth=1.5, label=label
        )
        left += by_part[:, column]
    for position, total in zip(positions, left, strict=True):
        cost = example["compute_yearly_cost"](1000 * total)
        axes.annotate(
            f"${round(cost, -1):,.0f} a year", (total, position), (5, 0), textcoords="offset points", va="center"
        )
    axes.set_yticks(positions, list(losses))
    axes.set_xlim(0, 1.2 * left.max())
    axes.set_title(f"Heat loss at {example['OUTDOOR_TEMP_F']:g} F outdoors after each renovation")
    axes.set_xlabel("Thousand Btu/h")
    axes.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncols=5, columnspacing=1.2, handlelength=1)
    _save(figure, "renovate_history.png")


def draw_options() -> None:
    """Draws the savings, cost and payback of the next renovations."""
    savings = _load("renovate_old_house.py")["compare_options"]()
    names = sorted(savings, key=lambda name: savings[name][2] / savings[name][1])
    saved = [savings[name][1] for name in names]
    labels = [
        f"{savings[name][2] / savings[name][1]:.0f} years (${round(savings[name][2], -1):,.0f})" for name in names
    ]
    figure, axes = plt.subplots(figsize=(8.5, 0.42 * len(names) + 1.1))
    _draw_bars(axes, names, saved, labels)
    axes.set_xlim(0, 1.45 * max(saved))
    axes.set_title("Yearly savings of the next renovations, shortest payback first")
    axes.set_xlabel("Dollars saved per year. The labels give the payback and the cost of materials.")
    _save(figure, "renovate_next.png")


def draw_windows() -> None:
    """Draws the heat loss of the windows with and without storm windows."""
    example = _load("renovate_old_house.py")
    losses = example["compare_windows"]()
    positions = np.arange(len(losses))[::-1]
    conduction, leakage = (np.array(values) / 1000 for values in zip(*losses.values(), strict=True))
    figure, axes = plt.subplots(figsize=(8.5, 2.5))
    style = {"height": _BAR_HEIGHT, "edgecolor": "white", "linewidth": 1.5}
    axes.barh(positions, conduction, color=_BLUE, label="Conduction", **style)
    axes.barh(positions, leakage, left=conduction, color=_ORANGE, label="Air leakage", **style)
    for position, conducted, leaked in zip(positions, conduction, leakage, strict=True):
        axes.text(
            conducted / 2, position, f"{conducted:.1f}", color="white", ha="center", va="center", fontweight="bold"
        )
        axes.text(conducted + leaked / 2, position, f"{leaked:.1f}", color=_DARK_GRAY, ha="center", va="center")
        axes.annotate(
            f"{conducted + leaked:.1f}", (conducted + leaked, position), (5, 0), textcoords="offset points", va="center"
        )
    axes.set_yticks(positions, list(losses))
    axes.set_xlim(0, 1.1 * (conduction + leakage).max())
    axes.set_title(f"Heat loss of 17 windows and a door at {example['OUTDOOR_TEMP_F']:g} F outdoors")
    axes.set_xlabel("Thousand Btu/h")
    axes.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), ncols=2, handlelength=1)
    _save(figure, "renovate_windows.png")


_HEATER_COLORS = {"Heat pumps and wood stove": _BLUE, "Kerosene heaters": _ORANGE, "Propane boiler": _AQUA}


_BACKUP_COLORS = {"No generator": _GRAY, "Portable generator": _BLUE, "Standby generator": _AQUA}


def _draw_lines(
    axes: Axes,
    years: np.ndarray,
    lines: dict[str, np.ndarray],
    known_count: int,
    unit: str,
    colors: dict[str, str] = _HEATER_COLORS,
) -> None:
    """Draws one labeled line per option. Years after the known ones are dashed."""
    # Move labels apart if their lines end close together.
    ends = sorted(lines, key=lambda name: lines[name][-1])
    gap = 0.15 * max(values[-1] for values in lines.values())
    label_at: dict[str, float] = {}
    for below, name in zip([None, *ends], ends, strict=False):
        label_at[name] = lines[name][-1] if below is None else max(lines[name][-1], label_at[below] + gap)
    for name, values in lines.items():
        color = colors[name]
        axes.plot(years[:known_count], values[:known_count], color=color, linewidth=2)
        axes.plot(years[known_count - 1 :], values[known_count - 1 :], color=color, linewidth=2, linestyle=(0, (4, 2)))
        axes.scatter(years[-1], values[-1], color=color, s=42, edgecolor="white", linewidth=1, zorder=3)
        label = f"{name}\n{unit.format(values[-1])}"
        axes.annotate(
            label, (years[-1], label_at[name]), (8, 0), textcoords="offset points", va="center", annotation_clip=False
        )
    axes.set_xlim(years[0], years[-1] + 0.2)
    axes.set_xticks(years[::3])
    axes.grid(axis="y")
    axes.spines["left"].set_visible(False)


def draw_replacement() -> None:
    """Draws the cost and emissions of three heating systems since 2020."""
    example = _load("replace_old_heaters.py")
    totals, expected = example["replace_old_heaters"](), example["replace_old_heaters"](example["WINTERS"][0])
    first, known, last = (example[name] for name in ("FIRST_WINTER", "LAST_KNOWN_WINTER", "LAST_WINTER"))
    years = np.arange(first - 1, last + 1)
    known_count = known - first + 2

    figure, axes = plt.subplots(figsize=(8.5, 4))
    tons = {name: np.concatenate([[0], emissions_lb / 2000]) for name, (_, emissions_lb) in totals.items()}
    _draw_lines(axes, years, tons, len(years), "{:.0f} tons")
    axes.set_title("Cumulative emissions from heating since 2020")
    axes.set_ylabel("Tons of CO2 equivalent")
    axes.set_ylim(0)
    _save(figure, "replace_emissions.png")

    figure, axes = plt.subplots(figsize=(8.5, 4.2))
    install = example["INSTALL_COSTS"]
    spent = {name: np.concatenate([[install[name]], dollars]) / 1000 for name, (dollars, _) in totals.items()}
    _draw_lines(axes, years, spent, known_count, "${:.0f},000")
    axes.axvline(known, color=_GRAY, linewidth=1, linestyle=(0, (2, 3)))
    axes.text(known + 0.15, 2, f"After {known}, prices rise {example['YEARLY_RISE']:.0%} a year", color=_GRAY)
    axes.set_title("Cumulative cost of heating since 2020, including installation")
    axes.set_ylabel("Thousand dollars")
    axes.set_ylim(0)
    _save(figure, "replace_cost.png")

    figure, axes = plt.subplots(figsize=(8.5, 2.9))
    names = list(totals)
    positions = np.arange(len(names))[::-1]
    today = known - first
    for offset, source, color, label in (
        (0.19, expected, "#b5b5b5", "Forecast in 2020"),
        (-0.19, totals, _BLUE, "Actual prices"),
    ):
        values = [source[name][0][today] / 1000 for name in names]
        axes.barh(positions + offset, values, height=0.34, color=color, label=label)
        for position, value in zip(positions + offset, values, strict=True):
            axes.annotate(
                f"${round(1000 * value, -2):,.0f}", (value, position), (5, 0), textcoords="offset points", va="center"
            )
    axes.set_yticks(positions, names)
    axes.set_xlim(0, 48)
    axes.set_title(f"Cost of heating through the winter of {known - 1}-{known % 100}, including installation")
    axes.set_xlabel("Thousand dollars")
    axes.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncols=2, handlelength=1)
    _save(figure, "replace_expected.png")


def draw_backup() -> None:
    """Draws the outage history, the indoor temperatures in an outage and the cost of each generator."""
    example = _load("choose_backup_power.py")
    years, hours = example["OUTAGE_YEARS"], example["OUTAGE_MINUTES"] / 60
    figure, axes = plt.subplots(figsize=(8.5, 3.2))
    axes.bar(years, hours, width=0.6, color=_BLUE)
    for year, value in zip(years, hours, strict=True):
        axes.annotate(f"{value:.0f}", (year, value), (0, 3), textcoords="offset points", ha="center")
    axes.axhline(hours.mean(), color=_GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.text(years[0] - 0.45, hours.mean() + 1, f"Average, {hours.mean():.0f} hours", color=_GRAY)
    axes.set_xticks(years)
    axes.grid(axis="x", visible=False)
    axes.grid(axis="y", visible=True)
    axes.set_title("Hours without power per Central Maine Power customer")
    _save(figure, "backup_outages.png")

    held = example["compute_held_temps"]()
    positions = np.arange(len(held))[::-1]
    figure, axes = plt.subplots(figsize=(8.5, 3.6))
    for offset, (backup, color) in zip((0.25, 0, -0.25), _BACKUP_COLORS.items(), strict=True):
        temps_f = [by_backup[backup] for by_backup in held.values()]
        axes.barh(positions + offset, temps_f, height=0.21, color=color, label=backup)
        for position, temp_f in zip(positions + offset, temps_f, strict=True):
            axes.annotate(f"{temp_f:.0f} F", (temp_f, position), (5, 0), textcoords="offset points", va="center")
    axes.axvline(32, color=_GRAY, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.text(33, -0.62, "Freezing", color=_GRAY, va="center")
    axes.set_ylim(-0.8, len(held) - 0.5)
    axes.set_yticks(positions, list(held))
    axes.set_xlim(0, 80)
    axes.set_title(f"Indoor temperature in a long outage at {example['OUTAGE_TEMP_F']:g} F outdoors")
    axes.set_xlabel("Indoor temperature, F")
    axes.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncols=3, handlelength=1)
    _save(figure, "backup_temps.png")

    spent = example["choose_backup_power"]()
    first, last = example["FIRST_YEAR"], example["LAST_YEAR"]
    installs = {name: values[1] for name, values in example["BACKUPS"].items()}
    lines = {name: np.concatenate([[installs[name]], dollars]) / 1000 for name, dollars in spent.items()}
    figure, axes = plt.subplots(figsize=(8.5, 3.6))
    plot_years = np.arange(first, last + 2)
    _draw_lines(axes, plot_years, lines, int(years[-1]) - first + 2, "${:.1f} thousand", _BACKUP_COLORS)
    axes.set_xlabel("Start of the year")
    axes.set_title(f"Cumulative cost of a generator since {first}: installation, maintenance and fuel")
    axes.set_ylabel("Thousand dollars")
    axes.set_ylim(0)
    _save(figure, "backup_cost.png")


def main() -> None:
    """Draws all figures."""
    with plt.rc_context(_STYLE):
        draw_heaters()
        draw_outage()
        draw_renovations()
        draw_options()
        draw_windows()
        draw_replacement()
        draw_backup()


if __name__ == "__main__":
    main()
