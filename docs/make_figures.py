"""Figures for heat-pump-model.md: `python -m docs.make_figures [neep.xlsx]` (after model.validate)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from model import HeatPump
from model import refrigerant as ref
from model.calibrate import DATA, load_lab, population

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flow():
    """Refrigerant flow per revolution relative to suction density. Coil temperatures come from the model."""
    d = load_lab()
    units = population(d)[2]
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for u, g in d[d["speed_hz"].notna()].groupby("unit"):
        k, hp = units[u].constants, units[u]
        x, w = g["heat_kw"] / hp.max_heat_kw, g["heat_kw"] / g["cop"] / hp.max_heat_kw - k.standby_power
        c_air = 0.3353e-3 * g["airflow_m3h"] / hp.max_heat_kw
        t_cond = g["t_in_c"] + x / ((1 - np.exp(-k.indoor_ua * np.sqrt(g["airflow"]) / c_air)) * c_air)
        t_evap = g["t_out_c"] - (x - w) / k.outdoor_ua
        density = PropsSI("D", "T", t_evap.values + 278.15, "P", ref.pressure(t_evap.values), "R410A")
        m = (x - w) / (ref.suction_enthalpy(t_evap) - ref.liquid_enthalpy(t_cond))
        v = m / density / g["speed_hz"]
        r = ref.pressure(t_cond) / ref.pressure(t_evap)
        rows.append(pd.DataFrame({"unit": u, "r": r, "v": v / v[r < 5].median()}))
    a = pd.concat(rows)
    c = a["unit"] == "Carrier"
    ax.scatter(a["r"][~c], a["v"][~c], s=42, color=BLUE, edgecolor="white", linewidth=1, label="Nine other configurations")
    ax.scatter(a["r"][c], a["v"][c], s=42, color=ORANGE, edgecolor="white", linewidth=1, label="Carrier 25VNA0")
    ax.set(xlabel="Pressure ratio across the compressor", ylim=(0, 1.6),
           title="Flow per revolution falls as the pressure ratio climbs")
    ax.set_ylabel("Flow per revolution, 1 = unit's\nmedian below a ratio of 5")
    ax.legend(loc="upper right")
    save(fig, "flow.png")
    b = a.groupby(pd.cut(a["r"], [0, 3, 5, 7, 9, 20]))["v"].agg(["count", "median"])
    print(b.round(2).to_string())


def heat_at_speed(r):
    r = r[r["heat"].notna()]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 20], [0, 20], color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.scatter(r["heat_kw"], r["heat_kw"] * np.exp(r["heat"]), s=42, color=BLUE, edgecolor="white", linewidth=1)
    ticks = range(0, 17, 4)
    ax.set(xlim=(0, 17), ylim=(0, 17), aspect="equal", xticks=ticks, yticks=ticks, xlabel="Measured heat, kW", ylabel="Predicted heat, kW",
           title="Heat output from compressor speed, held out")
    save(fig, "heat.png")


def brands(path):
    """Declared COP at 5 F and maximum output, one dot per ductless outdoor unit."""
    from model.makers import MAX5, load_neep
    d = load_neep(path)
    d = d[d["type"] == "ductless"].assign(y=lambda d: [c[MAX5] for c in d["cop"]])
    d = d[d["maker"] != "Other"]
    order = d.groupby("maker")["y"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4.6))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        y = d.loc[d["maker"] == m, "y"]
        ax.scatter(y, i + rng.uniform(-0.2, 0.2, len(y)), s=36, color=BLUE, edgecolor="white", linewidth=1,
                   label="One outdoor unit" if i == 0 else None)
        ax.plot([y.median()] * 2, [i - 0.35, i + 0.35], color=ORANGE, lw=3, label="Brand median" if i == 0 else None)
    ax.set_yticks(range(len(order)), order)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Declared COP at 5 °F, maximum output", title="Units differ more within a brand than between brands")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncols=2)
    save(fig, "brands.png")


def errors(r):
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, name, color in (("held_out", "Calibrated on the unit's other tests", BLUE),
                             ("ml_only", "Machine learning only, same tests", ORANGE),
                             ("unseen", "Generic constants, unit never seen", AQUA)):
        e = np.sort(np.abs(r[col].dropna())) * 100
        ax.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=color, label=name)
    ax.axvline(5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(5.3, 3, "5% target", color=MUTED)
    ax.set(xlim=(0, 30), ylim=(0, 100), xlabel="COP error, %", ylabel="Share of tests within that error, %",
           title="56% of held-out tests land within 5%")
    ax.legend(loc="lower right")
    save(fig, "errors.png")


def by_unit(r):
    e = r.groupby("unit")["held_out"].apply(lambda x: 100 * x.abs().mean()).sort_values(ascending=False)
    n = r.groupby("unit").size()
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.barh([f"{u} ({n[u]} tests)" for u in e.index], e, height=0.62, color=BLUE)
    for i, v in enumerate(e):
        ax.text(v + 0.15, i, f"{v:.1f}", va="center", bbox={"fc": "white", "ec": "none", "pad": 1}, zorder=3)
    ax.axvline(5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean held-out COP error, %", title="Eight of 13 units come in under 5%")
    ax.text(5.15, 12.55, "5% target", color=MUTED)
    save(fig, "by_unit.png")


def operating_map():
    hp, t = HeatPump(6.0), np.linspace(-25, 12, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    for load, name, color in ((1.5, "1.5 kW", BLUE), (3.0, "3 kW", ORANGE), (None, "Flat out", AQUA)):
        ax.plot(t, hp.cop(t, load), color=color, label=name)
    ax.set(xlabel="Outdoor temperature, °C", ylabel="COP", ylim=(0, None),
           title="Generic 6 kW unit: COP depends on load as well as temperature")
    ax.legend(title="Heat delivered", loc="upper left")
    save(fig, "map.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    scores = pd.read_csv(DATA / "validation.csv")
    flow()
    errors(scores)
    by_unit(scores)
    operating_map()
    heat_at_speed(scores)
    if len(sys.argv) > 1:       # the NEEP list, see model/makers.py
        brands(sys.argv[1])
