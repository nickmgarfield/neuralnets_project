"""Fit the 13 lab-tested units and derive the generic constants: `python -m model.calibrate`"""
from pathlib import Path

import numpy as np
import pandas as pd

from .heat_pump import Constants, HeatPump

DATA = Path(__file__).parent / "data"
W_PER_BTUH = 0.29307107
M3H_PER_SCFM = 1.699011

# Weak starting guess, from textbook ranges: 60 to 70% isentropic, coils a few kelvin from
# the air at part load. Only used for the first pass over the units.
START = Constants(0.15, 0.12, 1.3, 0.02, 0.05, 0.3)
START_SPREAD = np.array([0.5, 0.5, 0.25, 0.8, 1.0, 1.0])


def load_lab(steady_only=True):
    """Lab tests in SI, with each unit's size and full airflow attached."""
    d = pd.read_csv(DATA / "lab_heating_tests.csv", comment="#")
    d["heat_kw"] = d["capacity_btuh"] * W_PER_BTUH / 1000
    d["t_out_c"], d["t_in_c"] = (d["t_out_f"] - 32) / 1.8, (d["t_in_f"] - 32) / 1.8
    d["airflow_m3h"] = d["airflow_scfm"] * M3H_PER_SCFM
    mild = d[(d["steady"] == 1) & d["t_out_f"].between(40, 50)].groupby("unit")
    d = d.join(mild.agg(max_heat_kw=("heat_kw", "max"), full_airflow=("airflow_m3h", "max")), on="unit")
    d["airflow"] = d["airflow_m3h"] / d["full_airflow"]
    return d[d["steady"] == 1].reset_index(drop=True) if steady_only else d


def unit_of(g, constants=None):
    """The HeatPump for one unit's rows, uncalibrated."""
    r = g.iloc[0]
    kw = {} if constants is None else {"constants": Constants(*constants)}
    return HeatPump(float(r["max_heat_kw"]), airflow_m3h=float(r["full_airflow"]), min_load=0.01, **kw)


def fit(g, prior, spread):
    return unit_of(g).calibrated(g["t_out_c"].values, g["heat_kw"].values, g["cop"].values,
                                 g["t_in_c"].values, g["airflow"].values, g["speed_hz"].values, prior, spread)


def log_error(hp, g):
    """ln(predicted / measured COP). Close to a fractional error when small."""
    p = hp.steady_cop(g["heat_kw"].values, g["t_out_c"].values, g["t_in_c"].values, g["airflow"].values)
    return np.log(p / g["cop"].values)


def heat_error(hp, g):
    """The same for heat output and electricity, given compressor speed. NaN without one."""
    out = np.full((2, len(g)), np.nan)
    m = g["speed_hz"].notna().values
    if m.any():
        s = g[m]
        r = hp.at_speed(s["speed_hz"].values, s["t_out_c"].values, s["t_in_c"].values, s["airflow"].values)
        out[0, m] = np.log(r.heat_kw / s["heat_kw"].values)
        out[1, m] = np.log(r.power_kw * s["cop"].values / s["heat_kw"].values)
    return out


def population(d, passes=3):
    """Median constants and their log-scale spread across units, plus each unit's fit.

    Each unit is fitted with the current median as its prior, then the median is updated.
    Only units with a measured compressor speed count toward flow_loss. The spread is widened 20% because fits shrunk toward a prior understate it.
    """
    prior, spread = START, START_SPREAD
    timed = d.groupby("unit")["speed_hz"].count() > 0
    for _ in range(passes):
        units = {u: fit(g, prior, spread) for u, g in d.groupby("unit")}
        logs = np.log([hp.constants for hp in units.values()])
        logs[~timed.loc[list(units)].values, -1] = np.nan
        prior = Constants(*np.exp(np.nanmedian(logs, axis=0)))
        spread = np.clip(1.2 * np.nanstd(logs, axis=0), 0.08, 1.0)
    return prior, spread, units


def main():
    prior, spread, units = population(load_lab())
    table = pd.DataFrame({u: hp.constants._asdict() for u, hp in units.items()}).T
    print(table.round(4).to_string())
    print("\nGENERIC =", Constants(*(float(f"{v:.4g}") for v in prior)))
    print("SPREAD  =", spread.round(2))


if __name__ == "__main__":
    main()
