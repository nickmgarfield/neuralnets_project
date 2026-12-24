"""Refit the heat pump constants and test them on independent data.

    python -m model.calibrate_heat_pump

Fit:   93 points, four units, Marsik et al. 2023 Figure 4 (digitized).
Check: 66 points, two other units, Winkler 2011 Tables 5 and 6. Never used in the fit.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import heat_pump as hp

DATA = Path(__file__).with_name("data")
NAMES = ["APPROACH_K", "ETA_0", "K_SPEED", "P_0"]
BTUH_PER_KW = 3412.14


def f_to_c(f):
    return (f - 32) / 1.8


def load_marsik():
    return pd.read_csv(DATA / "marsik_2023_fig4.csv", comment="#")


def load_winkler():
    """Adds predicted COP. Peak output is the measured maximum-speed, high-fan 47 F test."""
    w = pd.read_csv(DATA / "winkler_2011_heating.csv", comment="#")
    peak = w[w["test"] == "H-SS-47-H-MX"].set_index("unit")["capacity_btuh"]
    x = w["capacity_btuh"] / w["unit"].map(peak)
    t_out = f_to_c(w["t_out_f"])
    # Some lab points exceed the generic capacity curve, so let the point set full speed.
    x_max = np.maximum(np.interp(t_out, hp.CAPACITY_T_C, hp.CAPACITY_X), x)
    w["predicted"] = x / hp._specific_power(x, x_max, t_out, f_to_c(w["t_in_f"]))
    w["ratio"] = w["predicted"] / w["cop"]
    return w


def fit(m):
    """Robust least squares on relative error, so cold low-COP points count equally."""
    t, x, y = (m[c].to_numpy(float) for c in ("t_out_c", "load_fraction", "cop"))
    x_max = np.maximum(np.interp(t, hp.CAPACITY_T_C, hp.CAPACITY_X), x)
    original = [getattr(hp, n) for n in NAMES]

    def residual(p):
        for n, v in zip(NAMES, p):
            setattr(hp, n, v)
        return x / hp._specific_power(x, x_max, t, 21.0) / y - 1

    try:
        r = least_squares(residual, [10, 0.5, 0.2, 0.02], loss="soft_l1", f_scale=0.1,
                          bounds=([0, 0.1, 0, 0], [60, 1, 0.9, 0.1]))
        return r.x, residual(r.x)
    finally:
        for n, v in zip(NAMES, original):
            setattr(hp, n, v)


def main():
    m = load_marsik()
    p, e = fit(m)
    print("Constants refitted to Marsik 2023      now in heat_pump.py")
    for n, v in zip(NAMES, p):
        print(f"  {n:12} {v:8.4f} {getattr(hp, n):20.4f}")
    t, x, y = m["t_out_c"], m["load_fraction"], m["cop"]
    published = -7.46 * (x - 0.0047 * t - 0.477) ** 2 + 0.0941 * t + 4.34    # their Eq. 2
    pred = y * (1 + e)
    r2 = lambda q: 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"\n  this model:       RMS error {np.sqrt(np.mean(e ** 2)):5.1%}   R2 {r2(pred):.2f}")
    print(f"  their equation 2: RMS error {np.sqrt(np.mean((published / y - 1) ** 2)):5.1%}   R2 {r2(published):.2f}")

    print("\nIndependent check, predicted / measured COP (Winkler 2011)")
    g = load_winkler().groupby(["unit", "fan"])["ratio"].agg(["mean", "std", "size"])
    print(g.rename(index={"H": "high", "M": "medium", "L": "low"}).round(2).to_string())

    print("\nCOP by outdoor temperature and share of peak output, defrost included, 21 C indoors")
    unit, loads = hp.HeatPump(1.0), [0.13, 0.25, 0.5, 0.75]
    print("  outdoor C (F)   " + "".join(f"{l:>7.0%}" for l in loads) + "    flat out   capacity")
    for c in (-25, -20, -15, -10, -5, 0, 5, 10):
        cap = unit.capacity(c)
        row = "".join(f"{unit.cop(c, l):7.2f}" if l <= cap else "      -" for l in loads)
        print(f"  {c:4} ({c * 1.8 + 32:3.0f})     {row}{unit.cop(c):12.2f}{cap:11.0%}")


if __name__ == "__main__":
    main()
