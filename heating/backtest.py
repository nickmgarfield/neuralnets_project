"""How good is the 24 h forecast? Retrain monthly, predict only unseen heating-season days.

    python -m heating.backtest

Weather is what actually happened, so live results will be somewhat worse.
"""
import numpy as np
import pandas as pd

from .data import features, load
from .model import fit_predict
from model.units import BTU_PER_KWH

from .physics import cop, load_config

MONTHS = ["2024-12", "2025-01", "2025-02", "2025-03",
          "2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def run(x):
    out = []
    for m in MONTHS:
        start = pd.Timestamp(m)
        tr = x[x["date"] < start]
        te = x[(x["date"] >= start) & (x["date"] < start + pd.offsets.MonthBegin(1)) & x["kwh"].notna()]
        out.append(pd.DataFrame({
            "date": te["date"], "hour": te["hour"], "y": te["kwh"],
            "Same hour, last known day": te["kwh_hour"],
            "Same hour, 7-day average": te["kwh_hour_week"],
            "Weather only": fit_predict(tr, te, use_history=False),
            "Weather + recent usage": fit_predict(tr, te),
            "lo": fit_predict(tr, te, quantile=0.1), "hi": fit_predict(tr, te, quantile=0.9)}))
    return pd.concat(out).dropna()


def main():
    cfg = load_config()
    x = features(load())
    res = run(x)
    print(f"{'':28s}{'hourly R2':>10}{'daily R2':>10}{'daily miss':>12}{'bias':>7}   (kWh/day)")
    for c in res.columns[3:7]:
        g = res.groupby("date").agg(y=("y", "sum"), p=(c, "sum"), n=("y", "size")).query("n >= 23")
        print(f"{c:28s}{r2(res.y, res[c]):10.2f}{r2(g.y, g.p):10.2f}{(g.y - g.p).abs().mean():12.1f}{(g.p - g.y).mean():7.1f}")
    print(f"Average day: {g.y.mean():.0f} kWh. 10-90% hourly band holds {((res.y >= res.lo) & (res.y <= res.hi)).mean():.0%} of hours.")

    print("\nImplied whole-house heat loss, UA (Btu/h per F), using the assumed COP curve:")
    day = x[x["kwh"].notna()].groupby("date").agg(k=("kwh", "mean"), t=("temp", "mean"), n=("kwh", "size"))
    day = day[(day["n"] >= 23) & (day["t"] < 5)]
    for name, a, b in (("2022-24", "2022-01", "2024-06"), ("2024-26", "2024-07", "2026-03")):
        g = day[a:b]
        slope = np.polyfit((20 - g["t"]) / cop(g["t"], cfg), g["k"], 1)
        print(f"  {name}: UA {slope[0] * BTU_PER_KWH / 1.8:.0f}, everything else {slope[1]:.2f} kW of electricity")


if __name__ == "__main__":
    main()
