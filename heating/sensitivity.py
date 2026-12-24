"""Does the stove-vs-heat-pump answer depend on the building?

    python -m heating.sensitivity [--rate seasonal_heat_pump] [--cop 1.2] [--reach 0.4]

Sweeps floor area x insulation over winter 2025-26 weather, comparing the best
no-stove day with the same day plus a 4-10 pm fire. Heat pump capacity stays at the
house.toml value. Area scales heat loss, thermal mass and window gain.
"""
import argparse
import copy

import numpy as np
import pandas as pd

from .data import TZ, features, load
from .physics import c2f, load_config, marginal_price, solve, stove_heat, wood_price

AREAS = [1000, 1500, 2000, 3000]
# Whole-house heat loss including air leaks, BTU/hr per sq ft per F.
INSULATION = {"tight, superinsulated": 0.10, "well insulated": 0.18, "average": 0.28, "old and leaky": 0.45}
KW_PER_C = 1.8 / 3412          # from BTU/hr/F
MASS_PER_SQFT = 8.0 / 1500     # kWh/C; matches house.toml (UA 0.2 x 40 h) at an assumed 1500 sq ft
SOLAR_PER_SQFT = 3.0 / 1500
WINTER_DAYS = 151


def winter_days(x, step=5):
    for d in pd.date_range("2025-11-02", "2026-03-30", freq=f"{step}D"):
        s = pd.Timestamp(f"{d.date()} 06:00", tz=TZ).tz_convert("UTC")
        z = x[s : s + pd.Timedelta(hours=23)]
        if len(z) == 24 and z["temp"].notna().all():
            yield z["temp"].to_numpy(), z["sun"].to_numpy(), z["hour"].to_numpy()


def evaluate(cfg, days):
    rows = []
    for t, sun, hours in days:
        fire = stove_heat(24, int(np.where(hours == 16)[0][0]), 6, cfg)
        a, b = solve(t, sun, hours, cfg), solve(t, sun, hours, cfg, fire)
        rows.append((c2f(t.mean()), a["cost"] if a else np.nan, a["cost"] - b["cost"] if a and b else np.nan,
                     a["heat"].sum() - b["heat"].sum() if a and b else np.nan, fire.sum()))
    r = pd.DataFrame(rows, columns=["f", "pumps", "net", "displaced", "fire"])
    ok = r.dropna()
    # Outdoor temperature where the fire stops paying: average crossing of a smooth fit.
    grid = np.arange(-5, 56)
    fit = np.polyval(np.polyfit(ok["f"], ok["net"], 2), grid) if len(ok) > 5 else np.full(61, np.nan)
    seen = (grid >= ok["f"].min()) & (grid <= ok["f"].max())
    pays = grid[seen & (fit > 0)]
    return {"pump_cost": ok["pumps"].mean() * WINTER_DAYS, "every_night": ok["net"].mean() * WINTER_DAYS,
            "best_nights": ok["net"].clip(lower=0).mean() * WINTER_DAYS,
            "used": ok["displaced"].sum() / ok["fire"].sum(),
            "pays_below": pays.max() if len(pays) else None, "short": r["pumps"].isna().mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate")
    ap.add_argument("--cop", type=float, default=1.0, help="multiply the COP curve")
    ap.add_argument("--reach", type=float)
    ap.add_argument("--capacity", type=float, help="heat pump output, kW")
    a = ap.parse_args()
    cfg = load_config()
    if a.rate:
        cfg["prices"]["electricity"] = marginal_price(cfg, 1, a.rate)
    if a.reach:
        cfg["stove"]["reach"] = a.reach
    if a.capacity:
        cfg["heat_pumps"]["max_heat_kw"] = a.capacity
    cfg["heat_pumps"]["cop"] = [c * a.cop for c in cfg["heat_pumps"]["cop"]]
    days = list(winter_days(features(load())))
    print(f"rate {a.rate or cfg['prices']['rate']}, power ${cfg['prices']['electricity']:.3f}/kWh, wood heat "
          f"${wood_price(cfg):.3f}/kWh, COP x{a.cop}, reach {cfg['stove']['reach']}, {len(days)} sample days")
    print("$ columns are for Nov-Mar. Where pumps fall short, rows cover only the days they keep up; try --capacity 25.")
    print(f"{'insulation':24}{'sq ft':>6}{'UA kW/C':>9}{'pumps $':>9}{'heat used':>11}{'pays below':>12}"
          f"{'every night':>13}{'best nights':>13}{'pumps short':>13}")
    base = [("house.toml (yours)", None, cfg)]
    for name, u in INSULATION.items():
        for area in AREAS:
            c = copy.deepcopy(cfg)
            ua = u * area * KW_PER_C
            c["house"].update(ua_kw_per_c=ua, time_constant_h=MASS_PER_SQFT * area / ua,
                              solar_gain_kw=SOLAR_PER_SQFT * area)
            base.append((name, area, c))
    for name, area, c in base:
        r = evaluate(c, days)
        pays = "never" if r["pays_below"] is None else f"{r['pays_below']} F"
        print(f"{name:24}{area or '-':>6}{c['house']['ua_kw_per_c']:9.2f}{r['pump_cost']:9.0f}{r['used']:11.0%}{pays:>12}"
              f"{r['every_night']:+13.0f}{r['best_nights']:+13.0f}{r['short']:13.0%}")


if __name__ == "__main__":
    main()
