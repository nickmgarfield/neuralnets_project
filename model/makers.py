"""Does knowing the brand help? `python -m model.makers path/to/neep.xlsx`

Uses manufacturer-declared heat output and power for about 850 products, from NEEP's
cold-climate heat pump list of March 2018. The file is not redistributed here. Get it from
https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx

NEEP warns that some values, the 5 F ones in particular, are the maker's engineering data
and not standard or third-party tests. That makes them useful for comparing makers and for
typical maximum output, not for judging the model's accuracy. Needs openpyxl; under a minute.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import re
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .heat_pump import GENERIC, SPREAD, Constants, HeatPump
from .validate import summary

BTUH_PER_KW = 3412.14
POINTS = [(47, "min"), (47, "rated"), (47, "max"), (17, "min"), (17, "rated"), (17, "max"), (5, "min"), (5, "max")]
HEAT_COL, POWER_COL = (16, 17, 18, 26, 27, 28, 36, 38), (19, 20, 21, 29, 30, 31, 39, 41)
COLDEST_T, COLDEST_HEAT = 53, 56            # optional lowest catalogued temperature
T_OUT = (np.array([p[0] for p in POINTS]) - 32) / 1.8
MAX47, MAX17, MAX5 = 2, 5, 7

# First match wins. Midea builds units sold under other names, including some of Carrier's.
MAKERS = [("midea", "Midea"), ("mitsubishi", "Mitsubishi"), ("fujitsu", "Fujitsu"), ("daikin", "Daikin"),
          ("amana", "Daikin"), ("lg elec", "LG"), ("gree", "Gree"), ("samsung", "Samsung"),
          ("panasonic", "Panasonic"), ("haier", "Haier"), ("trane", "Trane"), ("american standard", "Trane"),
          ("lennox", "Lennox"), ("bryant", "Carrier"), ("carrier", "Carrier"), ("payne", "Carrier"),
          ("international comfort", "Carrier")]


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_neep(path):
    """One row per distinct outdoor unit: maker, type, heat (kW) and COP at the eight POINTS."""
    import openpyxl
    rows = []
    for r in list(openpyxl.load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))[7:]:
        if not r[0] or not r[5]:
            continue
        name = f"{r[0]} {r[1] or ''}".lower()
        heat = np.array([number(r[i]) for i in HEAT_COL]) / BTUH_PER_KW
        power = np.array([number(r[i]) for i in POWER_COL])
        rows.append({"maker": next((v for k, v in MAKERS if k in name), "Other"),
                     "type": "ducted" if "central" in str(r[12]).lower() else "ductless",
                     "outdoor": re.sub(r"[^A-Z0-9]", "", str(r[5]).upper()), "heat": heat, "cop": heat / power,
                     "coldest_f": number(r[COLDEST_T]), "coldest_heat": number(r[COLDEST_HEAT]) / BTUH_PER_KW})
    d = pd.DataFrame(rows)
    q, c = np.stack(d["heat"]), np.stack(d["cop"])
    # Entries that can't be right: impossible COPs, minimum above maximum, more heat at 5 F than 47 F.
    ok = ((c > 0.9) & (c < 9)).all(1) & (q[:, 0] <= 1.001 * q[:, 2]) & (q[:, 3] <= 1.001 * q[:, 5]) \
        & (q[:, 6] <= 1.001 * q[:, 7]) & (q[:, 7] <= 1.1 * q[:, 2])
    print(f"{len(d)} products, {(~ok).sum()} dropped as implausible")
    d = d[ok].reset_index(drop=True)
    # One indoor-unit pairing per outdoor unit (the most typical), then one per identical rating (rebadges).
    log_c = np.log(np.stack(d["cop"]))
    keep = [i[np.abs(log_c[i] - np.median(log_c[i], 0)).sum(1).argmin()]
            for i in d.groupby(["maker", "outdoor"]).indices.values()]
    d = d.loc[sorted(keep)]
    d["rating"] = [str((q.round(1) * 10).astype(int)) + str((c * 10).round().astype(int)) for q, c in zip(d["heat"], d["cop"])]
    d = d.sort_values("maker", kind="stable").drop_duplicates("rating").reset_index(drop=True)
    print(f"{len(d)} distinct outdoor units")
    return d


def unit(r, k=GENERIC):
    return HeatPump(r.heat[MAX47], min_load=0.01, constants=Constants(*k), t_min_c=-60, defrost=False)


def error(r, k):
    return np.log(unit(r, k).steady_cop(r.heat, T_OUT, 21.1) / r.cop)


def refit(args):
    r, prior, spread = args
    return np.log(unit(r).calibrated(T_OUT, r.heat, r.cop, 21.1, prior=prior, spread=spread).constants)


def three_point(args):
    r, prior, spread = args
    i = [0, MAX47, MAX17]
    hp = unit(r).calibrated(T_OUT[i], r.heat[i], r.cop[i], 21.1, prior=prior, spread=spread)
    e = error(r, hp.constants)
    e[i] = np.nan
    return e


def between_maker_share(y, maker):
    """Share of variance between makers (one-way random effects)."""
    size = maker.map(maker.value_counts())
    y, maker = y[size > 1], maker[size > 1]
    n, k, mean = len(y), maker.nunique(), y.groupby(maker).transform("mean")
    within = ((y - mean) ** 2).sum() / (n - k)
    n0 = (n - (maker.value_counts() ** 2).sum() / n) / (k - 1)
    between = max(0, (((mean - y.mean()) ** 2).sum() / (k - 1) - within) / n0)
    return between / (between + within)


def main(path):
    d = load_neep(path)
    rows = [SimpleNamespace(**r) for r in d.to_dict("records")]
    cop, heat = np.log(np.stack(d["cop"])), np.log(np.stack(d["heat"]))
    small = d["type"] == "ductless"

    print("\nShare of variance between makers, ductless units")
    cols = {f"COP {t}F {s}": cop[:, i] for i, (t, s) in enumerate(POINTS)}
    cols |= {"max heat 17F/47F": heat[:, MAX17] - heat[:, MAX47], "max heat 5F/47F": heat[:, MAX5] - heat[:, MAX47]}
    for name, y in cols.items():
        y = pd.Series(y)[small]
        print(f"  {name:18s} {between_maker_share(y, d['maker'][small]):.2f}   (spread between units {y.std():.0%})")

    with Pool(min(4, os.cpu_count() or 1)) as pool:
        prior, spread = GENERIC, SPREAD
        for _ in range(2):
            fits = np.array(pool.map(refit, [(r, prior, spread) for r in rows], chunksize=4))
            prior, spread = Constants(*np.exp(np.median(fits, 0))), np.clip(1.2 * fits.std(0), 0.08, 1)
        three = np.array(pool.map(three_point, [(r, prior, spread) for r in rows], chunksize=4))

    # Predict each unit without its own data. A maker's constants are shrunk toward its type's.
    index, same_type, same_maker = np.arange(len(d)), [], []
    for i, r in enumerate(rows):
        t = np.median(fits[(d["type"] == r.type) & (index != i)], 0)
        sib = fits[(d["type"] == r.type) & (d["maker"] == r.maker) & (index != i)]
        same_type.append(error(r, np.exp(t)))
        same_maker.append(error(r, np.exp((sib.sum(0) + 2 * t) / (len(sib) + 2))) if len(sib) >= 3 else np.full(8, np.nan))
    a, b = np.array(same_type), np.array(same_maker)
    ok = np.isfinite(b[:, 0])
    own = np.array([error(r, np.exp(f)) for r, f in zip(rows, fits)])
    print(f"\nCOP error on {ok.sum()} units with at least three siblings")
    table = {"lab constants": [error(r, GENERIC) for r in rows], "typical unit of this type": a,
             "typical unit of this brand": b, "its own three points": three, "its own eight points, in-sample": own}
    print(pd.DataFrame({k: summary(np.array(v)[ok]) for k, v in table.items()}).T.round(3).to_string())

    rng, makers = np.random.default_rng(0), d["maker"].values[ok]
    ea, eb = (a[ok] ** 2).sum(1), (b[ok] ** 2).sum(1)
    groups = [np.where(makers == m)[0] for m in np.unique(makers)]
    boot = []
    for _ in range(2000):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(1 - eb[i].sum() / ea[i].sum())
    print("Squared error removed by knowing the brand: %.1f%% (90%% interval %.1f to %.1f%%)"
          % (100 * (1 - eb.sum() / ea.sum()), *(100 * np.percentile(boot, [5, 95]))))

    speed = np.array([[float(unit(r).speed_for(r.heat[i], T_OUT[i], 21.1)) for i in (MAX17, MAX5)] for r in rows])
    print("\nMaximum speed relative to 47 F, and maximum heat relative to 47 F: 10th, 50th, 90th percentile")
    for i, name in enumerate(("17 F", " 5 F")):
        h = np.exp(heat[:, (MAX17, MAX5)[i]] - heat[:, MAX47])
        print(f"  {name}  speed", np.percentile(speed[:, i], [10, 50, 90]).round(2), " heat", np.percentile(h, [10, 50, 90]).round(2))

    c = d[(d["coldest_f"] < 5) & (d["coldest_heat"] > 0)]
    rows = []
    for r in c.itertuples():
        t = (r.coldest_f - 32) / 1.8
        hp = unit(r).with_capacity(T_OUT[[MAX5, MAX17, MAX47]], r.heat[[MAX5, MAX17, MAX47]], 21.1)
        q5, q17 = r.heat[MAX5], r.heat[MAX17]
        rows.append({"model": float(hp.capacity(t, 21.1)), "same heat as at 5 F": q5,
                     "straight line": q5 + (q17 - q5) / 12 * (r.coldest_f - 5)} | {"true": r.coldest_heat})
    e = pd.DataFrame(rows)
    print(f"\nDeclared maximum heat at {c['coldest_f'].min():.0f} to {c['coldest_f'].max():.0f} F, from 5 F and warmer")
    print(pd.DataFrame({k: summary(np.log(e[k] / e["true"])) for k in e.columns[:-1]}).T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
