"""Score the heat pump model on tests it has not seen: `python -m model.validate`

  held-out     Calibrate on a unit's other tests, predict the ones left out. Repeats at the
               same conditions are left out together.
  three-point  Calibrate on three standard rating tests, the kind on a data sheet
               (maximum at 47 F and 17 F, minimum at 47 F). Predict the rest.
  unseen       No tests of the unit at all: generic constants.

In every case the generic constants are refitted without the unit being scored.
Takes under a minute on four cores. Results go to data/validation.csv; docs/ uses them.
"""
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one process per unit is faster
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from .calibrate import DATA, fit, load_lab, log_error, population, unit_of
from .heat_pump import HeatPump

RATING = {"H1N", "H12", "H32", "H11"}


def score_unit(unit):
    d = load_lab()
    g = d[d["unit"] == unit].copy()
    prior, spread, _ = population(d[d["unit"] != unit])
    g["in_sample"] = log_error(fit(g, prior, spread), g)
    g["unseen"] = log_error(unit_of(g, prior), g)
    g["held_out"] = g["ml_only"] = g["three_point"] = np.nan
    for k in g["group"].unique():
        out = g["group"] == k
        g.loc[out, "held_out"] = log_error(fit(g[~out], prior, spread), g[out])
        g.loc[out, "ml_only"] = _gaussian_process(g[~out], g[out])

    seen = g["group"].isin(g[g["test"].isin(RATING)]["group"])
    points = g[g["test"].isin(RATING)].drop_duplicates(["t_out_f", "test"])
    points = pd.concat([points[points["test"] == "H32"], points[points["test"] == "H11"],
                        points[points["test"].isin({"H1N", "H12"})].nlargest(1, "heat_kw")])
    if len(points) == 3:
        g.loc[~seen, "three_point"] = log_error(fit(points, prior, spread), g[~seen])
    return g


def _gaussian_process(train, test):
    """No physics: a smooth function of temperatures, load and airflow, for comparison."""
    def x(g):
        return np.c_[g["t_out_c"] / 15, g["t_in_c"] / 5, 2 * np.log(g["heat_kw"] / g["max_heat_kw"]),
                     2.5 * np.log(g["airflow"])]
    y, kernel = np.log(train["cop"]), ConstantKernel(0.1, (1e-3, 3)) * RBF([2] * 4, (0.3, 30)) \
        + WhiteKernel(0.002, (2e-4, 0.05))
    with warnings.catch_warnings():       # it grumbles when a length scale hits its bound
        warnings.simplefilter("ignore")
        gp = GaussianProcessRegressor(kernel).fit(x(train), y - y.mean())
    return gp.predict(x(test)) + y.mean() - np.log(test["cop"].values)


def marsik():
    """Four unidentified units from another lab; generic constants, automatic fan."""
    m = pd.read_csv(DATA / "marsik_2023_fig4.csv", comment="#")
    return np.log(HeatPump(1.0).steady_cop(m["load_fraction"].values, m["t_out_c"].values) / m["cop"].values)


def marsik_equation():
    """Equation 2 of Marsik et al., on the same points."""
    m = pd.read_csv(DATA / "marsik_2023_fig4.csv", comment="#")
    t, x = m["t_out_c"], m["load_fraction"]
    return np.log((-7.46 * (x - 0.0047 * t - 0.477) ** 2 + 0.0941 * t + 4.34) / m["cop"].values)


def repeatability(d):
    """Spread between tests of one unit that match in temperature, output (5%) and airflow (10%)."""
    diffs = []
    for _, g in d.groupby("group"):
        r = list(g.itertuples())
        for i, a in enumerate(r):
            diffs += [np.log(a.cop / b.cop) for b in r[i + 1:]
                      if abs(a.t_out_f - b.t_out_f) <= 1.1 and abs(a.t_in_f - b.t_in_f) <= 1.6
                      and abs(np.log(a.heat_kw / b.heat_kw)) < 0.05 and abs(np.log(a.airflow / b.airflow)) < 0.1]
    diffs = np.array(diffs)
    return {"pairs": len(diffs), "typical": 1.4826 * np.median(np.abs(diffs)) / 2 ** 0.5,
            "rms": np.sqrt(np.mean(diffs ** 2) / 2)}


def frost(d_all, units):
    """Measured COP / frost-free prediction for the frosting tests near freezing."""
    f = d_all[d_all["test"].isin(["H2v", "Estd", "Emarine"])]
    return pd.concat([g.assign(factor=np.exp(-log_error(units[u], g))) for u, g in f.groupby("unit")])


def summary(e):
    a = np.abs(np.asarray(e, float))
    a = a[np.isfinite(a)]
    return {"n": len(a), "median": np.median(a), "mean": a.mean(), "rms": np.sqrt((a ** 2).mean()),
            "within_5pct": (a < 0.05).mean(), "within_10pct": (a < 0.10).mean()}


def main():
    d = load_lab()
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        r = pd.concat(pool.map(score_unit, sorted(d["unit"].unique()), chunksize=1))
    r.to_csv(DATA / "validation.csv", index=False, float_format="%.5g")
    cols = ["in_sample", "held_out", "three_point", "unseen", "ml_only"]
    print(pd.DataFrame({**{c: summary(r[c]) for c in cols}, 
                        "unseen, three-point tests": summary(r.loc[r["three_point"].notna(), "unseen"]),
                        "marsik": summary(marsik()), "marsik own equation": summary(marsik_equation())}).T.round(3).to_string())
    print("\nHeld-out error by unit")
    print(pd.DataFrame({u: summary(g["held_out"]) for u, g in r.groupby("unit")}).T.round(3).to_string())
    print("\nRepeatability", {k: round(float(v), 3) for k, v in repeatability(d).items()})
    f = frost(load_lab(False), population(d)[2])
    print("\nFrost factor\n", f.pivot_table(index="unit", columns="test", values="factor").round(3).to_string())
    print(f.groupby("test")["factor"].agg(["count", "median", "min", "max"]).round(3).to_string())
    print("\nBias, mean ln(pred/meas): marsik %.3f, unseen %.3f, held-out %.3f"
          % (marsik().mean(), r["unseen"].mean(), r["held_out"].mean()))


if __name__ == "__main__":
    main()
