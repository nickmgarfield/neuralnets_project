"""First-principles house model and the setpoint / stove optimizer.

One thermal mass:  C dTin/dt = heat pumps + stove + sun + internal - UA (Tin - Tout)
Minimize electricity + wood cost over 24 h, inside the comfort limits, ending at
least as warm as we began (so the plan can't "save" by handing you a cold house).
"""
import tomllib
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from model.units import BTU_PER_KWH

BTU_PER_MMBTU = 1e6
# The optimizer works in thousands of Btu, because its tolerances suit numbers near 1.
SOLVER_BTU = 1000.0


def f2c(f):
    return (np.asarray(f, float) - 32) / 1.8


def c2f(c):
    return np.asarray(c, float) * 1.8 + 32


def load_config(path=None, month=1):
    path = path or Path(__file__).with_name("house.toml")
    cfg = tomllib.loads(Path(path).read_text())
    cfg["prices"]["electricity"] = marginal_price(cfg, month)
    return cfg


def marginal_price(cfg, month, rate=None):
    """$ for one more kWh; fixed charges don't affect daily decisions."""
    p = cfg["prices"]
    delivery = cfg["rates"][rate or p["rate"]]["winter" if month in (11, 12, 1, 2, 3, 4) else "summer"]
    return (p["supply"] + delivery) * (1 + p["sales_tax"])


def stove_btu_per_h(cfg):
    """Steady heat to the room from the loading habit."""
    s = cfg["stove"]
    return s["pieces"] * s["lb_per_piece"] / s["interval_h"] * s["btu_per_lb"] * s["efficiency"]


def cop(t_out_c, cfg):
    hp = cfg["heat_pumps"]
    return np.interp(c2f(t_out_c), hp["cop_temp_f"], hp["cop"])


def wood_price(cfg):
    """$ per million Btu of heat delivered to the room."""
    p = cfg["prices"]
    return p["wood_cord"] / (p["wood_mmbtu"] * cfg["stove"]["efficiency"])


def breakeven_f(cfg):
    """Outdoor temperature below which wood heat is cheaper than heat pump heat."""
    if wood_price(cfg) <= 0:
        return np.inf
    hp = cfg["heat_pumps"]
    # In mild weather the units run at low load, where they do better than the base curve.
    electricity_per_mmbtu = cfg["prices"]["electricity"] * BTU_PER_MMBTU / BTU_PER_KWH
    need = electricity_per_mmbtu / wood_price(cfg) / hp["low_load_factor"]
    if need >= hp["cop"][-1]:
        return np.inf
    if need <= hp["cop"][0]:
        return -np.inf
    return float(np.interp(need, hp["cop"], hp["cop_temp_f"]))


def stove_heat(n, start, hours, cfg):
    """Hourly stove output (Btu/h): half output while warming up, then coals tapering off."""
    q = np.zeros(n)
    if hours == 0:
        return q
    s = cfg["stove"]
    shape = [0.5] + [1.0] * (hours - 1) + [0.5 * (1 - i / s["coals_h"]) for i in range(s["coals_h"])]
    end = min(n, start + len(shape))
    q[start:end] = np.array(shape[: end - start]) * stove_btu_per_h(cfg)
    return q


def solve(t_out, sun, hours, cfg, stove=None, lo=None, hi=None):
    """Cheapest heat pump schedule. Returns None if comfort can't be met.

    Variables per hour: low-load heat, high-load heat, vented surplus, indoor temperature.
    """
    n = len(t_out)
    h, hp, cm = cfg["house"], cfg["heat_pumps"], cfg["comfort"]
    stove = np.zeros(n) if stove is None else stove
    stove_heat_kbtu = stove / SOLVER_BTU
    ua = h["ua_btu_per_h_per_f"] * 1.8 / SOLVER_BTU  # per C, like the temperatures below
    cap = ua * h["time_constant_h"]
    usual = float(f2c(cm["usual"]))
    if lo is None:
        end = (np.asarray(hours) + 1) % 24           # limits apply at the end of each hour
        awake = (end >= cm["wake_hour"]) & (end < cfg["stove"]["bedtime"])
        lo = np.where(awake, f2c(cm["awake"][0]), f2c(cm["asleep"][0]))
        hi = np.where(awake, f2c(cm["awake"][1]), f2c(cm["asleep"][1]))
        hi = hi + 1.0 * (stove > 0)                  # a lit stove overshoots a little; that's fine
        lo[-1] = max(lo[-1], usual)
    gains = (h["internal_gain_btu_per_h"] + h["solar_gain_btu_per_h"] * sun) / SOLVER_BTU
    c = cop(t_out, cfg)
    price = cfg["prices"]["electricity"] * SOLVER_BTU / BTU_PER_KWH  # $ per thousand Btu

    cost = np.concatenate([price / (c * hp["low_load_factor"]), price / (c * hp["high_load_factor"]),
                           np.full(n, 3e-5), np.zeros(n)])
    # C (T[i] - T[i-1]) + UA T[i-1] - q1 - q2 + vent = gains + stove + UA Tout
    eye, sub = np.eye(n), np.eye(n, k=-1)
    A = np.hstack([-eye, -eye, eye, cap * eye - (cap - ua) * sub])
    b = gains + stove_heat_kbtu + ua * t_out
    b[0] += (cap - ua) * usual

    # Rooms the stove can't reach still need their heat pumps while it burns.
    loss = np.clip(ua * (usual - t_out) - gains, 0, None)
    floor = np.where(stove > 0, np.maximum((1 - cfg["stove"]["reach"]) * loss, loss - stove_heat_kbtu), 0)
    max_heat = hp["max_heat_btu_per_h"] / SOLVER_BTU
    floor = np.minimum(floor, max_heat)
    half = max_heat / 2
    bounds = ([(min(f, half), half) for f in floor] + [(max(0, f - half), half) for f in floor]
              + [(0, None)] * n + list(zip(lo, hi)))
    r = linprog(cost, A_eq=A, b_eq=b, bounds=bounds, method="highs")
    if not r.success:
        return None
    q1, q2 = r.x[:n], r.x[n:2 * n]
    elec = (q1 / (c * hp["low_load_factor"]) + q2 / (c * hp["high_load_factor"])) * SOLVER_BTU / BTU_PER_KWH
    # Heat in Btu/h, electricity in kW, temperature in C.
    return {"heat": (q1 + q2) * SOLVER_BTU, "elec": elec, "tin": r.x[3 * n:], "stove": stove,
            "cost": cfg["prices"]["electricity"] * elec.sum() + wood_price(cfg) * stove.sum() / BTU_PER_MMBTU}


def thermostat(r, hours, cfg):
    """Turn the modeled temperatures into settings (F) you can dial in.

    The stove or a warm house can hold the room above the thermostat, so a drifting
    temperature is not a setting. Only go above the usual setpoint to preheat.
    """
    cm = cfg["comfort"]
    end = (np.asarray(hours) + 1) % 24
    awake = (end >= cm["wake_hour"]) & (end < cfg["stove"]["bedtime"])
    low = np.where(awake, cm["awake"][0], cm["asleep"][0])
    tin = c2f(r["tin"])
    rising = np.diff(tin, prepend=cm["usual"]) > 0.05
    setting = np.where(rising, np.round(tin), np.minimum(np.round(tin), cm["usual"]))
    idle = (r["heat"] < 170) & (tin <= cm["usual"])
    return np.where(idle | (r["stove"] > 0), low, setting).astype(int)


def hold(t_out, sun, hours, cfg, stove=None):
    """Comparison case: usual setpoint all day (free to float above it on sun or stove)."""
    n, usual = len(t_out), float(f2c(cfg["comfort"]["usual"]))
    return solve(t_out, sun, hours, cfg, stove, lo=np.full(n, usual), hi=np.full(n, usual + 5))


def optimize(t_out, sun, hours, cfg):
    """Try every allowed stove window; return (best without stove, best overall, start, length)."""
    t_out, sun, hours = np.asarray(t_out, float), np.asarray(sun, float), np.asarray(hours)
    s, n = cfg["stove"], len(t_out)
    none = solve(t_out, sun, hours, cfg)
    best, start, length = none, None, 0
    for i, hr in enumerate(hours):
        if not s["earliest_start"] <= hr < s["bedtime"]:
            continue
        for dur in range(s["min_hours"], s["bedtime"] - hr + 1):
            if i + dur > n:
                break
            r = solve(t_out, sun, hours, cfg, stove_heat(n, i, dur, cfg))
            if r and (best is None or r["cost"] < best["cost"] - 0.01):
                best, start, length = r, i, dur
    return none, best, start, length
