import numpy as np
import pandas as pd
import pytest

from heating.data import LAG_DAYS, TZ, features, load
from heating.physics import c2f, breakeven_f, hold, load_config, marginal_price, optimize, solve, stove_heat, thermostat
from heating.plan import blocks, parse_open_meteo

HOURS = (np.arange(24) + 6) % 24


@pytest.fixture(scope="module")
def d():
    return load()


def test_weather_is_aligned_to_local_time(d):
    t = d["temp"].groupby(d.index.tz_convert(TZ).hour).mean()
    assert 4 <= t.idxmin() <= 7 and 13 <= t.idxmax() <= 16


def test_no_kwh_lost_in_loading(d):
    raw = sum(pd.read_csv(f)["kwh"].sum() for f in (
        "data/UsageData-01_01_2022-11_26_2024-clean.csv", "data/UsageData-11_27_2024-03_31_2026-clean.csv"))
    assert d["kwh"].sum() == pytest.approx(raw, rel=1e-3)


def test_history_features_do_not_see_the_future(d):
    d = d.loc["2026-01"].copy()
    before = features(d)
    cut = pd.Timestamp("2026-01-20", tz=TZ)
    d.loc[d.index >= cut, "kwh"] = 99.0
    after = features(d)
    safe = before["date"] < pd.Timestamp("2026-01-20") + pd.Timedelta(days=LAG_DAYS)
    cols = ["kwh_day", "hdh_day", "kwh_week", "hdh_week", "kwh_hour", "kwh_hour_week"]
    pd.testing.assert_frame_equal(before.loc[safe, cols], after.loc[safe, cols])


def test_energy_balance_and_comfort():
    cfg, t = load_config(), np.full(24, -10.0)
    r = solve(t, np.zeros(24), HOURS, cfg)
    h = cfg["house"]
    prev = np.r_[(cfg["comfort"]["usual"] - 32) / 1.8, r["tin"][:-1]]
    ua_per_c = h["ua_btu_per_h_per_f"] * 1.8
    stored = ua_per_c * h["time_constant_h"] * (r["tin"] - prev)
    assert np.allclose(stored, r["heat"] + h["internal_gain_btu_per_h"] - ua_per_c * (prev - t), atol=1)
    assert c2f(r["tin"]).min() >= cfg["comfort"]["asleep"][0] - 1e-6
    assert r["cost"] <= hold(t, np.zeros(24), HOURS, cfg)["cost"]


def test_stove_used_when_cold_not_when_mild():
    cfg = load_config()
    assert optimize(np.full(24, -18.0), np.zeros(24), HOURS, cfg)[3] > 0
    assert optimize(np.full(24, 10.0), np.zeros(24), HOURS, cfg)[3] == 0


def test_stove_shape_and_blocks():
    q = stove_heat(24, 10, 6, load_config())
    assert q[:10].sum() == 0 and q[10] < q[11] and q[17] > 0 and q[18] == 0
    assert blocks([22, 23, 0], [66, 66, 65]) == [[22, 24, 66], [0, 1, 65]]


def test_open_meteo_parsing():
    w = parse_open_meteo({"hourly": {"time": [1768737600], "temperature_2m": [-5.0],
        "relative_humidity_2m": [80], "wind_speed_10m": [10.0], "cloud_cover": [50]}})
    assert w["cloud"].iloc[0] == 0.5 and str(w.index.tz) == "UTC"


def test_thermostat_is_not_raised_while_coasting_down_from_the_stove():
    cfg = load_config()
    r = solve(np.full(24, -10.0), np.zeros(24), HOURS, cfg, stove_heat(24, 3, 13, cfg))
    falling = np.diff(r["tin"], prepend=20.0) < 0
    assert thermostat(r, HOURS, cfg)[falling].max() <= cfg["comfort"]["usual"]


def test_rates_and_breakeven():
    cfg = load_config()
    assert marginal_price(cfg, 1, "seasonal_heat_pump") < marginal_price(cfg, 1) < marginal_price(cfg, 7, "seasonal_heat_pump")
    be = breakeven_f(cfg)
    cfg["prices"]["electricity"] = marginal_price(cfg, 1, "seasonal_heat_pump")
    assert breakeven_f(cfg) < be   # cheaper power makes wood worthwhile only in deeper cold


def test_tighter_house_wastes_more_stove_heat():
    from heating.sensitivity import evaluate
    days = [(np.full(24, -8.0), np.zeros(24), HOURS)]
    leaky, tight = load_config(), load_config()
    tight["house"].update(ua_btu_per_h_per_f=150, time_constant_h=100.0)
    a, b = evaluate(leaky, days), evaluate(tight, days)
    assert b["used"] < a["used"] and b["every_night"] < a["every_night"]
