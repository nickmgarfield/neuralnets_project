"""Load meter + weather on one UTC hourly index, and build forecast features.

Differs from ../data_loader.py in two ways:
  * Meteostat times are UTC; the original loader joins them to local meter time,
    which shifts the weather 4-5 hours.
  * Meter labels mark the END of each hour (visible at the DST changes), so they
    are moved back to the start of the hour.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/New_York"
DATA = Path(__file__).resolve().parent.parent / "data"
HOUR = pd.Timedelta(hours=1)
# Forecasting any 24 h window touches tomorrow, so only use meter data from
# two or more calendar days before the hour being predicted.
LAG_DAYS = 2

WEATHER = ["temp", "t6", "t24", "wspd", "rhum", "sun", "sun6", "hour", "dow", "month"]
HISTORY = ["kwh_day", "hdh_day", "kwh_week", "hdh_week", "kwh_hour", "kwh_hour_week"]


def load_meter() -> pd.Series:
    """Every data/UsageData-*.csv with timestamp,kwh columns, so new exports just drop in."""
    parts = []
    for f in sorted(DATA.glob("UsageData-*.csv")):
        d = pd.read_csv(f)
        if d["timestamp"].str.contains(r"[+-]\d\d:\d\d$").all():   # has a UTC offset
            i = pd.to_datetime(d["timestamp"], utc=True) - HOUR
        else:                                                     # plain local time
            i = (pd.to_datetime(d["timestamp"]) - HOUR).dt.tz_localize(
                TZ, ambiguous="infer", nonexistent="shift_backward").dt.tz_convert("UTC")
        parts.append(pd.Series(d["kwh"].to_numpy(), pd.DatetimeIndex(i)))
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index().rename("kwh")


def load_weather() -> pd.DataFrame:
    files = sorted(DATA.glob("meteorological_observations_*.csv"))
    m = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in files]).set_index("time")
    m = m.tz_localize("UTC")
    m = m[~m.index.duplicated()].sort_index()
    m["cloud"] = m["cldc"].clip(0, 8) / 8
    return m[["temp", "wspd", "rhum", "cloud"]]


def load() -> pd.DataFrame:
    k = load_meter()
    idx = pd.date_range(k.index[0], k.index[-1], freq="h")
    d = load_weather().reindex(idx).interpolate(limit=6)
    d["kwh"] = k.reindex(idx)
    return d


def sunshine(index, cloud, lat, lon):
    """0-1 sun strength: solar elevation dimmed by cloud cover (Kasten-Czeplak)."""
    hour = index.hour + 0.5
    dec = np.radians(23.44) * np.sin(2 * np.pi * (index.day_of_year - 81) / 365.25)
    ha = np.radians(15 * (hour - 12) + lon)
    lat = np.radians(lat)
    elev = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return np.clip(elev, 0, 1) * (1 - 0.75 * np.nan_to_num(cloud, nan=0.5) ** 3.4)


def features(d: pd.DataFrame, lat=44.5, lon=-69.0) -> pd.DataFrame:
    """d: UTC hourly temp (C), wspd (km/h), rhum, cloud (0-1), kwh (NaN where unknown)."""
    x = d.copy()
    local = x.index.tz_convert(TZ)
    x["hour"], x["dow"], x["month"] = local.hour, local.day_of_week, local.month
    x["date"] = local.normalize().tz_localize(None)
    x["sun"] = sunshine(x.index, x["cloud"].to_numpy(), lat, lon)
    x["t6"], x["t24"] = x["temp"].rolling(6).mean(), x["temp"].rolling(24).mean()
    x["sun6"] = x["sun"].rolling(6).mean()

    hdh = (16 - x["temp"]).clip(lower=0).where(x["kwh"].notna())
    day = pd.DataFrame({"k": x["kwh"], "h": hdh}).groupby(x["date"]).mean()
    day = day.asfreq("D").shift(LAG_DAYS)
    week = day.rolling(7, min_periods=4).mean()
    x["kwh_day"], x["hdh_day"] = x["date"].map(day["k"]), x["date"].map(day["h"])
    x["kwh_week"], x["hdh_week"] = x["date"].map(week["k"]), x["date"].map(week["h"])

    grid = x.pivot_table(index="date", columns="hour", values="kwh", dropna=False).asfreq("D").shift(LAG_DAYS)
    key = pd.MultiIndex.from_arrays([x["date"], x["hour"]])
    x["kwh_hour"] = grid.stack().reindex(key).to_numpy()
    x["kwh_hour_week"] = grid.rolling(7, min_periods=4).mean().stack().reindex(key).to_numpy()
    return x
