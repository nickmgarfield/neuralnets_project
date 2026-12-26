"""Plan the next 24 hours.

    python -m heating.plan --date 2026-01-24          replay a past day (from 6 am)
    python -m heating.plan --lat 44.xx --lon -69.xx   live, using the Open-Meteo forecast

HOUSE_LAT / HOUSE_LON environment variables also work, which keeps your location out of git.
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .data import HISTORY, TZ, features, load
from .model import fit_predict
from .physics import breakeven_f, c2f, hold, load_config, optimize, solve, stove_heat, thermostat


def parse_open_meteo(payload):
    h = payload["hourly"]
    return pd.DataFrame({
        "temp": h["temperature_2m"], "rhum": h["relative_humidity_2m"], "wspd": h["wind_speed_10m"],
        "cloud": np.array(h["cloud_cover"], float) / 100},
        index=pd.to_datetime(h["time"], unit="s", utc=True)).astype(float)


def fetch_weather(lat, lon):
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "past_days": 14, "forecast_days": 3,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover",
        "timeformat": "unixtime", "timezone": "UTC"})
    with urllib.request.urlopen("https://api.open-meteo.com/v1/forecast?" + q, timeout=30) as r:
        return parse_open_meteo(json.load(r))


def clock(h):
    return f"{(h % 24 + 11) % 12 + 1}{'am' if h % 24 < 12 else 'pm'}"


def blocks(hours, values):
    """Merge equal consecutive values into (start hour, end hour, value)."""
    out = []
    for h, v in zip(hours, values):
        if out and out[-1][2] == v:
            out[-1][1] = h + 1
        else:
            out.append([h, h + 1, v])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="replay a past day, YYYY-MM-DD")
    ap.add_argument("--lat", default=os.environ.get("HOUSE_LAT"))
    ap.add_argument("--lon", default=os.environ.get("HOUSE_LON"))
    ap.add_argument("--stove", help="force a window, e.g. 16-22, or 'none'")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    month = pd.Timestamp(a.date).month if a.date else pd.Timestamp.now(TZ).month
    cfg = load_config(a.config, month)
    d = load()
    if a.date:
        start = pd.Timestamp(f"{a.date} 06:00", tz=TZ).tz_convert("UTC")
    elif a.lat and a.lon:
        start = pd.Timestamp.now("UTC").ceil("h")
        w = fetch_weather(a.lat, a.lon)
        d = w.combine_first(d).reindex(columns=d.columns).asfreq("h")
    else:
        ap.error("give --date for a replay, or --lat and --lon for a live plan")

    x = features(d, cfg["house"]["latitude_sun"], cfg["house"]["longitude_sun"])
    day = x[start : start + pd.Timedelta(hours=23)]
    if len(day) < 24 or day["temp"].isna().any():
        ap.error("no complete weather for that window")
    fresh = day[HISTORY].notna().all().all()
    # Train only on what was known when the plan was made.
    known = x[x["date"] < (start.tz_convert(TZ) - pd.Timedelta(days=1)).normalize().tz_localize(None)]
    kwh = fit_predict(known, day, use_history=fresh)

    t, sun, hours = day["temp"].to_numpy(), day["sun"].to_numpy(), day["hour"].to_numpy()
    none, best, i, length = optimize(t, sun, hours, cfg)
    if a.stove == "none":
        best, i, length = none, None, 0
    elif a.stove:
        s, e = map(int, a.stove.split("-"))
        i, length = int(np.where(hours == s)[0][0]), e - s
        best = solve(t, sun, hours, cfg, stove_heat(24, i, length, cfg))
    base = hold(t, sun, hours, cfg)
    if best is None or base is None:
        print("The model can't hold your comfort limits in this weather. Check max_heat_btu_per_h and ua_btu_per_h_per_f.")
        return

    print(f"\n{start.tz_convert(TZ):%A %b %-d, %-I %p} + 24 h   outside {c2f(t.min()):.0f} to {c2f(t.max()):.0f} F")
    print(f"\nELECTRICITY FORECAST (from your meter history): {kwh.sum():.0f} kWh, ${kwh.sum() * cfg['prices']['electricity']:.2f}")
    if not fresh:
        print("  No recent meter data, so this uses weather only and is less accurate.")
    if a.date and day["kwh"].notna().all():
        print(f"  Actually used: {day['kwh'].sum():.0f} kWh")

    print("\nSTOVE")
    if length:
        print(f"  Light at {clock(hours[i])}, burn until about {clock(hours[i] + length)}, "
              f"{round(length / cfg['stove']['interval_h'])} loads of {cfg['stove']['pieces']}.")
    else:
        print("  Skip it on cost. Burn if you want the comfort.")
    be = breakeven_f(cfg)
    print("  Wood breaks even with the heat pumps " + ("at any temperature" if be == np.inf else
          "at no temperature on this rate" if be == -np.inf else f"at about {be:.0f} F outside") +
          ", if none of its heat is wasted.")

    print("\nTHERMOSTATS")
    for h0, h1, v in blocks(hours, thermostat(best, hours, cfg)):
        print(f"  {clock(h0):>4} - {clock(h1):<4}  {v} F")
    if length:
        print(f"  While the stove burns, that is the setting for the rooms it heats. Leave the others at {cfg['comfort']['usual']} F.")
    print(f"  Expected house temperature: {c2f(best['tin']).min():.0f} to {c2f(best['tin']).max():.0f} F")

    print("\nMODELED HEATING COST (physics estimate, not a measurement)")
    rows = [(f"Hold {cfg['comfort']['usual']} F, no stove", base)]
    if none:
        rows.append(("Best setpoints, no stove", none))
    if length:
        held = hold(t, sun, hours, cfg, best["stove"])
        if held:
            rows.append((f"Hold {cfg['comfort']['usual']} F + this stove run", held))
        rows.append(("Best setpoints + stove", best))
    for name, r in rows:
        print(f"  {name:28s} {r['elec'].sum():5.1f} kWh   ${r['cost']:.2f} including wood")


if __name__ == "__main__":
    main()
