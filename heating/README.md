# 24-hour heating planner

Forecasts tomorrow's electricity from weather and recent meter data, then suggests
thermostat settings and a stove window. You make the changes by hand.

    python -m heating.plan --date 2026-01-24           # replay a past day
    python -m heating.plan --lat 44.xx --lon -69.xx    # live forecast (Open-Meteo)
    python -m heating.plan --date 2026-01-24 --stove 16-22   # price a specific burn
    python -m heating.rates                            # CMP rates compared on your usage
    python -m heating.sensitivity                      # house size x insulation: does the stove pay?
    python -m heating.backtest                         # forecast accuracy, about 1 min
    python -m pytest tests

Run from the repo root. Live mode sends the coordinates you give it to Open-Meteo.

## What is measured and what is assumed

**Forecast: measured.** Tested on nine heating-season months it was not trained on,
using actual (not forecast) weather. Average miss about 11 kWh on a 65 kWh day.

**Plan: physics with assumed numbers.** The meter sees the whole house, so it can't
separate heat pumps, stove and appliances. Edit `house.toml`; the entries marked
ASSUMED are generic. Dollar savings are model estimates until checked.

## Making it yours

1. Export meter data since March 2026 to `data/UsageData-<dates>.csv` (`timestamp,kwh`,
   same hour-ending labels as the existing files). Without it, the live forecast uses weather only.
2. Set `rate` in `house.toml` if you change CMP plans, and check prices each January and July.
   Weigh ten typical splits and set `lb_per_piece`; it sets both stove heat and wood cost.
3. Keep `data/house_log.csv`: stove times, setpoints, indoor temperature at 6am and 10pm.
4. Coast test: on a cold, still night above 20 F with no stove, turn the heat pumps off for
   3 hours and note indoor temperature at the start and end. Then
   `time_constant_h = 3 / ln((start - outside) / (end - outside))`.
   Stop if any room nears 58 F or pipes could be at risk. This reads a little high,
   because people and appliances add heat during the test.
