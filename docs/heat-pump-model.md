# A heat pump model you can check

*How `model/heat_pump.py` predicts heating COP, what it was tested against, and where it fails.*

## Summary

The model predicts the electricity an air-source heat pump needs to deliver a given amount of
heat, from outdoor temperature, indoor temperature, load and indoor airflow. It solves a
vapour-compression cycle with five constants per unit. We calibrated and tested it on 218
steady lab tests of 13 variable-speed configurations, from +64 °F to −15 °F (18 to −26 °C),
published by two U.S. national labs.

We aimed for 5% COP error. **We got there for the typical test, but not for the average one.**

| What the model knows about the unit | Tests | Median error | Mean error | RMS error | Within 5% |
|---|---|---|---|---|---|
| Its other lab tests (held-out) | 218 | **4.1%** | 6.0% | 9.1% | 59% |
| Three rating points | 53 | **2.5%** | 6.1% | 9.8% | 70% |
| Nothing (generic constants) | 218 | **8.8%** | 11.4% | 15.0% | 33% |

- **Calibrate it.** On the same 53 tests, three rating points cut the median error from 11.1%
  to 2.5%.
- **Physics beat machine learning.** A Gaussian process given the same inputs and splits had
  a 13.3% RMS error against 9.1%.
- **A few tests dominate what is left.** Ten of the 218 account for 55% of the squared error.
  Several of those disagree with a near-identical test of the same unit.

These are steady-state lab results. Installed performance will usually be lower (see
[Limits](#limits)).

## The model

Everything scales with Q_r, the unit's maximum output at 47 °F (8.3 °C).

1. **Indoor coil.** Effectiveness-NTU with the refrigerant side isothermal. Low airflow forces
   a hotter condenser, which costs work.

       UA = indoor_ua · Q_r · √(airflow fraction)
       T_cond = T_in + Q / (C_air (1 − exp(−UA / C_air)))

2. **Outdoor coil.** Outdoor airflow is rarely reported, so one conductance stands for the
   coil, fan and refrigerant side.

       T_evap = T_out − (Q − W_c) / (outdoor_ua · Q_r)

3. **Refrigerant flow** follows from an energy balance on the indoor coil. Properties are for
   R-410A with 5 K superheat and 5 K subcooling.

       m = (Q − W_c) / (h_suction − h_liquid)

4. **Compressor.** Ideal work, multiplied by a loss that grows with pressure ratio r.

       W_c = m · w_ideal · work_factor · (1 + pressure_loss · (r / 6)³)

5. **Fans and electronics.** A constant, `standby_power` · Q_r.

W_c appears on both sides, so steps 2 to 4 are iterated until it settles. A year of hourly values
takes under 0.1 s. Property polynomials match [CoolProp](https://doi.org/10.1021/ie4033999)
within 0.5%, so CoolProp is needed only to regenerate or test them.

### Why the pressure ratio term is there

The first version had no step 4 loss. It missed cold tests in warm rooms by up to 34%. Tests
that report compressor speed suggest why: refrigerant moved per revolution falls away once the
pressure ratio passes about 4 or 5.

![Flow per revolution against pressure ratio](figures/flow.png)

That fits gas in the compressor re-expanding or leaking back, then being compressed again. It
is an inference, because the coil temperatures in this figure come from the model, not from
sensors. Adding the term cut held-out RMS error from 12.1% to 9.1%. The cube is empirical: powers
from 2 to 5 gave 9.3 to 11.1%. Terms for compressor speed and friction didn't help and were
removed.

![COP against outdoor temperature at three loads](figures/map.png)

## The data

`model/data/lab_heating_tests.csv` holds 255 transcribed tests: 218 steady ones, and 37 marked
unsteady that are not used for fitting.

| Source | Units | Steady tests | Notes |
|---|---|---|---|
| [ORNL/TM-2021/2029](https://doi.org/10.2172/1905425) | 9 configurations, brands not named | 102 | COP includes the indoor fan |
| [NREL/TP-5500-80802](https://www.nrel.gov/docs/fy22osti/80802.pdf) | Carrier 25VNA0, 5 ton | 41 | "Gross" COP, adjusted by the authors to sea level |
| [NREL/TP-5500-52175](https://doi.org/10.2172/1219231) | Fujitsu 12RLS, Mitsubishi FE12NA | 66 | Excludes the indoor fan |
| [ORNL/TM-2024/3515](https://www.osti.gov/servlets/purl/2441057) | Rheem cold-climate challenge unit | 9 | COP includes the indoor fan |

Things to know before reusing it:

- **The labs define COP differently.** We did not convert them. `standby_power` absorbs the
  difference, so don't compare that constant between sources.
- **Unsteady tests are frosting or defrosting,** plus one undercharged unit and one test its
  authors flag as set up wrongly. No other test was dropped, however badly it fits.
- **Transcription check.** We recomputed COP from the printed heat and power for every
  ORNL/TM-2021/2029 row. All agreed with the printed COP within 1.2%.
- **Fujitsu outdoor temperatures are estimates.** The sensor failed. We applied the chamber
  offset the report describes.
- **ORNL-7a and 7b share an outdoor unit,** and ORNL-6 and 7a share an indoor unit, so the 13
  configurations are not fully independent.

## How it was tested

Errors are ln(predicted COP / measured COP), which is close to a percentage error when small.

**Calibration.** Each constant starts from the 13-unit median and moves only as far as the
unit's data justify (a prior on the log of each constant, with Student-t errors so one odd test
can't drag the fit).

**Held-out.** For each unit we recomputed the generic constants without it, then left out one
operating condition at a time, calibrated on the rest, and predicted the one left out.
Repeats at matching conditions were left out together.

**Three-point.** Same, but calibrated only on maximum output at 47 °F and 17 °F and minimum
output at 47 °F. Ten units had all three.

**Generic.** The unit is never seen at all.

![Share of tests within a given error](figures/errors.png)

![Mean held-out error by unit](figures/by_unit.png)

**A blind check.** [Marsik et al. (2023)](https://doi.org/10.3390/su15031880) tested four other
units in Alaska. We digitised 93 points from their Figure 4, which doesn't say which unit is
which. Generic constants, with nothing fitted to these points, give a 9.7% median error, 12.9%
RMS and a −1.4% bias. The authors' own equation, which was fitted to their data, gives a 5.8% median and
13.7% RMS on the same points. (An earlier version of our
model was fitted to this data, so we had seen it, but it was not used to build this one.)

### Why not under 5% across the board?

Pairs of matching tests on one unit typically differ by 2 to 3%, so 5% is not out of reach in
principle. Three things stand in the way:

- **Tests that contradict each other.** One ORNL unit at 5 °F and the same compressor speed
  delivered 23,189 Btu/h in one test and 18,713 in another. Another scored a COP of 3.61, then
  2.47, at similar output. No smooth function of these inputs fits both.
- **State the reports don't give us,** such as outdoor fan speed, expansion valve position,
  refrigerant charge and frost.
- **Extrapolation.** With three rating points, the worst misses are at 5 °F and below, colder
  than any calibration point.

A learned correction on top of the physics didn't help (9.4% RMS), so we stopped there. More
flexibility would be fitting noise.

## Limits

- **You supply the capacity curve.** The model takes heat delivered as an input. It predicts
  the electricity, not how much heat a unit can make. At about −5 °F, units ran from 27% to 97%
  of their 47 °F output. The built-in curve is an average of four units read from a graph.
  Replace it with yours.
- **Frost is a rough correction.** In 22 tests in damp air at 34 to 35 °F, COP was a median 7.5%
  below the frost-free prediction. In near-saturated air it was 14% (7 tests). We
  use 7.5% near freezing, fading to 3% at 14 °F, the average from
  [seven field sites](https://docs.nlr.gov/docs/fy15osti/63913.pdf). Humidity is not an input.
- **Cycling is one average number** from two tests. It applies below minimum output.
- **Expect optimism in a real house.** Those seven sites averaged seasonal COPs of 1.1 to 2.3.
  Their authors point to low airflow, poor siting and setback recovery.
- **Very cold with a warm room is still a weak spot.** At 0 °F outdoors and 76 °F indoors the
  Carrier's COP is over-predicted by 22 to 23%.
- **R-410A only.** Newer R-32 and R-454B units would need new property fits and testing.
- **The form was chosen on this data.** The split protects the constants, not our choice of
  equations, so expect new units to do slightly worse than the held-out numbers.

## Using and reproducing it

```python
from model import HeatPump

hp = HeatPump(max_heat_kw=6.0, capacity_t_c=(-25, -15, -8.3, 8.3), capacity_x=(0.5, 0.7, 0.8, 1.0))
hp = hp.calibrated(t_out_c=[8.3, -8.3, 8.3], heat_kw=[6.0, 4.8, 1.5], cop=[3.4, 2.5, 4.6])
hp.operate(load_kw=3.0, t_out_c=-12)
```

The numbers above are placeholders; use your submittal's. Use points at 47 °F and at 17 °F or below,
and skip 35 °F ratings, which include frost.

    python -m model.calibrate      # refit all 13 units and the generic constants, seconds
    python -m model.validate       # every accuracy number above, about 1 min on four cores
    python -m docs.make_figures    # the figures (needs the dev dependencies)
    python -m pytest tests

The comparisons made while choosing the model (no pressure loss term, other powers, extra terms,
learned correction) came from exploratory scripts that are not in the repo.

The best contribution is more data: another unit's tests with heat, power, airflow and both
temperatures, added to `lab_heating_tests.csv`. A unit that breaks the model is worth more than
one that fits.
