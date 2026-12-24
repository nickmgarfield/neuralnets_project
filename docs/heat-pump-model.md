# A heat pump model you can check

*How `model/heat_pump.py` predicts heat output and electricity use, what it was tested against,
and where it fails.*

## Summary

The model solves a vapour-compression cycle with six constants per unit. Give it a heating load
and it returns the electricity and compressor speed needed. Give it a speed and it returns the
heat and the electricity. We calibrated and tested it on 218 steady lab tests of 13 variable-speed
configurations, from +64 °F to −15 °F (18 to −26 °C), published by two U.S. national labs.

We aimed for 5% error. **Heat output got there. COP got there for the typical test, but not on
average.**

| Predicting | What the model knows about the unit | Tests | Median error | Mean error | RMS error | Within 5% |
|---|---|---|---|---|---|---|
| Heat, from speed | Its other lab tests | 143 | **2.9%** | 4.6% | 6.8% | 73% |
| Electricity, from speed | Its other lab tests | 143 | **3.9%** | 5.0% | 6.8% | 62% |
| COP, from heat | Its other lab tests | 218 | **4.2%** | 6.0% | 9.0% | 56% |
| COP, from heat | Three rating points | 53 | **3.0%** | 5.7% | 9.1% | 70% |
| COP, from heat | Nothing (generic constants) | 218 | **8.4%** | 11.2% | 14.4% | 30% |

- **Most of the generic model's error is differences between units.** Fitting each unit removes
  70% of its squared error, and a single better-or-worse multiplier per unit removes 57%.
- **Brand doesn't explain those differences.** Across 244 units, using a brand's own typical
  constants instead of everyone's changed the squared error by nothing measurable. Calibrate to the
  model, not the make.
- **Physics beat machine learning.** A Gaussian process given the same inputs and splits had a
  13.3% RMS COP error against 9.0%.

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

6. **Compressor speed.** Each revolution traps a fixed volume of suction gas, less a loss shaped
   like the one in step 4.

       speed ∝ m / density(T_evap) · (1 + flow_loss · (r / 6)³)

W_c appears on both sides of steps 2 to 4. The balance has exactly one root, found by a
bracketing solver. Speed rises steadily with Q, so going from speed to heat is a bisection. A year of
hourly values takes about half a second. Property polynomials match [CoolProp](https://doi.org/10.1021/ie4033999)
within 0.5%, so CoolProp is needed only to regenerate or test them.

**Maximum output** is the heat at the fastest speed the controls allow. That speed belongs to the
manufacturer's software, so it is an input: `with_capacity()` works it out from the maximum
heat outputs on a data sheet. Between those points it interpolates speed. Colder than the last one,
it holds speed constant and lets the physics set the heat.

### Why the pressure ratio losses are there

An early version had no such loss. It missed cold tests in warm rooms by up to 34%. Tests
that report compressor speed suggest why: refrigerant moved per revolution falls away once the
pressure ratio passes about 4 or 5.

![Flow per revolution against pressure ratio](figures/flow.png)

That fits gas in the compressor re-expanding or leaking back, then being compressed again. It
is an inference, because the coil temperatures in this figure come from the model, not from
sensors. In that version, adding the work term cut held-out RMS error from 12.1% to 9.1%. The cube is empirical: powers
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

**Calibration.** Compressor speed is used where the lab reported it (10 of 13 units). Each constant starts from the 13-unit median and moves only as far as the
unit's data justify (a prior on the log of each constant, with Student-t errors so one odd test
can't drag the fit).

**Held-out.** For each unit we recomputed the generic constants without it, then left out one
operating condition at a time, calibrated on the rest, and predicted the one left out.
Repeats at matching conditions were left out together.

**Three-point.** Same, but calibrated only on maximum output at 47 °F and 17 °F and minimum
output at 47 °F. Ten units had all three.

**Generic.** The unit is never seen at all.

**Heat and electricity from speed.** Same as held-out, for the 10 units with a reported speed.

![Share of tests within a given error](figures/errors.png)

![Mean held-out error by unit](figures/by_unit.png)

![Predicted against measured heat](figures/heat.png)

**Colder than the data sheet.** We gave the model a unit's maximum output at 47 °F and 5 °F only,
with generic constants, and predicted its maximum at −4 to −15 °F.

| Method | 14 lab tests: median | mean | 60 declared ratings: median | mean |
|---|---|---|---|---|
| This model, speed held constant | **4.8%** | 6.0% | 7.8% | **11.1%** |
| Straight line through the two coldest points | 16.7% | 17.2% | **6.8%** | 15.3% |
| Same heat as at 5 °F | 17.7% | 19.9% | 21.9% | 23.8% |

It is clearly better on lab measurements. On manufacturers' declared ratings (which also gave a 17 °F
point) it ties with a straight line at the median and has fewer large misses.

**A blind check.** [Marsik et al. (2023)](https://doi.org/10.3390/su15031880) tested four other
units in Alaska. We digitised 93 points from their Figure 4, which doesn't say which unit is
which. Generic constants, with nothing fitted to these points, give a 10.9% median error, 14.4%
RMS and a −4.6% bias. The authors' own equation, which was fitted to their data, gives a 5.8% median
and 13.7% RMS on the same points. (An earlier version of our
model was fitted to this data, so we had seen it, but it was not used to build this one.)

## Is it the brand?

One set of constants has to stand in for every manufacturer's compressor, coils and control
software. We asked how much of the resulting error comes from the make.

The lab data can't settle it, because only two manufacturers have more than one configuration. So we used
[NEEP's cold-climate heat pump list](https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx)
of March 2018, with declared heat and power at minimum, rated and maximum output for 849 products. Merging
indoor-unit pairings and rebadged twins, and dropping 8 implausible entries, left 251 outdoor units.

![Declared COP at 5 °F by brand](figures/brands.png)

- **Within ductless units, brand accounts for 11% to 34% of the variance** in declared COP and
  cold-weather output. The rest is between models of the same brand.
- **It doesn't improve predictions.** For the 244 units with at least three siblings, we predicted each
  one's COP without its own data:

| Constants used | Median error | Mean | RMS |
|---|---|---|---|
| Typical unit of its type (ducted or ductless) | 11.6% | 16.3% | 23.0% |
| Typical unit of its brand and type | 11.0% | 16.1% | 23.1% |

Knowing the brand made the squared error 0.4% worse (90% interval: 4.1% worse to 4.0% better), so the
package has no brand presets.

Three cautions. The numbers are declared, and NEEP says some are the maker's engineering data, not
standard tests. NEEP lists only units with a COP of at least 1.75 at 5 °F, so weak performers are missing, which could
hide some brand difference. And three rating points helped far less here than on lab data (11.5% median on
the other points), mostly because declared minimum-output figures are erratic: they vary by about 30% between units.

### Why not under 5% across the board?

Pairs of matching tests on one unit typically differ by 2 to 3%, so 5% is not out of reach in
principle. Three things stand in the way:

- **Tests that contradict each other.** One ORNL unit at 5 °F and the same compressor speed
  delivered 23,189 Btu/h in one test and 18,713 in another. Another scored a COP of 3.61, then
  2.47, at similar output. No smooth function of these inputs fits both.
- **State the reports don't give us,** such as outdoor fan speed, expansion valve position,
  refrigerant charge and frost.
- **Extrapolation.** Three rating points say little about conditions colder than any of them.

A learned correction on top of an earlier version didn't help (9.4% RMS against 9.1%), so we stopped there. More
flexibility would be fitting noise.

## Limits

- **Give it the unit's maximum heat.** The model predicts output at a known speed well, but the top speed is
  the manufacturer's choice. Among 251 units, the middle 80% deliver from 47% to 87% of their 47 °F
  output at 5 °F. The default is the median, so a generic unit's maximum could easily be off by 25%.
- **Frost is a rough correction.** In 22 tests in damp air at 34 to 35 °F, measured COP ranged from 13%
  below to 14% above the frost-free prediction, with a median 3% below. In near-saturated air it was 13% below
  (7 tests). We use 5% off COP and 4% off heat near freezing, fading to 3% at 14 °F, the COP average from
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

hp = HeatPump(max_heat_kw=6.0)
hp = hp.calibrated(t_out_c=[8.3, -8.3, 8.3], heat_kw=[6.0, 4.8, 1.5], cop=[3.4, 2.5, 4.6])
hp = hp.with_capacity(t_out_c=[8.3, -8.3, -15], heat_kw=[6.0, 4.8, 4.1])      # after calibrated()
hp.capacity(-20)                      # most heat it can make
hp.operate(load_kw=3.0, t_out_c=-12)  # heat, electricity, COP, shortfall
hp.at_speed(0.5, -12)                 # heat and electricity at half speed
```

The numbers above are placeholders; use your submittal's. Use points at 47 °F and at 17 °F or below,
and skip 35 °F ratings, which include frost.

    python -m model.calibrate      # refit all 13 units and the generic constants, seconds
    python -m model.validate       # the lab accuracy numbers, about 1 min on four cores
    python -m model.makers neep.xlsx   # the brand study; download the list first (link above)
    python -m docs.make_figures neep.xlsx    # the figures (needs the dev dependencies)
    python -m pytest tests

The comparisons made while choosing the model (no pressure loss term, other powers, extra terms,
learned correction) came from exploratory scripts that are not in the repo.

The best contribution is more data: another unit's tests with heat, power, airflow and both
temperatures, added to `lab_heating_tests.csv`. A unit that breaks the model is worth more than
one that fits.
