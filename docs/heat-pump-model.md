# Predicting Heat Pump Output and Electricity Use in Cold Weather

## BLUF

We built an open-source model that predicts how much heat an air-source heat pump delivers and how much electricity it uses, for a given outdoor temperature and load. Against published laboratory measurements it had not been fitted to, it predicts heat output with a typical (median) error of 3% and efficiency within 4%.

That accuracy requires calibrating the model to the specific heat pump. Three laboratory test points were enough. Manufacturer-declared ratings were less consistent and helped much less. Uncalibrated, the typical efficiency error is 8%. Knowing only the brand does not help.

The model represents steady operation in a laboratory. Installed systems usually perform worse.

## Introduction

A heat pump's efficiency is its coefficient of performance (COP): heat delivered divided by electricity consumed. COP is not a fixed property of the machine. It falls as the weather gets colder, because the compressor must lift heat across a larger temperature difference. In modern variable-speed units it also depends on load, because running the compressor slowly lets the heat exchangers work closer to the air temperature.

![COP against outdoor temperature at three loads](figures/map.png)

*Figure 1. Modelled COP of a typical 6 kW (20,000 Btu/h) unit. The bend near freezing is the effect of frost on the outdoor coil.*

Maximum heat output falls in cold weather too, just as a building needs the most heat. Sizing equipment, estimating running cost and deciding when to use backup heat all require both quantities at conditions a data sheet does not list. Data sheets typically give a handful of points at 47, 17 and 5 °F (8, −8 and −15 °C).

This paper describes a physics-based model that fills in the rest, and reports how accurate it is. We set a target of 5% error, and also asked whether one set of constants could serve all heat pumps, or at least all those of one brand.

## Methods

### Model

The model solves a steady vapour-compression refrigeration cycle. Refrigerant evaporates in the outdoor coil, absorbing heat. The compressor raises its pressure, and it condenses in the indoor coil, releasing that heat plus the compressor work.

**Coils.** Heat moves only if the refrigerant is colder than the outdoor air and hotter than the indoor air. The size of each gap depends on the heat transferred and the coil's conductance, $UA$:

```math
T_{evap} = T_{out} - \frac{Q - W}{UA_{out}}
\qquad
T_{cond} = T_{in} + \frac{Q}{C_{air}\left(1 - e^{-UA_{in}/C_{air}}\right)}
```

$Q$ is the heat delivered, $W$ is compressor power and $C_{air}$ is the heat capacity rate of the indoor airflow. Lower airflow raises the condensing temperature and the compressor work.

**Compressor.** An energy balance gives the refrigerant flow, $\dot m$. The power is the ideal (isentropic) work, $w_{ideal}$, times a loss factor that grows with the pressure ratio, $r$:

```math
W = \dot m \, w_{ideal} \, a \left[1 + b\left(\frac{r}{6}\right)^3\right]
```

The pressure ratio term matters most in cold weather. In the test data, the refrigerant pumped per compressor revolution drops noticeably above a ratio of about 4 (Figure 2), which is consistent with gas leaking back or re-expanding inside the compressor. The cubic form is empirical.

![Refrigerant flow per revolution against pressure ratio](figures/flow.png)

*Figure 2. Refrigerant flow per compressor revolution, after correcting for gas density. Pressures are inferred using the model, not measured.*

**Speed.** Compressor speed follows from the volume of gas it must move, with a similar loss term. Given a load, the model returns the speed and electricity needed. Given a speed, it returns the heat and electricity. Fans and electronics add a constant power draw.

**Maximum output.** The top compressor speed is set by the manufacturer's controls, so it cannot be derived from physics. The model infers it from the maximum outputs on the data sheet, interpolates between them, and holds speed constant in colder weather.

Six constants describe a unit: the two coil conductances, the loss coefficients $a$ and $b$, the equivalent speed loss, and the constant power draw. Refrigerant properties are for R-410A, from CoolProp [1].

### Data

We compiled 218 steady-state heating tests of 13 heat pump configurations from four laboratory reports, covering 64 °F down to −15 °F (18 to −26 °C).

| Source | Equipment | Tests |
|---|---|---|
| Oak Ridge National Laboratory [2] | 9 configurations, makers anonymous | 102 |
| National Renewable Energy Laboratory [3] | Fujitsu 12RLS, Mitsubishi FE12NA | 66 |
| National Renewable Energy Laboratory [4] | Carrier 25VNA0 | 41 |
| Oak Ridge National Laboratory [5] | Rheem cold-climate unit | 9 |

Compressor speed was reported for 10 of the 13, giving 143 tests of heat output at a known speed. The laboratories differ on whether COP includes the indoor fan. The constant power term absorbs this within each unit, but its value should not be compared between sources.

To study brands we used manufacturer-declared ratings for 251 outdoor units from the Northeast Energy Efficiency Partnerships (NEEP) list of March 2018 [6]. These were not used to measure accuracy, because some are engineering estimates and not test results.

### Calibration and validation

Each unit's constants start at the median of all units and move only as far as its own data justify, so a few points are enough. We measured error in three situations:

- **Calibrated.** Fit the unit on its other tests, then predict the test left out. Repeats of a condition are left out together.
- **Three points.** Fit only on maximum output at 47 and 17 °F and minimum output at 47 °F, then predict the unit's remaining tests. Ten units had all three points.
- **Uncalibrated.** Use the median constants of the other 12 units.

## Results

### Accuracy

| Prediction | Situation | Tests | Median error | Mean error | Within 5% |
|---|---|---|---|---|---|
| Heat output at a known speed | Calibrated | 143 | 2.9% | 4.6% | 73% |
| Electricity at a known speed | Calibrated | 143 | 3.9% | 5.0% | 62% |
| COP at a known load | Calibrated | 218 | 4.2% | 6.0% | 56% |
| COP at a known load | Three points | 53 | 3.0% | 5.7% | 70% |
| COP at a known load | Uncalibrated | 218 | 8.4% | 11.2% | 30% |

Heat output meets the 5% target on average. COP meets it for the median test but not the mean. The three-point row covers fewer units and tests, so it should not be read as better than full calibration.

![Predicted against measured heat output](figures/heat.png)

*Figure 3. Heat output predicted from compressor speed, for tests left out of the fit.*

Eight of the 13 units average under 5% COP error (Figure 4). Much of the remainder comes from a few tests: ten of the 218 contribute 54% of the total squared error. Some of these conflict with other tests of the same unit. One unit delivered 23,189 Btu/h in one test and 18,713 Btu/h in another at the same temperature and compressor speed. No model using these inputs could match both.

![Mean COP error by unit](figures/by_unit.png)

*Figure 4. Mean COP error when each test is left out in turn.*

Two comparisons put these figures in context. A machine learning model (Gaussian process) with the same inputs and tests had a mean COP error of 9.0%, against 6.0% for the physics model. On an independent set of 93 measurements of four units in Alaska [7], the uncalibrated model had a median error of 10.9%, in line with the uncalibrated result above.

### Colder than the data sheet

We gave the model each unit's maximum output at 47 and 5 °F and predicted its maximum at −4 to −15 °F. Over 14 laboratory tests, the median error was 5%. Extending a straight line through the same two points gave 17%.

On 60 manufacturer-declared ratings between 0 and −22 °F, the advantage was smaller. The model's median error was 7.8% against 6.8% for the straight line, though its mean error was lower (11% against 15%).

### Differences between units and brands

Most of the uncalibrated error reflects real differences between machines. Fitting each unit individually removes 70% of the squared error.

Brand does not capture those differences. Among ductless units on the NEEP list, brand accounts for only 11 to 34% of the variation in COP and cold-weather output. The rest lies between models of the same brand (Figure 5). Predicting a unit from others of its brand gave a median COP error of 11.0%, against 11.6% using all units of its type, and did not reduce the squared error.

![Declared COP at 5 °F by brand](figures/brands.png)

*Figure 5. Declared COP at 5 °F and maximum output for ductless units. The list only admits units with a COP of at least 1.75, so weaker products are missing and brand differences may be understated.*

Maximum output varies even more. At 5 °F, the middle 80% of units deliver between 47% and 87% of their 47 °F output.

## Conclusions

**A calibrated physics model predicts heat output to within 5% on average, and COP to within 5% in the typical case.** Inconsistencies in the test data account for part of the remaining COP error.

**Calibrate to the model number, not the brand.** In the laboratory data, three test points cut the median COP error from 10.7% to 3.0% on the same 53 tests. Declared ratings are less consistent, and on the NEEP list three points gave almost no improvement, so measured data is preferable where it exists.

**Always supply the unit's maximum output in cold weather.** It varies too much between products for a default to be reliable.

The main limitations are:

- **Installed performance.** Seven monitored homes averaged seasonal COPs of 1.1 to 2.3 [8], below what laboratory results suggest. The authors point to low airflow, poor siting and recovery from thermostat setbacks.
- **Frost.** The model applies a fixed average loss of about 5% near freezing. In tests the effect ranged from a 13% loss to a 14% gain in damp air, and humidity is not an input.
- **Cycling.** Below minimum compressor speed, the efficiency loss rests on two measurements.
- **Refrigerant.** Only R-410A equipment is covered. Newer R-32 and R-454B units need separate validation.
- **Model form.** The equations were chosen using the same data that validated them, so errors on new units may be somewhat higher than reported here.

The most useful next step is more laboratory data, especially from units the model predicts poorly.

The equations are in `model/cycle.py`, the interface is in `model/heat_pump.py`, and the test data is in `model/data/`. Running `python -m model.validate` reproduces the laboratory results, and `python -m model.makers` reproduces the brand study.

## References

1. Bell et al. (2014). Pure and pseudo-pure fluid thermophysical property evaluation and the open-source library CoolProp. *Ind. Eng. Chem. Res.* 53(6). https://doi.org/10.1021/ie4033999
2. Munk and Gehl (2022). *Cold Climate Heat Pump Evaluation*. ORNL/TM-2021/2029. https://doi.org/10.2172/1905425
3. Winkler (2011). *Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA Mini-Split Heat Pumps*. NREL/TP-5500-52175. https://doi.org/10.2172/1219231
4. Shoukas et al. (2022). *Performance Assessment of High Efficiency Variable Speed Air-Source Heat Pump in Cold Climate Applications*. NREL/TP-5500-80802. https://www.nrel.gov/docs/fy22osti/80802.pdf
5. Kowalski and Munk (2024). *Residential Cold Climate Heat Pump Technology Challenge (Rheem)*. ORNL/TM-2024/3515. https://www.osti.gov/servlets/purl/2441057
6. NEEP (2018). *Cold Climate Air-Source Heat Pump Specification Product Listing*. https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx
7. Marsik et al. (2023). Empirical study of the effect of thermal loading on the heating efficiency of variable-speed air source heat pumps. *Sustainability* 15(3), 1880. https://doi.org/10.3390/su15031880
8. Williamson and Aldrich (2015). *Field Performance of Inverter-Driven Heat Pumps in Cold Climates*. https://docs.nlr.gov/docs/fy15osti/63913.pdf
