# Predicting the Heat Output and Electricity Use of Air-Source Heat Pumps in Cold Weather

## Bottom line up front (BLUF)

An air-source heat pump delivers less heat, and uses more electricity per unit of heat, as the weather gets colder. Data sheets report this at only a few temperatures. We built an open-source model that predicts both quantities at the temperatures and loads in between, and in colder weather. We tested it against published laboratory measurements.

Once calibrated to a specific heat pump, the model predicts heat output with a median error of 3% and efficiency with a median error of 4%, in tests withheld from the calibration. Without calibration, the median efficiency error is 8%. Knowing the brand does not reduce it, because products from one manufacturer differ almost as much as products from different ones.

Calibrate the model with test data for the exact product. Expect an installed system to do worse than the model predicts, because the model describes steady operation in a laboratory.

## Introduction

A heat pump heats a building by moving heat from the outdoor air to the indoor air. Its efficiency is the coefficient of performance (COP), the heat delivered divided by the electricity consumed, in the same unit. One kWh of electricity equals 3,412 Btu, so a COP of 3 means that it delivers 10,236 Btu of heat.

COP is not a fixed property of the machine. It falls in cold weather because the compressor must raise the heat through a larger temperature difference. It also depends on load, the rate at which the building needs heat. Most modern units vary the speed of their compressor to match the load, and at low speed less heat crosses each heat exchanger. The refrigerant can then operate closer to the air temperatures, which reduces the compressor's work. For a typical unit at 47 °F (8 °C), our model gives a COP of 5.0 at a quarter of maximum output and 3.7 at full output (Figure 1).

![COP rises with outdoor temperature and falls with load](figures/map.png)

*Figure 1. COP depends on load as well as temperature. The curves are model predictions for a typical unit that delivers at most 20,000 Btu/h at 47 °F. The bend near freezing is the effect of frost on the outdoor coil.*

Maximum heat output also falls in cold weather, just as the building needs the most heat. An engineer who sizes a system, estimates its running cost or decides when to use backup heat therefore needs both COP and maximum output across the whole range of winter conditions. Data sheets rarely provide this. They usually list a few points at 47, 17 and 5 °F (8, −8 and −15 °C), and often omit the performance at part load.

Can a simple physical model fill in the rest, and how much must it know about the particular machine? To find out, we modeled the refrigeration cycle with six adjustable constants and compared it with 218 laboratory tests. Our target was an error of 5%. The model meets that target for heat output on average, and for COP in the median test, but only when the constants are calibrated to the individual unit.

## Methods

### Refrigeration cycle model

The model represents a vapor-compression cycle in steady operation. Refrigerant evaporates in the outdoor coil and absorbs heat from the air. The compressor raises its pressure and temperature. The refrigerant then condenses in the indoor coil, where it releases the absorbed heat plus the work of compression.

The first step is to find the temperatures at which the refrigerant evaporates and condenses. Heat flows only if the refrigerant is colder than the outdoor air in one coil and hotter than the indoor air in the other, and a larger heat flow requires a larger difference:

```math
T_{evap} = T_{out} - \frac{Q - W}{UA_{out}}
\qquad
T_{cond} = T_{in} + \frac{Q}{C_{air}\left(1 - e^{-UA_{in}/C_{air}}\right)}
```

Here $T_{out}$ and $T_{in}$ are the air temperatures, $Q$ is the heat output and $W$ is the compressor power, so $Q - W$ is the heat drawn from outdoors. $UA_{out}$ and $UA_{in}$ are the thermal conductances of the coils. $C_{air}$ is the heat capacity rate of the indoor air, its mass flow times its specific heat. If the indoor fan slows down, $C_{air}$ falls, the condensing temperature rises and the compressor must work harder.

The second step is to find the compressor power. An energy balance on the refrigerant gives its mass flow, $\dot m$, and the two temperatures give the ideal (isentropic) work per kilogram, $w_{ideal}$. The actual power is larger:

```math
W = \dot m \, w_{ideal} \; a\left[1 + b\left(\frac{r}{6}\right)^3\right]
```

The ratio of condensing to evaporating pressure, $r$, rises as the outdoor temperature falls. The constants $a$ and $b$ describe the losses. In the median unit, 45% of the compressor's electricity becomes ideal work at a pressure ratio of 3, but only 28% at a ratio of 6. The cube is an empirical choice, and dividing by 6 only sets the scale of $b$.

The third step is to find the compressor speed, $N$, from the volume of refrigerant vapor that the compressor must draw in:

```math
N \propto \frac{\dot m}{\rho}\left[1 + c\left(\frac{r}{6}\right)^3\right]
```

The density of the vapor entering the compressor is $\rho$, and the constant $c$ describes flow that is lost inside the compressor. The laboratory tests show why the loss term is needed. Above a pressure ratio of about 4, the refrigerant delivered per revolution declines even after correction for density (Figure 2). Internal leakage and re-expansion of trapped vapor would both have this effect.

![Refrigerant flow per revolution declines at high pressure ratios](figures/flow.png)

*Figure 2. A compressor delivers less refrigerant per revolution at high pressure ratios. Each point is one laboratory test, corrected for vapor density. The coil temperatures, and so the pressures, are inferred with the model.*

Electricity use is the compressor power plus a constant draw, $P_0$, for fans and electronics. The equations can be solved in either direction: from a load to the speed and electricity that it requires, or from a speed to the heat and electricity that result. The six constants that distinguish one unit from another are $UA_{out}$, $UA_{in}$, $a$, $b$, $c$ and $P_0$. The refrigerant is R-410A, with properties from the CoolProp library [1].

Maximum heat output needs one more piece of information. It depends on the highest speed that the manufacturer's controls allow, which physics cannot supply. We infer that speed from the maximum outputs on the data sheet, interpolate it between the listed temperatures, and hold it constant in colder weather.

### Test data

We compiled 218 steady heating tests from four laboratory reports (Table 1). They cover 13 heat pump configurations, which we call units, at outdoor temperatures from 64 °F to −15 °F (18 to −26 °C). For ten of the units, the reports include the compressor speed. Those units provide 143 tests of heat output and electricity use at a known speed.

*Table 1. Sources of the laboratory tests.*

| Laboratory | Units tested | Tests |
|---|---|---|
| Oak Ridge National Laboratory [2] | Nine, manufacturers not named | 102 |
| National Renewable Energy Laboratory [3] | Fujitsu 12RLS and Mitsubishi FE12NA | 66 |
| National Renewable Energy Laboratory [4] | Carrier 25VNA0 | 41 |
| Oak Ridge National Laboratory [5] | Rheem cold-climate unit | 9 |

The reports differ on whether COP includes the electricity used by the indoor fan. This difference does not affect a calibrated prediction, because the constant draw $P_0$ absorbs it within each unit. It does add to the error of an uncalibrated one.

Two further sources served as separate checks. Marsik et al. [6] measured 93 operating points on four units in Alaska, and we used them to test the uncalibrated model on independent data. The Northeast Energy Efficiency Partnerships (NEEP) publishes ratings declared by manufacturers, and its March 2018 list [7] gave us 251 distinct outdoor units with which to compare brands. Some declared ratings are engineering estimates, so we did not use them to judge the model's accuracy at ordinary conditions.

### Calibration and error measurement

Calibration adjusts the six constants to fit a unit's own tests. Each constant starts at the median value for the other units and moves away from it only as far as the tests justify. This restraint allows a unit to be calibrated from only a few tests.

We measured accuracy with three amounts of information about a unit, and in every case we predicted only tests that had been withheld. For *calibrated* predictions, we fitted the constants to all of the unit's tests except those at one operating condition, predicted the omitted tests, and repeated this for each condition. For *three-point* predictions, we fitted them only to maximum output at 47 and 17 °F and minimum output at 47 °F, three standard rating tests that were available for ten units. For *uncalibrated* predictions, we used the median constants of the other 12 units. Errors are the size of the difference between prediction and measurement, relative to the measurement.

We also compared the model with simpler alternatives. For COP, the alternative was a Gaussian process, a machine learning method that fits a smooth surface to the same tests without using any physics. For maximum output below 5 °F, it was a straight line through the two known points.

To test the value of knowing the brand, we predicted the declared COP of each NEEP unit in two ways: from the typical constants of all other units of its type (ducted or ductless), and from those of its own brand. We also repeated the three-point calibration with declared ratings in place of laboratory tests.

## Results

### Accuracy at conditions withheld from calibration

The calibrated model meets the 5% target for heat output on average, and for COP in the median test (Table 2). Calibration halves the median COP error of the uncalibrated model. The three-point result shows that much of this gain needs only a few tests: on the same 53 tests, the median error of the uncalibrated model was 10.7%. The three-point row should not be read as better than full calibration, because it covers fewer units and conditions.

*Table 2. Error in predicting withheld laboratory tests.*

| Predicted quantity | Given | Constants | Tests | Median error | Mean error |
|---|---|---|---|---|---|
| Heat output | Compressor speed | Calibrated | 143 | 2.9% | 4.6% |
| Electricity use | Compressor speed | Calibrated | 143 | 3.9% | 5.0% |
| COP | Heat output | Calibrated | 218 | 4.2% | 6.0% |
| COP | Heat output | Three-point | 53 | 3.0% | 5.7% |
| COP | Heat output | Uncalibrated | 218 | 8.4% | 11.2% |

Predicted heat output follows the measurements from 3,300 to 54,800 Btu/h, with an average bias below 1% (Figure 3).

![Predicted heat output matches measured heat output](figures/heat.png)

*Figure 3. Predicted heat output agrees with measurement from 3,300 to 54,800 Btu/h. Each point is a test withheld from calibration. The dashed line marks perfect agreement.*

The mean COP error exceeds the median because a few tests are predicted poorly. Eight of the 13 units have a mean error below 5% (Figure 4), while ten of the 218 tests account for 54% of the total squared error. Part of the cause is inconsistency in the measurements. For example, one unit delivered 23,200 Btu/h in one test and 18,700 Btu/h in another at the same outdoor temperature and compressor speed. A model that is given only those conditions cannot reproduce both results.

![Eight of 13 units have a mean COP error below 5%](figures/by_unit.png)

*Figure 4. Eight of the 13 units meet the 5% target on average. Bars show the mean COP error of calibrated predictions.*

The physics improves the prediction. With the same tests, the Gaussian process had a mean COP error of 9.0%, compared with 6.0% for the calibrated cycle model. On the independent Alaskan measurements, the uncalibrated model had a median error of 10.9%, slightly above the 8.4% in Table 2. Users should therefore expect errors near 10% for a unit that has not been calibrated.

### Maximum output below 5 °F

The model can extend a data sheet to colder weather. We gave it each unit's maximum output at 47 and 5 °F and predicted the maximum at −4 to −15 °F (−20 to −26 °C). Over 14 laboratory tests, the median error was 5%, compared with 17% for a straight line. The line fails because most of these units speed up their compressors as the temperature falls to 5 °F and then have little speed in reserve. Output therefore drops more steeply below 5 °F than above it.

On manufacturers' declared ratings, the advantage was smaller. For 60 ratings between 0 and −22 °F (−18 and −30 °C), the median error was 7.8% for the model and 6.8% for the line, but the mean error was 11% for the model and 15% for the line. The line is as good for a typical product, and the model is less likely to be badly wrong.

### Differences between units and brands

Most of the uncalibrated error reflects real differences between machines. Fitting the constants to each unit removes 70% of the squared error.

Brand explains little of that difference. Among ductless units on the NEEP list, only 11 to 34% of the variation in COP and cold-weather output lies between brands, depending on the rating point. The rest lies between products of the same brand (Figure 5). Knowing the brand accordingly left predictions almost unchanged: the median COP error was 11.0% with the brand's typical constants and 11.6% with those of all units of the same type, and the squared error did not improve.

![COP varies more within brands than between them](figures/brands.png)

*Figure 5. COP varies more within a brand than between brands. Points are manufacturers' declared ratings for ductless units at 5 °F and maximum output.*

This comparison may understate the differences between brands. NEEP lists only units with a COP of at least 1.75 at 5 °F, so a brand's weakest products are missing.

Declared ratings were also a poor substitute for laboratory tests in calibration. Calibrating each NEEP unit to three of its own ratings gave a median error of 11.5% on the others, almost the same as the 11.6% obtained without calibration. The three ratings are evidently not consistent enough with the rest to identify a unit's constants.

Maximum output varies even more widely than COP. At 5 °F, the middle 80% of the listed units deliver between 47% and 87% of their output at 47 °F. A single default value would therefore be badly wrong for many products.

### Limits of the model

The model describes a clean, correctly installed unit in steady operation, and a real installation departs from this. Seven monitored homes averaged seasonal COPs of 1.1 to 2.3 [8], well below laboratory values. The authors of that study attribute the shortfall to low airflow, poor siting of the outdoor unit, and recovery from thermostat setbacks. A [companion paper](installed-heat-pumps.md) measures this shortfall in 44 more homes.

Frost and cycling are represented only roughly. Near freezing, the model reduces COP by a fixed 5%, but in tests the change ranged from a 13% loss to a 14% gain. Humidity probably accounts for some of that range and is not an input. When the load is below the unit's minimum output, the compressor cycles on and off, and our estimate of the resulting loss rests on two measurements.

The reported errors also have a boundary. We chose the form of the equations using the same laboratory tests that measured their accuracy, so errors for new units may be larger. All of the units use R-410A. Newer equipment with R-32 or R-454B needs its own refrigerant properties and validation.

## Conclusions

A steady-state cycle model with six constants predicts the heat output of a variable-speed heat pump to within 5% on average, and its COP to within 5% in the median test, provided that it is calibrated to the individual unit. One set of constants for all heat pumps roughly doubles the COP error, and a set for each brand is no real improvement.

An engineer who uses the model should therefore supply two things. The first is COP for the exact product, preferably measured in a laboratory. Three such measurements were enough to bring the median error to 3%, whereas three manufacturer-declared ratings barely improved on the typical unit. The second is maximum output at the coldest temperatures on the data sheet, because it varies too much between products to assume.

With that information, the model turns a few rated points into a complete map of performance, which can support equipment sizing, cost estimates and the scheduling of backup heat. For a unit installed in a home, the result should then be corrected as described in the [companion paper](installed-heat-pumps.md).

## Code and data

The equations are in `model/cycle.py`, the user interface is in `model/heat_pump.py` and the test data are in `model/data/`. `python -m model.validate` reproduces the laboratory results, and `python -m model.makers` reproduces the comparison of brands.

## References

1. Bell et al. (2014). Pure and pseudo-pure fluid thermophysical property evaluation and the open-source library CoolProp. *Ind. Eng. Chem. Res.* 53(6). https://doi.org/10.1021/ie4033999
2. Munk and Gehl (2022). *Cold Climate Heat Pump Evaluation*. ORNL/TM-2021/2029. https://doi.org/10.2172/1905425
3. Winkler (2011). *Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA Mini-Split Heat Pumps*. NREL/TP-5500-52175. https://doi.org/10.2172/1219231
4. Shoukas et al. (2022). *Performance Assessment of High Efficiency Variable Speed Air-Source Heat Pump in Cold Climate Applications*. NREL/TP-5500-80802. https://www.nrel.gov/docs/fy22osti/80802.pdf
5. Kowalski and Munk (2024). *Residential Cold Climate Heat Pump Technology Challenge (Rheem)*. ORNL/TM-2024/3515. https://www.osti.gov/servlets/purl/2441057
6. Marsik et al. (2023). Empirical study of the effect of thermal loading on the heating efficiency of variable-speed air source heat pumps. *Sustainability* 15(3), 1880. https://doi.org/10.3390/su15031880
7. NEEP (2018). *Cold Climate Air-Source Heat Pump Specification Product Listing*. https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx
8. Williamson and Aldrich (2015). *Field Performance of Inverter-Driven Heat Pumps in Cold Climates*. https://docs.nlr.gov/docs/fy15osti/63913.pdf
