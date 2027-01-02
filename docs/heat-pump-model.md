# Predicting the Heat Output and Electricity Use of Air-Source Heat Pumps in Cold Weather

## Bottom line up front (BLUF)

As the weather gets colder, an air-source heat pump delivers less heat and uses more electricity for each unit of it. Data sheets show this at only a few temperatures. The open-source model described here fills in the temperatures and loads between them, and extends them into colder weather.

Its accuracy depends on what it knows about the machine. Calibrated to one heat pump, it predicted laboratory tests that it had not seen with a median error of 3% for heat output and 4% for efficiency. With typical values instead, the median efficiency error is 8%. Knowing the brand doesn't help, because one manufacturer's products differ almost as much as products from different ones.

So calibrate it with test data for the exact product. And expect less from a heat pump in a home, because the tests describe steady operation in a laboratory.

## Introduction

A heat pump moves heat from the outdoor air into a building. Its efficiency is the coefficient of performance (COP), the heat delivered divided by the electricity used, in the same unit [1]. Because one kWh of electricity equals 3,412 Btu, a heat pump with a COP of 3 delivers 10,236 Btu for each kWh.

COP falls in cold weather because the compressor has to raise the heat through a larger temperature difference [2]. It also depends on load, the rate at which the building needs heat. Many modern units have variable-speed compressors [3, 4], which slow down when the load is small. Less heat then crosses each heat exchanger, so the refrigerant can run closer to the air temperatures and the compressor has less work to do. A prototype with heat exchangers larger than its compressor needed gained efficiency in the same way [2], and laboratory tests of variable-speed units have found COPs well above those at full load [1, 5]. For a typical unit at 47 °F, the model described here gives a COP of 5.0 at a quarter of maximum output and 3.7 at full output (Figure 1).

![COP rises with outdoor temperature and falls with load](figures/map.png)

*Figure 1. COP depends on load as well as temperature. The curves are model predictions for a typical unit that delivers at most 20,000 Btu/h at 47 °F. The bend near freezing is the effect of frost on the outdoor coil.*

Maximum output falls in cold weather too, just when the building needs the most heat. At −13 °F, a typical single-speed unit gives only 20 to 40% of its output at 47 °F [2], although a variable-speed unit can make up part of the loss by speeding up [4]. Anyone who wants to size a system, estimate its running cost or decide when to use backup heat therefore needs both COP and maximum output across the whole winter. That information is hard to come by. The largest public list of cold-climate units gives values at only three temperatures, 47, 17 and 5 °F [6], and how COP changes with load has been studied much less than how it changes with temperature [1].

One way to fill in the missing conditions is to fit a curve to tests, as Marsik et al. [1] did for four ductless units. A curve holds only for the units behind it, however. A model built on the physics of the refrigeration cycle might carry over to other machines, and the question is how much it would have to know about each one. To find out, a model with six adjustable constants was compared with 218 laboratory tests, with a target error of 5%.

## Methods

### Refrigeration cycle model

The model follows the refrigerant around its cycle in steady operation. In the outdoor coil the refrigerant evaporates and takes in heat from the air. The compressor then raises its pressure and temperature, so that when it condenses in the indoor coil it gives off that heat plus the work of compression.

The calculation starts with the temperatures at which the refrigerant evaporates and condenses. Heat flows only from warm to cold, so the refrigerant has to be colder than the outdoor air in one coil and hotter than the indoor air in the other, and the more heat it moves, the larger those differences must be:

```math
T_{evap} = T_{out} - \frac{Q - W}{UA_{out}}
\qquad
T_{cond} = T_{in} + \frac{Q}{C_{air}\left(1 - e^{-UA_{in}/C_{air}}\right)}
```

Here $T_{out}$ and $T_{in}$ are the air temperatures, $Q$ is the heat output and $W$ is the compressor power, so $Q - W$ is the heat drawn from outdoors. $UA_{out}$ and $UA_{in}$ are the thermal conductances of the coils, and $C_{air}$ is the heat capacity rate of the indoor air, its mass flow times its specific heat. The last term is how the indoor fan enters the model: if the fan slows down, $C_{air}$ falls, the condensing temperature rises and the compressor must work harder.

Those two temperatures determine how much work the compressor has to do. They give the ideal (isentropic) work per pound of refrigerant, $w_{ideal}$, while an energy balance gives the mass flow, $\dot m$. Because a real compressor needs more than the ideal work, two constants, $a$ and $b$, describe its losses:

```math
W = \dot m \, w_{ideal} \; a\left[1 + b\left(\frac{r}{6}\right)^3\right]
```

The losses grow with $r$, the ratio of condensing to evaporating pressure, which rises as the outdoor temperature falls. In the median unit, 45% of the compressor's electricity becomes ideal work at a pressure ratio of 3, but only 28% at a ratio of 6. The cube in the equation is an empirical choice, and dividing by 6 only sets the scale of $b$.

The last quantity is the speed of the compressor, $N$, which follows from the volume of refrigerant vapor that it must draw in:

```math
N \propto \frac{\dot m}{\rho}\left[1 + c\left(\frac{r}{6}\right)^3\right]
```

Here $\rho$ is the density of the vapor entering the compressor, and the constant $c$ describes flow that is lost inside it. The laboratory tests show why such a term is needed. Above a pressure ratio of about 4, the refrigerant delivered per revolution declines even after correction for density (Figure 2), as it would if vapor leaked back inside the compressor or stayed trapped there and expanded again.

![Refrigerant flow per revolution declines at high pressure ratios](figures/flow.png)

*Figure 2. A compressor delivers less refrigerant per revolution at high pressure ratios. Each point is one laboratory test, corrected for vapor density. The coil temperatures, and so the pressures, are inferred with the model.*

Adding a constant draw, $P_0$, for fans and electronics to the compressor power gives the electricity use. The equations can then be solved in either direction: from a load to the speed and electricity it requires, or from a speed to the heat and electricity that result. All that distinguishes one unit from another is the value of six constants, $UA_{out}$, $UA_{in}$, $a$, $b$, $c$ and $P_0$. The refrigerant is R-410A in every case, with properties from the CoolProp library [7].

Maximum output takes one more piece of information, the highest speed that the manufacturer's controls allow, and physics can't supply that. The model infers it from the maximum outputs on the data sheet, interpolates between the listed temperatures, and holds it constant in colder weather.

### Test data

The model was fitted and tested with 218 steady heating tests from four laboratory reports [3–5, 8] (Table 1). They cover 13 heat pump configurations, called units here, at outdoor temperatures from 64 °F to −15 °F. For ten of the units, the reports also include the compressor speed, which gives 143 tests of heat output and electricity use at a known speed.

*Table 1. Sources of the laboratory tests.*

| Laboratory | Units tested | Tests |
|---|---|---|
| Oak Ridge National Laboratory [3] | Nine, manufacturers not named | 102 |
| National Renewable Energy Laboratory [5] | Fujitsu 12RLS and Mitsubishi FE12NA | 66 |
| National Renewable Energy Laboratory [4] | Carrier 25VNA0 | 41 |
| Oak Ridge National Laboratory [8] | Rheem cold-climate unit | 9 |

The reports differ on whether COP includes the electricity used by the indoor fan. That makes no difference to a calibrated prediction, because the constant draw $P_0$ absorbs it within each unit, but it does add to the error of an uncalibrated one.

Two more sources served as separate checks. The first is the study by Marsik et al. [1], who measured 93 operating points on four units in Alaska, and it tests the uncalibrated model on independent data. The second is a list of ratings declared by manufacturers, which the Northeast Energy Efficiency Partnerships (NEEP) publishes. Its March 2018 edition [6] has 251 distinct outdoor units with which to compare brands. Because some of what manufacturers declare comes from their own engineering data and not from independent tests [1], these ratings were not used to judge the model's accuracy at ordinary conditions.

### Calibration and error measurement

Calibration adjusts the six constants to a unit's own tests. Each constant starts at the median value for the other units and moves away from it only as far as the tests justify, which is why a few tests are enough to calibrate a unit.

To show how much those tests are worth, accuracy was measured with three amounts of information about a unit, and always on tests that had been withheld. For *calibrated* predictions, the constants were fitted to all of the unit's tests except those at one operating condition, which were then predicted, and this was repeated for each condition. For *three-point* predictions, they were fitted only to maximum output at 47 and 17 °F and minimum output at 47 °F, three standard rating tests that were available for ten units. *Uncalibrated* predictions use the median constants of the other 12 units and nothing about the unit itself. Errors are the size of the difference between prediction and measurement, relative to the measurement.

A model that includes physics should also beat simpler methods that don't, so two of those were given the same tests. For COP, the alternative was a Gaussian process, a machine learning method that fits a smooth surface to the data. For maximum output below 5 °F, it was a straight line through the two known points.

To find out whether the brand helps, the declared COP of each NEEP unit was predicted twice, once from the typical constants of all other units of its type (ducted or ductless) and once from those of its own brand. The three-point calibration was also repeated with declared ratings in place of laboratory tests, since those are what most buyers can find.

## Results

### Accuracy at conditions withheld from calibration

The calibrated model meets the 5% target for heat output on average, and for COP in the median test (Table 2). Without calibration, the median COP error doubles.

*Table 2. Error in predicting withheld laboratory tests.*

| Predicted quantity | Given | Constants | Tests | Median error | Mean error |
|---|---|---|---|---|---|
| Heat output | Compressor speed | Calibrated | 143 | 2.9% | 4.6% |
| Electricity use | Compressor speed | Calibrated | 143 | 3.9% | 5.0% |
| COP | Heat output | Calibrated | 218 | 4.2% | 6.0% |
| COP | Heat output | Three-point | 53 | 3.0% | 5.7% |
| COP | Heat output | Uncalibrated | 218 | 8.4% | 11.2% |

Three tests do much of the work of a full calibration. On the 53 tests that were predicted from three points, the median error was 3.0%, compared with 10.7% for the uncalibrated model on the same tests. The three-point row in Table 2 looks even better than the calibrated one, but it covers fewer units and conditions, so it doesn't mean that three points beat a full calibration.

The accuracy also holds over a wide range of equipment. Predicted heat output follows the measurements from 3,300 to 54,800 Btu/h, with an average bias below 1% (Figure 3).

![Predicted heat output matches measured heat output](figures/heat.png)

*Figure 3. Predicted heat output agrees with measurement from 3,300 to 54,800 Btu/h. Each point is a test withheld from calibration. The dashed line marks perfect agreement.*

For COP, the mean error is higher than the median because of a few bad misses. Eight of the 13 units have a mean error below 5% (Figure 4), while ten of the 218 tests account for 54% of the total squared error. Some of that error can't be avoided, because the measurements disagree with each other. One unit delivered 23,200 Btu/h in one test and 18,700 Btu/h in another, at the same outdoor temperature and compressor speed, and no model given only those two conditions could match both.

![Eight of 13 units have a mean COP error below 5%](figures/by_unit.png)

*Figure 4. Eight of the 13 units meet the 5% target on average. Bars show the mean COP error of calibrated predictions.*

The physics also improved on the purely statistical method. On the same tests, the mean COP error was 9.0% for the Gaussian process and 6.0% for the calibrated cycle model.

The best test of the uncalibrated model is the Alaskan measurements, which played no part in building it. There, the median error was 10.6%, slightly above the 8.4% in Table 2, so a buyer who knows nothing about a unit but its size should expect errors near 10%.

### Maximum output below 5 °F

Data sheets usually stop at 5 °F, so the output on the coldest nights has to be extrapolated. Given each unit's maximum output at 47 and 5 °F, the model predicted the maximum at −4 to −15 °F with a median error of 5% over 14 laboratory tests, against 17% for a straight line. The line fails because most of these units speed up their compressors as the temperature falls to 5 °F and then have little speed left, so their output drops more steeply below 5 °F than above it.

On manufacturers' declared ratings, the advantage was smaller. For 60 ratings between 0 and −22 °F, the median error was 7.8% for the model and 6.8% for the line, but the mean error was 11% for the model and 15% for the line. A straight line therefore does just as well for a typical product, while the model is less likely to be badly wrong.

### Differences between units and brands

Most of the uncalibrated error comes from real differences between machines, since fitting the constants to each unit removes 70% of the squared error. The brand, which a buyer always knows, accounts for few of those differences.

Among ductless units on the NEEP list, only 11 to 34% of the variation in COP and cold-weather output lies between brands, depending on the rating point, and the rest is between products of the same brand (Figure 5). Knowing the brand therefore hardly changed the predictions. The median COP error was 11.0% with the brand's typical constants and 11.6% with those of all units of the same type, and the squared error did not improve. Brands may differ more than this shows, however, because NEEP lists only units with a COP of at least 1.75 at 5 °F, so a brand's weakest products are missing.

![COP varies more within brands than between them](figures/brands.png)

*Figure 5. COP varies more within a brand than between brands. Points are manufacturers' declared ratings for ductless units at 5 °F and maximum output.*

Declared ratings didn't work as a stand-in for laboratory tests either. Calibrating each NEEP unit to three of its own ratings gave a median error of 11.5% on the others, almost the same as the 11.6% without calibration. Evidently the three ratings are not consistent enough with the rest to pin down a unit's constants.

The maximum output on a data sheet is still worth looking up, because it varies even more than COP. At 5 °F, the middle 80% of the listed units deliver between 47% and 87% of their output at 47 °F, so any single default would be badly wrong for many products.

### Limits of the model

The model describes a clean, correctly installed unit running steadily, and units in homes do worse. Seven units that were monitored in homes had average COPs of 1.1 to 2.3 [9], well below laboratory values. The authors of that study suspect low airflow, poor siting of the outdoor unit and thermostat setbacks, among other causes. A [companion paper](installed-heat-pump-model.md) measures the shortfall for 58 more heat pumps.

Frost and cycling, which steady tests leave out, are only roughed in. Near freezing, the model takes a fixed 5% off COP, but in tests the change ranged from a 13% loss to a 14% gain. Humidity, which is not an input, probably accounts for some of that range. Cycling happens when the load is below the unit's minimum output and the compressor has to turn on and off, and the estimate of its cost rests on two measurements. Between cycles, and whenever no heat is needed, the model unit draws 40 W, a typical value from the field studies in the companion paper.

Errors for new units may be larger than those reported here, because the form of the equations was chosen with the same laboratory tests that measured their accuracy. All of the units also use R-410A, and newer equipment with R-32 or R-454B needs its own refrigerant properties and its own tests.

## Conclusions

The most useful thing to give the model is the COP of the exact product, preferably measured in a laboratory. Three such measurements were enough to bring the median error to 3%, whereas three ratings declared by the manufacturer barely improved on the typical unit.

After that comes maximum output at the coldest temperatures on the data sheet, which varies too much between products to assume. With both, the model turns a few points into a full map of performance, enough to size equipment, estimate costs and schedule backup heat. That map describes the unit in a laboratory, so for a unit in a home, the result should be corrected as described in the [companion paper](installed-heat-pump-model.md).

## Code and data

The equations are in `birches/heat_pump/cycle.py`, the user interface is in `birches/heat_pump/heat_pump.py` and the test data are in `data/`. `python -m studies.validate_heat_pump` reproduces the laboratory results, and `python -m studies.makers` reproduces the comparison of brands.

## References

1. Marsik et al. (2023). Empirical study of the effect of thermal loading on the heating efficiency of variable-speed air source heat pumps. *Sustainability* 15(3), 1880. https://doi.org/10.3390/su15031880
2. Munk, Shen and Gehl (2021). *Cost-Optimized Cold Climate Heat Pump Development and Field Test*. ORNL/TM-2021/2044. https://doi.org/10.2172/1814297
3. Munk and Gehl (2022). *Cold Climate Heat Pump Evaluation*. ORNL/TM-2021/2029. https://doi.org/10.2172/1905425
4. Shoukas et al. (2022). *Performance Assessment of High Efficiency Variable Speed Air-Source Heat Pump in Cold Climate Applications*. NREL/TP-5500-80802. https://www.nrel.gov/docs/fy22osti/80802.pdf
5. Winkler (2011). *Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA Mini-Split Heat Pumps*. NREL/TP-5500-52175. https://doi.org/10.2172/1219231
6. NEEP (2018). *Cold Climate Air-Source Heat Pump Specification Product Listing*. https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx
7. Bell et al. (2014). Pure and pseudo-pure fluid thermophysical property evaluation and the open-source library CoolProp. *Ind. Eng. Chem. Res.* 53(6). https://doi.org/10.1021/ie4033999
8. Kowalski and Munk (2024). *Residential Cold Climate Heat Pump Technology Challenge (Rheem)*. ORNL/TM-2024/3515. https://www.osti.gov/servlets/purl/2441057
9. Williamson and Aldrich (2015). *Field Performance of Inverter-Driven Heat Pumps in Cold Climates*. https://docs.nlr.gov/docs/fy15osti/63913.pdf
