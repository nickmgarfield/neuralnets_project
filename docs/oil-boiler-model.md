# Predicting the Fuel Use of Oil Boilers at Part Load

## Bottom line up front (BLUF)

An oil boiler burns more fuel than its efficiency label suggests, because it loses heat whenever it is hot, even when the house needs none. We built an open-source model that predicts fuel use from the load on the boiler, and we tested it against published laboratory measurements of ten heating systems.

Once calibrated to a specific boiler, the model predicts fuel use with a median error of 3% in tests withheld from the calibration. Assuming the label efficiency gives a median error of 18%, and always errs toward too little fuel over a year. For boilers three times larger than the house needs, which also supply hot water, we estimate that annual fuel use exceeds the label's prediction by 7 to 58%, with a median of 16%.

A homeowner can get most of the way to a calibrated estimate from the boiler's size and two facts: the combustion efficiency written on the service tag, and whether the boiler stays hot between calls for heat. The results describe the boiler alone. Losses from pipes and baseboards are not included, and the model has not been tested against metered homes.

## Introduction

An oil boiler heats water, which a pump circulates through baseboards or radiators. In many homes it also makes the domestic hot water. In the United States its label states an annual fuel utilization efficiency (AFUE), typically near 85%. Comparisons of heating costs usually divide the heat a house needs by this number.

That calculation treats efficiency as constant, and it is not. A boiler is sized for more than the coldest day of the year, so its burner is off most of the time. While the burner is off, the hot boiler loses heat to the chimney and the surrounding room. The loss is roughly the same whether the house needs much heat or little, so its share of the fuel grows as the load falls. One boiler with a label rating of 84% measured 84% with its burner on continuously but 42% while supplying only hot water (Figure 1).

![Boiler efficiency collapses at low load](figures/boiler_load.png)

*Figure 1. Efficiency depends on load, and most of all below 10% of maximum output. Points are laboratory tests and curves are the calibrated model.*

The AFUE rating accounts for some off-cycle loss, but under favorable assumptions. It excludes hot water, assumes that the boiler is 1.7 times larger than needed and supplies water at only 140 °F (60 °C), and counts heat lost through the jacket as useful [1]. A house that departs from those assumptions will burn more oil.

How much more, and can a homeowner estimate it without testing the boiler? We fitted a model with two constants to laboratory tests and compared its predictions with those of the label. The model is accurate when calibrated to the boiler. Without test data, knowing how the boiler is controlled recovers most of that accuracy.

## Methods

### Model

The model divides time between two states. While the burner is on, the boiler turns a fixed fraction of the fuel energy into useful heat. That fraction is the steady efficiency, $\eta$, and it already includes the losses up the flue and through the jacket. While the burner has nothing to supply, the boiler still uses fuel to replace the heat it loses. This idle loss, $i$, is expressed as a fraction of the fuel used at full output. Average fuel use is then

```math
F = \frac{Q_{max}}{\eta}\left[\frac{Q}{Q_{max}} + i\left(1 - \frac{Q}{Q_{max}}\right)\right]
```

where $Q$ is the average heat output, for heating and hot water together, and $Q_{max}$ is the maximum output. Efficiencies are based on the higher heating value of the fuel, as US ratings are.

Fuel use is a straight line in load. Annual fuel use therefore depends only on the total heat delivered over the year and the number of hours the boiler is kept ready, not on how the load varied from hour to hour.

Idle loss also depends on water temperature. In two of the systems, tests at different temperatures imply that the loss grows with roughly the square of the difference between the water and the room. The model uses that relation to represent controls that lower the water temperature in mild weather. It rests on 11 tests and has not been checked on other boilers. Electricity use is estimated from typical measured draws of 200 W for the burner and 100 W for the circulating pump.

### Test data

The tests come from a study at Brookhaven National Laboratory that measured fuel input and heat output for 12 heating systems, nine burning oil and three burning gas [1]. We call each system a unit. The tests lasted from 2 to 48 hours and ranged from idling to continuous firing, with heating loads, hot water loads or both.

Of the 141 reported tests, we used 115. We set aside 26 that were run at an unusual draft, water temperature or firing rate, or without the hot water tank. Ten units have tests at part load, 73 in all. The other two were tested only when idle or at steady output.

### Evaluation

We predicted each part load test after calibrating the model to all the other tests of the same unit. We then repeated the prediction using only the unit's idle and steady tests, which are the least that could identify both constants. For comparison, we computed the fuel use that the label rating implies for the seven part-load units that have one. Errors are the logarithm of predicted over measured fuel use, which for small errors equals the fractional error.

To judge annual fuel use, we used the example house of the Brookhaven study. It is in Harrisburg, Pennsylvania, needs 40,000 Btu/h (11.7 kW) at 7 °F (−14 °C), and draws 64 gallons of hot water a day. Its boiler stays ready all year. We inferred the house's total annual heat from the study's published results. With that single value, the straight-line model reproduces the published annual efficiencies of the 12 systems in both boiler sizes to within one percentage point, with one exception. The published value for unit 2 at twice the needed size is 3.5 points above our result and does not fit the pattern of the others.

## Results

### Fuel use at part load

The calibrated model had a median error of 2.6% and a mean error of 6.4% (Table 1). Two tests were almost as good as many: calibrating to only the idle and steady tests raised the median error to 3.4%. The label was much worse, at 18%.

*Table 1. Errors in predicted fuel use at part load.*

| Method | Tests | Median error | Mean error | Within 5% |
|---|---|---|---|---|
| Model, calibrated to the unit's other tests | 73 | 2.6% | 6.4% | 68% |
| Model, calibrated to idle and steady tests | 73 | 3.4% | 7.3% | 63% |
| Label efficiency | 50 | 18.4% | 22.8% | 14% |

The mean exceeds the median because of a few tests at very low load. Six tests account for 71% of the squared error, and five of them are below 4% of maximum output. Above 10% of maximum output, the median error was 1.5%.

Hot water is harder to predict than heating. The median errors were 4.5 and 1.8%, and the model underestimated fuel use for hot water by 5% on average. A plausible reason is that a call for hot water heats the boiler to its upper temperature limit, and the added heat is then lost. The model has no term for that effect.

Leaving out the unusual tests did not produce these results. Adding the six part load tests that we had set aside changed the median error from 2.6 to 3.1%.

### Label efficiency against annual efficiency

Over a year, every rated oil boiler fell short of its label (Figure 2). In the example house, with a boiler three times larger than needed, the calibrated annual efficiencies ranged from 53 to 82%, while the labels ranged only from 83 to 88%. The label thus hides most of the difference between boilers. Two boilers rated at 84%, units 1 and 10, reached 75 and 62%.

![Annual efficiency falls well below the label rating](figures/boiler_label.png)

*Figure 2. Boilers with nearly the same label differ widely over a year. Annual values are calculated from laboratory tests for the example house, with a boiler three times larger than needed. Numbers identify the units.*

Unit 12 isolates one cause. It was idled twice, once set up to make hot water in a coil inside the boiler (a tankless coil) and once with a separate tank. The coil requires the boiler to stay hot at all times, and its idle loss was four times larger. In the example house, it would raise annual fuel use by about a third.

### Estimates without a test

Few homeowners can have a boiler tested, so we asked what else could stand in for the two constants. Combustion efficiency, which a technician measures in the flue, is one candidate. It was typically 5 percentage points above the steady efficiency, because it misses heat lost through the jacket and other minor paths. The other candidate is the type of control, which sets the typical idle loss (Table 2).

*Table 2. Typical idle loss by type of control.*

| Control | Units | Median idle loss, % of full fuel use | Range |
|---|---|---|---|
| Kept warm between calls | 7 | 1.8% | 0.9 to 4.9% |
| Water heater or combined tank | 3 | 0.6% | 0.6 to 0.8% |
| Cold start, or heat purged after each call | 3 | 0.4% | 0.2 to 0.6% |

*Unit 12 counts twice, once with each hot water arrangement.*

With these two facts, the median error in annual fuel use was 4%, compared with 15% for the label. Each boiler's own data were left out of the typical values used to predict it. The label combined with the type of control did about as well as combustion efficiency. Both methods still failed for unit 12 with the tankless coil, whose fuel use they underestimated by about 20%. There are only eight cases, so these figures are indicative.

Size matters most for boilers that are kept warm (Figure 3). For a typical one, going from twice to four times the needed size lowers annual efficiency from 71 to 64%. For a cold start boiler, the drop is from 77 to 75%. In the example house, a kept-warm boiler three times too large, with a combustion efficiency of 84%, would burn about 1,050 gallons a year. Dividing by an 84% label gives 840.

![Oversizing costs most when the boiler is kept warm](figures/boiler_size.png)

*Figure 3. Oversizing costs most when the boiler is kept warm. Curves are model predictions for the example house, with a combustion efficiency of 84%.*

### Comparison with independent evidence

Older boilers follow the same straight line. A 1978 study reported seasonal efficiencies for four boilers of that period, calculated from laboratory tests at one to four times the needed size [2]. We fitted each boiler at one and two times and predicted the other two sizes. The largest error in fuel use was 2.8%.

Field data are scarce, but the available result agrees in size. In an earlier New York study, fuel deliveries before and after ten homes received high-efficiency boilers showed average savings of 26% [3]. Our estimates for replacing the 22-year-old boiler, unit 10, with either of the two best rated oil boilers in this study are 22 and 24%. Their labels would predict savings of 3 and 4%. This is a check of plausibility rather than a validation, because the models of the boilers in those homes were not reported.

### Limits of the model

The model stops at the boiler. It does not include heat lost from pipes and baseboards, or the extra outdoor air that a burner and chimney draw into the house. It also counts all idle loss as wasted. If the boiler sits in a heated space, some of that loss warms the house, and the true penalty is smaller.

The tested sample is small and dates from 2006 and 2007. Only one unit was an old boiler taken from a home, so the results say little about how performance declines with age or poor maintenance. All tests were run in a laboratory. The model does not represent the gain that a condensing boiler obtains from cool return water.

The evaluation has a boundary as well. The straight-line form was proposed by the authors of the tests [1], who chose it with the same data that we used to measure its accuracy.

## Conclusions

Two constants, the efficiency at steady output and the idle loss, are enough to predict the fuel use of an oil boiler to within 3% in the median laboratory test. The label reports neither. In our estimates for a full year, it understates fuel use for every rated oil boiler that we examined, and it assigns nearly equal ratings to boilers that differ by a third or more in fuel use.

A fair comparison of oil with other heating systems should therefore not use the label. Where nothing better is available, use the combustion efficiency on the service tag, the way the boiler is controlled and its size relative to the house. The same standard should apply to the alternatives, since [heat pumps](heat-pump-model.md) also fall short of their ratings in use.

The next step is to test the model against homes with known oil deliveries. Summer deliveries would be especially useful, because a boiler that only makes hot water in summer reveals its idle loss directly.

## Code and data

The model is in `model/boiler.py` and the test data are in `model/data/`. `python -m model.validate_boiler` reproduces the results.

## References

1. Butcher (2007). *Performance of Integrated Hydronic Heating Systems*. BNL-79814-2008-IR. https://doi.org/10.2172/924431
2. Batey et al. (1978). *Direct measurement of the overall efficiency and annual fuel consumption of residential oil-fired boilers*. https://www.osti.gov/biblio/6483756
3. Batey and McDonald (2015). *Ultra Low Sulfur Home Heating Oil Demonstration Project*. BNL-108353-2015-IR. https://www.osti.gov/servlets/purl/1232685
