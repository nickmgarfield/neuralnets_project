# How Much Heat Does a Wood Stove Deliver?

## Bottom line up front (BLUF)

A wood stove's label states an efficiency measured in a laboratory. We built an open-source model that estimates the heat a stove delivers from the wood it burns, and compared it with 73 laboratory tests, the certification report of a modern stove, and stoves monitored in nine homes.

Efficiency varies less than we expected. A slow fire wastes smoke and a fast fire wastes hot gas, and the two losses nearly cancel. For typical noncatalytic stoves of the 1980s, the model predicts 64 to 70% at any burn rate from 0.75 to 4 kg/h. A modern stove measured 73 to 79% over a similar range. A single average for each type of stove predicts efficiency about as well as the full model. What matters more is the type of stove and the way it is used: in homes, certified stoves reached about 91% of the efficiency that the model expects, and older stoves about 84%.

For a particular stove, the certification report that its manufacturer publishes is the best source. From the airflow and combustion efficiency in one such report, the model predicted the measured efficiencies with a mean error of 2.8 percentage points, compared with 10.2 points when it knew only the type of stove.

The larger uncertainty for a homeowner is how much wood goes in, because few people weigh it. A thermometer on the stove cannot replace a scale. In the certification tests, the stove's top spent most of a slow fire and most of a fast fire between 300 and 500 °F (149 and 260 °C), although the fast fire delivered almost four times as much heat. The model has not been compared with metered heat in a home.

## Introduction

A wood stove burns split logs, called cordwood, and heats the room around it by radiation and convection. Comparisons of heating costs usually divide the energy in a cord of wood by one efficiency. For oil boilers and heat pumps, a constant efficiency is a poor assumption, because both lose performance under conditions that are common in homes. Does the same hold for a stove?

There are reasons to expect it. Heat escapes up the flue in three ways: as unburned smoke, as water vapor and as hot gas. The share lost to each depends on the size of the fire. A stove damped down for the night smolders, while one with its air inlet open sends hot gas up the chimney. A homeowner also controls the fuel, which may be dry or wet, and usually does not know its weight.

We therefore asked how efficiency depends on burn rate, moisture and type of stove, how far homes fall short of the laboratory, and whether a homeowner can estimate heat output without a laboratory. Published tests answer most of these questions. We fitted a physical model to one study and compared it with others that it had not seen.

## Methods

### Model

The model follows the energy in the wood, using its higher heating value of 8,510 Btu/lb of dry wood. Efficiency, $\eta$, is what remains after three losses:

```math
\eta = 1 - L_{chem} - L_{latent} - L_{flue}
```

The chemical loss, $L_{chem}$, is the energy in unburned gases and particles. In noncatalytic and older stoves it falls as the fire burns faster, and the model represents it as a constant plus a term that decays exponentially with burn rate. In catalytic stoves, which burn smoke in a coated honeycomb at lower temperature, it showed no consistent trend and is a constant.

The latent loss, $L_{latent}$, is the heat of vaporization of the water that leaves as vapor. It follows from chemistry. Burning 1 kg of dry wood forms 0.54 kg of water, and the moisture in the wood adds more. For wood with 20% moisture, measured as a share of total weight, the loss is 10%.

The flue loss, $L_{flue}$, is the heat in gas that leaves warmer than the room. The model treats the stove and its exposed flue pipe as a heat exchanger between the hot gas and a room at constant temperature:

```math
L_{flue} = (1 - L_{chem} - L_{latent})\, e^{-UA/C}
```

where $UA$ is the heat transferred per degree and $C$ is the heat capacity flow of the flue gas. The flow of gas rises linearly with burn rate, with constants fitted for each type of stove. The value of $UA$ depends only on that flow, and one curve serves every stove:

```math
UA = 11.8\,\dot{m}^{0.476}
```

with $UA$ in Btu/h per °F and the flow of dry flue gas, $\dot{m}$, in g/s.

The inputs are thus the type of stove, the burn rate and the moisture. For a stove with a certification report, the airflow and chemical loss come from the report instead, and only the heat transfer curve is carried over from the other stoves. Burn rates are in kilograms of dry wood per hour. One kilogram per hour corresponds to 2.8 lb/h of wood with 20% moisture.

To compare surface temperature with heat output, we calculated the heat that a surface gives a room by radiation, with an emissivity of 0.9, and by natural convection.

### Test data

We fitted the model to a 1986 study by Shelton Research for the California Air Resources Board [1]. It reports the gas flow, flue temperature and losses for 50 loads of wood in five stoves: an older airtight stove, two noncatalytic stoves, a catalytic stove and a fireplace stove burned with its doors open. Four loads were excluded from the chemical loss fit and from the error statistics. For one, the published losses do not add up to the published efficiency. For the other three, hydrocarbons were not measured.

Four other sources tested the fitted model. The first is a study by the same laboratory for the US Department of Energy, with 27 usable tests of a catalytic and a noncatalytic stove [2]. Its noncatalytic stove appears, from the description, to be the same model as one in the first study, so this is a new set of tests but not entirely new equipment. The second is a 2014 study by Brookhaven National Laboratory of a certified noncatalytic stove burning red oak [3]. It did not report efficiency, but it recorded flue and surface temperatures in 12 tests. The third is the 2019 certification report of a cast iron noncatalytic stove with a 1.82 ft³ (52 L) firebox, tested with beech and maple cordwood [5]. It gives efficiency, airflow and combustion efficiency for three runs, and surface temperatures every minute. The fourth monitored nine stoves in occupied homes in 1992 [4].

The two Shelton studies did not measure heat output directly. They calculated efficiency from the measured losses, with a stated uncertainty of 3 percentage points in the first study. Our reference is therefore itself uncertain by an amount similar to the model's error.

## Results

### Efficiency at different burn rates

In a noncatalytic stove, the two controllable losses nearly balance (Figure 1). At 0.75 kg/h, smoke carries away 23% of the energy and hot gas 3%. At 4 kg/h, the shares are 4 and 22%. Efficiency peaks at 70% between 1.5 and 2 kg/h, and stays within 6 points of the peak from 0.75 to 4 kg/h.

![Losses to smoke and hot flue gas nearly balance](figures/stove_losses.png)

*Figure 1. As a noncatalytic stove burns faster, it loses less energy to smoke and more to hot flue gas. Curves are the model, for wood with 18% moisture.*

The balance does not make smoldering harmless, because the unburned share leaves as smoke and creosote, which pollute the air and can ignite in the chimney.

The type of stove has a larger effect (Table 1). At 1.5 kg/h, the model gives 50% for an open fireplace stove and 78% for a catalytic stove. The open stove burns its fuel well but draws several times more air, which carries the heat away.

*Table 1. Modeled laboratory efficiency by type of stove, for wood with 18% moisture.*

| Burn rate, dry wood | Older airtight | Noncatalytic | Catalytic | Open fireplace stove |
|---|---|---|---|---|
| 1 kg/h | 63% | 68% | 80% | 51% |
| 1.5 kg/h | 65% | 70% | 78% | 50% |
| 2 kg/h | 66% | 70% | 76% | 49% |
| 3 kg/h | 66% | 67% | 73% | 48% |

All the stoves transferred heat about equally well for a given flow of gas. The single curve for $UA$ fits stoves of all four types with a scatter of 16%. In these tests, then, stoves differed mainly in how completely they burned the wood and how much air they drew.

Moisture had a moderate direct effect. At 1.5 kg/h, raising it from 20 to 40% lowers the modeled efficiency from 70 to 64%. That figure understates the harm, because wet wood is also harder to burn. In one study, a stove with its air inlet fully open burned wet oak no faster than 1.9 kg/h, well below its rate with seasoned oak [1].

### Accuracy

In the DOE tests, which were not used in the fit, the model's mean error was 3.2 percentage points and its median error 3.0 (Table 2). For a noncatalytic stove predicted only from tests of the other, the mean error rose to 5.2 points. The two stoves drew different amounts of air, and the type alone does not reveal that.

*Table 2. Errors in predicted efficiency, in percentage points.*

| Comparison | Tests | Median error | Mean error | Within 5 points |
|---|---|---|---|---|
| Model, tests used in the fit | 46 | 3.0 | 3.5 | 78% |
| Model, DOE tests | 27 | 3.0 | 3.2 | 78% |
| Average efficiency of the type, DOE tests | 27 | 3.1 | 3.5 | 74% |
| Model, noncatalytic stove left out of the fit | 19 | 4.3 | 5.2 | 63% |

The third row is a caution. Assigning each type its average efficiency from the first study did almost as well as the model. A comparison of annual heating costs can use one efficiency for each type of stove without much harm. The model is needed for other questions, such as the effect of wet wood and the flue temperature.

The flue temperatures of the 2014 stove test the physics more directly. The model predicted them from burn rate and moisture alone, with a mean error of 17 °F (9 °C) over a range from 164 to 437 °F (73 to 225 °C). Nothing in the model was fitted to that stove's flue temperatures.

### A modern stove and its certification report

The 2019 stove did better than its 1980s counterparts, and its efficiency also varied little (Table 3). It lost less because it burned more completely and, in a fast fire, drew about 40% less gas through the flue per kilogram of wood.

*Table 3. Efficiency of the 2019 stove, measured and predicted.*

| Burn rate, dry wood | Measured | Model, from the report's airflow and combustion | Model, from the type of stove |
|---|---|---|---|
| 0.82 kg/h | 79.1% | 80.6% | 66.0% |
| 0.95 kg/h | 76.5% | 80.1% | 67.3% |
| 3.79 kg/h | 73.1% | 69.7% | 64.8% |

The constants for the type underestimate a modern stove by 8 to 13 points, and they should be used only for older ones. Given the stove's own airflow and combustion efficiency, the model came within 4 points in every run. The heat transfer curve, fitted to stoves more than 30 years older, therefore still applies. The model exaggerates the decline at high burn rates. One possible reason is that the stove's blower ran at its highest setting in the fast run, which the model does not represent.

### Surface temperature as a guide to heat output

Heat leaves a stove through its surface, so surface temperature might reveal the output. The 2014 tests support the idea. For each one, we divided the heat predicted by the model by the radiation and convection expected from the average temperature of the top and sides. The result is the effective surface area, which should not change with the size of the fire. It averaged 20 ft² (1.9 m²) with a scatter of 11%, while the heat output varied by a factor of 2.5 (Figure 2).

![Heat output follows surface temperature in one stove](figures/stove_thermometer.png)

*Figure 2. In the 2014 stove, the heat predicted from the wood burned follows the heat expected from the surface temperature. The curve is fitted through one constant, the surface area. Neither quantity is a direct measurement of heat.*

The 2019 stove contradicts it. The same calculation gives an area of 24 to 26 ft² (2.2 to 2.4 m²) in the two slow runs and 59 ft² (5.5 m²) in the fast one. The extra heat must have left by paths that the surface thermometers do not see. Likely ones are the blower, the glass door and the hot flue pipe, but the report does not separate them.

A thermometer on top of the stove, where owners usually place it, is less informative still. The top of the 2019 stove was between 300 and 500 °F for 59% of the readings in a fire that delivered 49,400 Btu/h, and for 65% in one that delivered 12,900 Btu/h (Figure 3). A fresh load also cools the top, which took about half an hour to begin warming again in the fast fire. The temperature therefore shows where the fire is in its cycle more than how much heat it gives.

![Slow and fast fires overlap in griddle temperature](figures/stove_griddle.png)

*Figure 3. A slow and a fast fire both spend most of their time between 300 and 500 °F. Curves are measurements from the certification runs, starting when a load is placed on hot coals. The shaded band is the range reported by one owner.*

Consider the owner of such a stove, who adds three pieces of hardwood every hour and a half and sees 300 to 500 °F. That report fits either fire. The pieces in the certification tests averaged 4.1 lb (1.9 kg). At that weight, the owner would burn about 3 kg/h of dry wood. At half that weight, the burn rate and the heat would be about half as large. Only weighing the wood can tell the two apart.

### From the laboratory to the home

In the monitored homes, four older stoves averaged 54.7% and five certified stoves 66.8% [4]. At the same burn rates, the model expects 65.3 and 73.0%. Homes thus reached 84 and 91% of the modeled efficiency. The certified group contained two catalytic stoves and three noncatalytic ones, and we weighted the model accordingly. The study reports averages for a week that includes long periods of dying coals, which laboratory tests of single loads largely miss.

For the 2019 stove, the certified efficiencies multiplied by the factor of 0.91 give 67 to 72% at home, with the lower value for a fast fire. The factor rests on only five stoves, so the range is indicative.

The chimney adds two losses that efficiency tests leave out. After the fire dies, the warm chimney keeps drawing heated air from the room, and it draws a smaller flow even when cold. Measurements on three modern stoves in Germany put the first loss at 9,600 to 19,100 Btu per fire with the air inlet left open and 3,800 to 12,600 Btu with it closed [6]. The second was up to 92,000 to 167,000 Btu per month with the inlet open and 41,000 to 65,000 Btu with it closed. For a stove lit for six hours every evening with three pieces of 2 to 4 lb each hour and a half, which delivers 120,000 to 220,000 Btu, the midpoints amount to 8 to 16% of the heat with the inlet open and 4 to 8% with it closed. Closing the inlet is free, but it must wait until the coals are out.

By contrast, the air that the fire itself consumes is a small matter. Outdoor air must replace it, and warming that air by 50 °F (28 °C) takes 2% of the energy in the wood for a noncatalytic stove. For the open fireplace stove, it takes 6%.

### Cost of heat

A cord of mixed hardwood is commonly taken to hold 22 million Btu. At $300 a cord, heat from the evening fires described above costs $21 to $23 per million Btu, including the chimney losses. Electricity at 24 cents per kWh costs $70 per million Btu, so a heat pump matches that cost when its coefficient of performance is between 3.1 and 3.4. The [measured performance of installed heat pumps](installed-heat-pumps.md) spans that range, so neither system is always cheaper. The calculation gives no value to the labor of handling wood.

### Limits of the model

The fitted stoves date from the 1980s, and only five were used. The results for modern stoves rest on one certification report with three runs. Those runs were made by a laboratory for the manufacturer, under conditions chosen to be repeatable.

Laboratory stoves were connected to about 15 ft (4.6 m) of flue, and the heat from the exposed pipe is counted as useful. A stove that vents directly into a chimney will deliver less. The model gives averages over a load and does not predict how heat output changes from hour to hour.

Finally, a stove heats the room that it is in. The model predicts heat delivered to that room and does not estimate how much of it reaches the rest of the house.

## Conclusions

For a wood stove, unlike an oil boiler or a heat pump, a constant efficiency is a reasonable assumption, provided that it is the efficiency achieved in homes. Smoldering and overfiring lose heat in different ways and in similar amounts. In fair comparisons, a modern noncatalytic stove should be credited with roughly 70%, somewhat below its label, and an older airtight stove with about 55%.

The wood itself is the larger unknown. A homeowner who weighs ten pieces will know more about the stove's output than a thermometer can tell, because the top of the stove spends most of its time in the same range in fires that differ almost fourfold in heat.

The most useful next test would be a stove in a home with weighed wood and heat pumps on a meter. On cold evenings, the drop in the heat pumps' output when the stove is lit would measure the heat that reaches the rooms they serve.

## Code and data

The model is in `model/stove.py` and the test data are in `model/data/`. `python -m model.validate_stove` reproduces the results.

## References

1. Shelton and Gay (1986). *Evaluation of Low-Emission Wood Stoves*. Shelton Research, final report on contract A3-122-32 for the California Air Resources Board.
2. Jaasma and Shelton (1988). *Technology for Efficiency Measurement of Woodburning and Other Solid Fuel Appliances: Phase III Report*. DOE/CE/23858-T5. https://www.osti.gov/biblio/6842612
3. Butcher, Trojanowski and Wei (2014). *Cord Wood Testing in a Non-Catalytic Wood Stove*. BNL-106158-2014-IR. https://www.osti.gov/biblio/1193192
4. OMNI Environmental Services (1992). *In-Home Demonstration of the Reduction of Woodstove Emissions from the Use of Densified Logs*. https://www.osti.gov/biblio/10178450
5. OMNI-Test Laboratories (2019). *Certification Test Report, Model: Dauntless FlexBurn*. Report 0061WS104E, prepared for Hearth and Home Technologies. https://downloads.hearthnhome.com/communications/EPA%20Test%20Report%20Summaries/Vermont%20Castings/Dauntless_Non-Catalytic_WebsiteReport.pdf
6. Hartmann, Mack and Volz (2017). *Quantification of energy losses during wood combustion in stoves*. Technology and Support Centre (TFZ), Straubing, Germany.
