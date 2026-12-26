# How Efficient Are Heat Pumps Once Installed in Homes?

## Bottom line up front (BLUF)

Heat pumps are rated in laboratories, and many use far more electricity in homes than those tests imply. We compared a laboratory-based model with 58 heat pumps metered in 44 homes and found that the size of the gap depends on the type of system.

Ductless units that serve a single room or zone came close to laboratory efficiency. The typical unit reached 99% of it, and a separate study of 160 mostly single-zone heat pumps in Maine agrees. Ducted systems and ductless systems with several indoor units reached only 72 and 71%. In an average Maine home, those shortfalls would raise the electricity used for heating by more than a third.

The spread between homes is wider than the difference between types. The middle half of multi-zone systems ranged from 55 to 101% of laboratory efficiency. An honest estimate for a homeowner is therefore a range, and the model described here produces one. It removes the average error of the laboratory model, but its prediction for a single home is typically still off by 24%.

## Introduction

A heat pump moves heat from outdoor air into a house. Its efficiency is the coefficient of performance (COP), the heat delivered divided by the electricity used. Averaged over a winter, this is the seasonal COP. A unit with a seasonal COP of 3 uses a third as much electricity as a resistance heater, and one with a seasonal COP of 2 uses half as much. The difference can decide whether a heat pump costs less to run than an oil boiler.

COP is measured in a laboratory, with the compressor held at a fixed speed, the air supply controlled and the coils free of frost. A home provides none of these conditions. The unit chooses its own speed, starts and stops, melts frost off its outdoor coil and draws power while it waits. It may also push air through leaky or undersized ducts. Published field studies report average seasonal COPs from about 2.4 [1] to 3.2 [2], but such averages do not show how much of the shortfall is due to cold weather and how much to installation. A COP of 2.4 may be good performance in a cold week and poor performance in a mild one.

How far do installed heat pumps fall below the laboratory under the same weather and load, and what explains the difference? We answer by running a laboratory-based model through the hours that each unit actually experienced. The answer depends mainly on whether the system has one indoor unit, several indoor units or ducts.

## Methods

### Laboratory model

The reference is a [model of variable-speed heat pumps](heat-pump-model.md) calibrated to laboratory tests. It predicts electricity use from the outdoor temperature and the heat delivered. It includes average allowances for frost, for cycling on and off at low load, and for standby power. A gap between this model and a home is therefore what remains after weather, load and those routine losses are accounted for.

### Field data

Two studies published hourly or more frequent measurements of both heat and electricity (Table 1). In each, heat was calculated from the airflow and the temperature rise across the indoor unit. The third study, from Maine, published only averages, so we reserved its performance curve for an independent test.

*Table 1. Field studies.*

| Study | Location and winter | Systems | Used here |
|---|---|---|---|
| Cadmus [1] | Massachusetts and New York, 2020–2021 | Ductless and ducted | 47 heat pumps, 33 homes |
| NREL [3] | Washington and Montana, 2021–2022 | Ducted | 11 heat pumps, 11 homes |
| Efficiency Maine [2] | Maine, 2024–2025 | Nearly all ductless, single-zone | Averages of 160 heat pumps, 78 homes |

From the Cadmus data we used December through March. The heat record of some units is blank for weeks while they draw full power, which indicates a failed sensor. We dropped any month in which a unit recorded no heat during more than 5% of the hours when it drew over 0.3 kW. The medians reported below changed by no more than 0.02 when that limit was varied from 2 to 50%. We also dropped hours with resistance heating, whose heat cannot be separated from that of the heat pump.

NREL published temperatures and power each minute, but not heat. We reconstructed heat from the airflow calibration in the report. The resulting COPs match those published to within about 10% at 11 of 12 homes, and we left out the twelfth.

### Comparison

For each hour we asked the model how much electricity the unit should have needed to deliver the heat that it did deliver. The sum over the winter, divided by the electricity measured, is the *field factor*. A factor of 0.8 means that the COP was 20% below the laboratory. Measured electricity includes fans, defrosting and time spent off, but not resistance heat.

The NREL units were modeled from their own ratings. Cadmus did not report which products were installed, so we used the generic laboratory model, with a maximum output of 1.5 times the peak heat used. Changing that ratio to 1 or 2.5 moved the median factors by at most 0.05.

### Installed model

The installed model divides the electricity predicted by the laboratory model by two numbers. The first depends on the type of system and has a low, typical and high value, taken from the quartiles of the field data. The second depends on outdoor temperature and is the same for all systems. We tested the model by predicting each unit's electricity from the other homes only, and by predicting the Maine curve.

## Results

### The gap depends on the type of system

The typical single-zone ductless unit matched the laboratory, whereas the typical ducted or multi-zone unit used about 40% more electricity than the laboratory model predicts (Figure 1, Table 2).

![Single-zone units come closest to laboratory efficiency](figures/installed_factor.png)

*Figure 1. Single-zone units come closest to laboratory efficiency. Each point is one heat pump over one winter.*

*Table 2. Seasonal COP in the home as a percentage of the laboratory model.*

| System | Heat pumps | Lower quartile | Median | Upper quartile | Median seasonal COP |
|---|---|---|---|---|---|
| Ductless, single-zone | 8 | 84% | 99% | 100% | 3.3 |
| Ductless, multi-zone | 28 | 55% | 71% | 101% | 2.4 |
| Ducted | 22 | 58% | 72% | 84% | 2.3 |

Eight single-zone units are too few to settle the matter alone, and by themselves they do not differ from the multi-zone units with statistical confidence (*p* = 0.12). The Maine study supplies the missing evidence. Its units averaged a COP of 3.15 over the season. When we give the laboratory model their average ratings and output, it predicts their COP to within a median of 7% across outdoor temperatures from −9 to 59 °F (−23 to 15 °C).

Among multi-zone systems, the number of indoor units may matter as well. The four systems with four or five indoor units reached 38 to 63% of laboratory efficiency, compared with a median of 74% for those with two or three. A larger outdoor unit cannot always slow down enough to serve one room, which would explain the pattern, but four systems cannot establish it.

The two studies of ducted systems agree in direction but not in size. The median was 69% for Cadmus and 76% for NREL.

### The gap widens in mild weather

Relative to the laboratory, every type of system did worst when it was warm. Between 40 and 60 °F (4 and 16 °C), the field factor was typically 19% below its value at 20 to 30 °F (−7 to −1 °C). Below 10 °F (−12 °C) it was 10% higher. COP itself is still highest in mild weather, but it does not climb as steeply as the laboratory model expects. At such times a heat pump needs to deliver little heat, so it cycles, and the power used by fans and electronics becomes a larger share of the total.

The Maine units show the same pattern (Figure 2), although no temperature factor was fitted to them. Correcting for it reduced the median error in their COP from 7 to 4%. Below 0 °F (−18 °C) the correction overshoots slightly, and the installed model is about 3% too optimistic.

![The installed model tracks metered efficiency in Maine](figures/installed_maine.png)

*Figure 2. The installed model tracks metered efficiency in Maine. Both curves use the average ratings of the metered units, and neither was fitted to the points.*

### Ducted homes lose most of their efficiency while heating

The NREL measurements show where the electricity went (Figure 3). Defrosting and standby together took a median of 4.5% of the heat pump's electricity and never more than 10%. The larger loss occurred while the units were heating. Their median COP in that state was 2.5, against 3.0 in the laboratory model.

![Most of the loss in ducted homes occurs while heating](figures/installed_losses.png)

*Figure 3. Most of the loss in ducted homes occurs while heating. Each point adds one more loss to those on its right, except in Home 8, which exceeded the laboratory model.*

The data do not identify the cause of that loss. The authors of the study found that seven of their 12 units matched their ratings when running steadily, and that low airflow did not consistently explain the others [3]. Home 7 illustrates what can go wrong. Its return duct was undersized, it defrosted often, and its COP was less than half that of the laboratory model.

Resistance heat was a separate cost. It supplied a median of 14% of the heat, and up to 29%. Including it lowered the median seasonal COP from 2.4 to 1.9. At Home 8, which had the most efficient heat pump, it cut the COP from 3.0 to 2.1.

### Accuracy and range

The installed model corrects the average but cannot predict an individual home well (Table 3). The laboratory model underestimated electricity use by about a quarter on average, and the correction removed that bias. The typical error of a single prediction fell only from 32 to 24%.

*Table 3. Errors in predicted winter electricity, for homes withheld from the correction.*

| System | Heat pumps | Laboratory model: median error | Laboratory model: average bias | Installed model: median error | Installed model: average bias |
|---|---|---|---|---|---|
| Ductless, single-zone | 8 | 8% | −8% | 10% | −7% |
| Ductless, multi-zone | 28 | 37% | −31% | 34% | +2% |
| Ducted | 22 | 34% | −34% | 22% | 0% |
| All | 58 | 32% | −29% | 24% | 0% |

*Errors are logarithms of predicted over measured electricity, which for small errors equal the fractional error.*

What remains is variation between homes, which the type of system does not explain. The range from the lower to the upper quartile is a fair description of it. By construction it should contain half of new homes, and it contained 47% of those withheld.

For single-zone units, we took the range from the Maine study instead, because eight units understate it. The middle half of the 111 Maine units that can be read from the published figure lay between 19% below and 15% above the median COP. Ratings explained at most 14% of that variation [2], and its authors suspect that the way people run the units matters more.

### What this means for a homeowner

Table 4 applies the model to a house with the average heat loss of the Maine study, 25.7 kBtu/h (7.5 kW) at 5 °F (−15 °C), over the year ending in March 2026. The house needs about 18,300 kWh of heat. The same heat pump would use about 5,600 kWh if it performed as in the laboratory.

*Table 4. Estimated heating electricity for an average Maine home.*

| System | Typical COP | Range of COP | Typical electricity, kWh | Range, kWh |
|---|---|---|---|---|
| Ductless, single-zone | 3.2 | 2.6 to 3.8 | 5,600 | 4,900 to 7,000 |
| Ductless, multi-zone | 2.4 | 1.8 to 3.3 | 7,700 | 5,500 to 10,000 |
| Ducted | 2.4 | 1.9 to 2.8 | 7,600 | 6,600 to 9,500 |

*Ranges cover the middle half of installations. Resistance heat is not included.*

The estimates assume that every system heats the whole house equally well. A single-zone unit heats one area, so matching a ducted system would take several of them.

### Limits of the comparison

Heat is hard to measure in a home. Both studies inferred airflow from the power or current of the fan, and an error in airflow becomes an equal error in COP. Some of the spread in Figure 1 is therefore measurement error. The three highest points, at 124 to 160% of the laboratory model, are more likely to reflect faulty measurement than exceptional machines. The ranges in this paper may accordingly be too wide, while the medians are less affected.

A second limit is that the Cadmus units are of unknown make. A factor below 1 may mean that a unit was a weaker product and not that it was poorly installed. For a homeowner choosing between types of system, the distinction matters little, but the factors should not be read as a measure of installers' work.

The homes were also not a random sample, and the equipment behind the factors dates from 2021 or earlier. The newer Maine units did better than those in two earlier studies in the same state [2], so future systems of every type may do better than these results suggest.

## Conclusions

Laboratory efficiency is a good guide to a ductless heat pump that serves one zone. It is a poor guide to ducted and multi-zone systems, which typically use about 40% more electricity than a laboratory model predicts for the same weather and heat. Heating comparisons that apply one efficiency to every heat pump therefore mislead most for the systems designed to heat a whole house from one outdoor unit.

A homeowner should be shown a range and told what moves a system within it. The clearest choice is the type of system: where the layout allows, single-zone units are the safer option compared with one outdoor unit that serves many rooms. In ducted homes, the controls should run resistance heat only when the heat pump cannot keep up. A check of the ducts is also sensible, although here the evidence is a single home.

The most useful next measurement is of multi-zone systems, whose efficiency varied the most and for which we found no explanation in the data. Recording the product, its size and how many rooms call for heat at once would show whether the poor results come from oversized outdoor units.

## Code and data

The model is in `model/installed.py`, and `python -m model.validate_installed` reproduces the results. `model/extract_field_data.py` condenses the published measurements into the tables in `model/data/`. The Cadmus and NREL measurements are distributed by the US Department of Energy at https://heatpumpdata.energy.gov.

## References

1. Cadmus (2022). *Residential ccASHP Building Electrification Study*. https://neep.org/sites/default/files/media-files/residential_ccashp_building_electrification_study_cadmus_final_031022_public.pdf
2. Efficiency Maine Trust (2026). *Assessment of Heat Pumps in Maine Homes*. Prepared by Ridgeline Energy Analytics and Demand Side Analytics. https://www.efficiencymaine.com/docs/Efficiency_Maine_Whole_Home_Heat_Pump_Study_2026.pdf
3. Winkler and Ramaraj (2023). *Field Validation of Air-Source Heat Pumps for Cold Climates*. NREL/TP-5500-84745. https://www.osti.gov/biblio/1973090
