# Heat Losses of Ducts and the Efficiency of Propane Heating

## BLUF

The efficiency on a furnace label ends where the ducts begin. We modeled the heat that forced-air ducts lose and the efficiency of propane furnaces and condensing boilers, and compared both models with measurements in homes and laboratories.

In a house of 1,600 ft² (150 m²) at 25 °F (−4 °C), a 95% propane furnace with bare, unsealed ducts in an unheated basement delivers about 74% of its fuel energy as useful heat. A room heater with the same rating and no ducts delivers about 94%. Sealing the ducts and adding R-8 insulation recovers about half of the difference.

The duct model was tested against two sets of homes. For 22 homes measured in winter, it predicted that 75% of the furnace's heat would benefit the average house, and the measured value was 71%. For 17 individual homes, its mean error in delivered heat or cooling was 7.1 percentage points. The model can therefore compare types of systems, but a leakage test is a better basis for work on a particular set of ducts.

A condensing propane boiler exceeds 90% only when water returns from the house below about 125 °F (52 °C). Baseboards designed for 180 °F (82 °C) water rarely allow it in cold weather.

## Introduction

Homeowners compare furnaces and heat pumps by the efficiency on the label. The label describes the equipment alone. If ducts carry the heat, some leaks out or passes through the duct walls before it reaches a room. The same losses apply to a furnace and to a central heat pump, but not to a ductless heat pump, a room heater or a stove.

Not all of the lost heat is wasted. Heat that escapes in a basement warms the basement, and the floor above then loses less. A useful model must therefore answer two questions. How much heat fails to come out of the registers, and how much of it helps the house anyway?

Propane adds a third question. Most tests of gas equipment use natural gas, whose flue gas holds more water vapor for the same energy. Results for natural gas thus need a correction before they apply to propane.

This paper presents a model for each part. The duct model starts from the size, leakage, insulation and location of the ducts. The propane model starts from the chemistry of the flue gas.

All efficiencies use the higher heating value, which counts the heat in the water vapor of the flue gas, as US ratings do.

## Methods

### Ducts

The model follows air from the rooms, through the return ducts to the furnace, and through the supply ducts to the registers. Return ducts draw in cold air through leaks. Supply ducts leak warm air. Both lose heat through their walls according to

$$\frac{T_{out} - T_{space}}{T_{in} - T_{space}} = \exp\left(-\frac{UA}{\dot m c_p}\right)$$

where $T_{space}$ is the temperature around the duct, $UA$ is the thermal conductance of the duct wall, and $\dot m c_p$ is the heat capacity flow of the air. Proposed ASHRAE Standard 152 uses the same balance [1]. We call the heat that leaves the registers, divided by the heat put into the ducts, the *delivery efficiency*.

A share $f$ of the lost heat still benefits the house. It follows from two thermal resistances, one between the house and the duct space and one between the duct space and the outdoors [2]. The same resistances set the temperature of the duct space, so one number describes each location. The *distribution efficiency* adds the recovered heat:

$$\eta_{dist} = \eta_{del} + f\,(1 - \eta_{del})$$

We used 0.6 for unheated basements, because two simulation studies imply values from 0.58 to 0.72 [2, 3]. For crawlspaces we used 0.39, the average measured in eight manufactured homes whose ducts ran in the insulated floor [4]. For vented attics we used 0.1, from a draft of the standard [5].

Two quantities were fitted: the resistance of a bare duct, and the fraction of the printed insulation value that a whole duct system achieves. The fit used six simulated basement cases [2, 3] and the average conduction loss in the 17 homes described below. Duct areas are averages from 14 New York homes [6], and typical leakage is 18% of the airflow before sealing and 8% after [7].

### Propane equipment

The heat lost up the flue depends on the temperature of the flue gas, its oxygen content and the fuel. We computed it from the composition of the gas. Below the dew point, the gas is assumed to be saturated and the rest of its water to have condensed.

A furnace is described by its label efficiency, which is a seasonal average measured in a laboratory. We subtract 3.8 points for installation, the midpoint of two estimates reported below. The fan uses 510 W per 1,000 cfm (0.30 W per m³/h), a typical value from field studies [8], and its electricity also becomes heat.

In a condensing boiler, the returning water cools the flue gas. The model assumes that the gas leaves at a fixed difference from the water temperature. That difference and the heat lost through the cabinet were fitted to six tests of one natural gas boiler [9].

### Test data

The duct model was tested on 17 California homes, each measured before and after its ducts were sealed and insulated [7]. The study measured airflow, leakage and delivered heat or cooling separately. It did not report the insulation or temperatures of each home, so we assumed typical values, and we treated cooling as the mirror image of heating.

The model was also compared with the average of 22 all-electric homes in the Northwest, tested in winter with most of their ducts in crawlspaces [13]. The outdoor temperature averaged 39 °F (4 °C). The efficiency of the ducts came from a comparison with portable electric heaters, which have no ducts. No result from these homes was used to set the model. The study measured the leakage at a test pressure but did not divide it between supply and return ducts, so we assumed equal shares, and an average pressure at the leaks of half that at the furnace.

The flue gas calculation was compared with field readings from nine natural gas furnaces, which were then removed and tested in a laboratory [10]. The boiler model was compared with one combustion reading from a home in Ithaca, New York [11].

## Results

### Duct losses in homes

In the 17 homes, the ducts delivered 64% of the heat or cooling put into them before the work and 76% after it. The model predicted the individual results with a mean error of 7.1 points (Figure 1). Assigning every home the overall average would give 9.3 points. The model predicted an average gain from the work of 14.9 points, and the measured gain was 12.7.

![Predicted and measured delivery efficiency of ducts](figures/duct_homes.png)

*Figure 1. Leakage, airflow and floor area explain much of the difference between homes, but not all of it. Each home appears twice, before and after its ducts were sealed and insulated.*

Leakage was the more predictable loss. It carried away about the same percentage of the heat as of the air. Conduction was less predictable and did not improve with the work. It averaged 16% both before and after R-6 insulation was added, partly because sealed ducts carry more air to the registers.

The fit agrees that insulation accomplishes less than its label suggests. The duct systems behaved as though they had 19% of the printed insulation value. Some ducts usually stay bare, such as those inside walls, and insulation does not prevent the loss of heat stored in the metal each time the furnace stops. The low value may also absorb errors in the assumed duct areas.

### Homes in winter

For the average of the 22 winter homes, the model predicted that 59% of the heat would come out of the registers and that 75% would benefit the house. The measured values were 56 and 71%. Other plausible assumptions about the leaks moved the second prediction only between 73 and 77%.

The model understates the benefit of sealing. Sealing the ducts of six of these homes raised the measured efficiency from 69 to 83%, a gain of 14 points. The model predicts about 7 points if the six homes otherwise resembled the average. A few of them also received insulation, which explains some of the difference.

Two more homes in the study had all their ducts inside the heated space. Only 67% of the heat came out of their registers, yet 98% benefited the house.

### The heat that comes back

In the eight manufactured homes, 71% of the furnace's heat came out of the registers, yet 82.5% benefited the house. On average, 39% of the missing heat was recovered. When we predicted each home from the recovery in the other seven, the mean error was 3.7 points. The 22 winter homes recovered 34%.

Basements return more. A simulation of a Minneapolis house with bare basement ducts found that 54% of the heat came out of the registers and 83% benefited the house [3]. Table 1 gives the model's results by location.

*Table 1. Heat that benefits a 1,600 ft² (150 m²) house, as a percentage of the output of a 60,000 Btu/h furnace, at 25 °F (−4 °C). Uninsulated attic ducts are not shown, because no test covers them.*

| Location of ducts | Bare, unsealed | Sealed | Sealed, R-8 insulation |
|---|---|---|---|
| Heated space | 100% | 100% | 100% |
| Unheated basement | 79% | 82% | 89% |
| Crawlspace | 64% | 69% | 81% |
| Vented attic | not shown | not shown | 68% |

The basement values may be optimistic. Estimates for eight New York homes by two test methods of the draft standard ranged from 53 to 82% and averaged 69% [6]. Some of those homes had ducts in attics or in the heated space.

### Low airflow

Modern heat pumps save energy by running slowly. In ducts, slower air has more time to cool. When the model's heat and airflow both fall to 40% of full, the distribution efficiency of bare basement ducts falls from 76 to 62% (Figure 2). With sealed and insulated ducts, it falls from 87 to 78%. We found no field measurements of this effect to test the prediction. Another analysis expects a similar penalty of 15 to 25% for modulating furnaces with ducts outside the heated space [12].

![Ducts waste more heat at low airflow](figures/duct_airflow.png)

*Figure 2. Ducts waste a larger share of the heat when a variable-speed heat pump slows down. Curves are the model, for basement ducts at 25 °F (−4 °C).*

### Furnaces as installed

For eight of the nine furnaces, our flue gas calculation matched the efficiency reported by the source within 0.3 points. Both start from the same flue readings, so the agreement confirms the calculation and not the readings. The ninth has a reported flue temperature of 555 °F (291 °C), which is impossible for a condensing furnace, and the source marks it as doubtful.

After 15 to 24 years of use, the furnaces still reached their label efficiency in the laboratory. In the homes, however, their steady efficiency read 6.4 points lower on average. Most were moving too little air, because of undersized ducts or low fan settings. When the laboratory reproduced the pressures of the homes, the penalty was only 1.2 points. The true cost of a typical installation probably lies between the two.

### Propane compared with natural gas

Propane contains less hydrogen for its energy, so it makes less water vapor. At the same flue temperature and oxygen content, a furnace that does not condense is 1.8 points more efficient on propane.

The advantage disappears when the equipment condenses. With 5% oxygen, water begins to condense from propane flue gas at 124 °F (51 °C), compared with 131 °F (55 °C) for natural gas. Propane therefore needs cooler water to benefit (Figure 3). Below that temperature the two fuels perform alike.

![Condensing boilers need cool water](figures/condensing_water.png)

*Figure 3. A condensing boiler loses its advantage when the water returns warm. Points are laboratory tests of one natural gas boiler, to which the model was fitted.*

The model fits the six laboratory tests within 1.3 points. For the boiler in Ithaca, which was not used in the fit, it predicted a combustion efficiency of 88.4% with water at 144 °F (62 °C). The reading was 89%.

Warm water is the usual condition in practice. A study of 11 larger buildings in Minnesota found water entering the condensing boilers far above the 80 °F (27 °C) of the rating test [14]. The study estimated from manufacturers' curves that the boilers averaged 88.4%, compared with a rated 94%.

### Useful heat from a gallon

A gallon of propane contains 91,452 Btu. Table 2 shows how much of it reaches the house.

*Table 2. Useful heat from propane for a load of 17,000 Btu/h at 25 °F (−4 °C), including the installation penalty for furnaces.*

| Equipment | Efficiency | Useful heat per gallon |
|---|---|---|
| Room heater or furnace without duct losses, 95% label | 94% | 85,700 Btu |
| Furnace, 95% label, sealed R-8 basement ducts | 84% | 76,400 Btu |
| Furnace, 95% label, bare basement ducts | 74% | 67,700 Btu |
| Furnace, 80% label, bare basement ducts | 62% | 56,500 Btu |
| Condensing boiler, water returning at 110 °F (43 °C) | 93% | 85,100 Btu |
| Condensing boiler, water returning at 150 °F (66 °C) | 88% | 80,300 Btu |

The furnace efficiencies count the fan's heat but not its electricity, which adds about 130 to 170 W on average.

### Limits of the model

No test covers a complete system of propane furnace and ducts in a cold climate. The measured duct losses come from California attics and from crawlspaces and insulated floors in the Northwest. The basement results rest on simulations, which we could not check against homes. The model does not count the outdoor air that enters a house when supply and return leaks are unequal, which would raise the losses, or the drafts and uneven temperatures that ducts can cause.

The condensing boiler model rests on one unit and one field reading. It assumes 5% oxygen in the flue gas. A boiler that runs at very low loads or also heats water in a tank will lose more. In two Ithaca homes, complete systems with hot water delivered only 65 and 67% of their energy input [11].

## Conclusions

A fair comparison of heating systems should charge ducted systems for their ducts. For bare ducts in an unheated basement, the charge is about a fifth of the heat, which is more than the difference between an 80% and a 95% furnace.

The penalty bears most on a decision that many homeowners now face, whether to put a central heat pump on existing ducts or to install ductless units. The ducts take their share of either system's heat, and they probably take more from a heat pump that runs slowly. Sealing and insulating them should be part of the price of a central heat pump unless they run through heated space.

For a propane boiler, the baseboards decide the efficiency. Before paying for a condensing model, a homeowner should learn how cool the water can run on a cold day and still heat the house.

A test of ducts in cold-climate basements, with portable electric heaters as the reference, would do the most to reduce the uncertainty.

## Code and data

The models are in `model/ducts.py`, `model/propane.py` and `model/combustion.py`. Running `python -m model.validate_ducts` reproduces the results. The data and their sources are in `model/data/duct_tests.csv`, `duct_cold_homes.csv`, `duct_home_efficiency.csv`, `duct_benchmarks.csv`, `furnace_tests.csv` and `boiler_tests.csv`.

## References

1. Siegel, J., McWilliams, J., and Walker, I. (2002). *Comparison between predicted duct effectiveness from proposed ASHRAE Standard 152P and measured field data for residential forced air cooling systems*. Lawrence Berkeley National Laboratory. https://doi.org/10.2172/795371
2. Andrews, J. (1994). *Measurement of thermal regain in duct systems located in partially conditioned buffer spaces*. Brookhaven National Laboratory. https://doi.org/10.2172/10108333
3. Treidler, B., and Modera, M. (1994). *Thermal performance of residential duct systems in basements*. Lawrence Berkeley Laboratory. https://doi.org/10.2172/10129027
4. Davis, B., and others (1996). *Field measurements of heating system efficiency in nine electrically-heated manufactured homes*. Ecotope. https://doi.org/10.2172/279656
5. Walker, I. (2001). *Sensitivity of forced air distribution system efficiency to climate, duct location, air leakage and insulation*. Lawrence Berkeley National Laboratory, LBNL-43371. https://doi.org/10.2172/792920
6. Andrews, J. (1996). *Field comparison of design and diagnostic pathways for duct efficiency evaluation*. Brookhaven National Laboratory. https://doi.org/10.2172/266695
7. Jump, D., Walker, I., and Modera, M. (1996). *Field measurements of efficiency and duct retrofit effectiveness in residential forced air distribution systems*. Lawrence Berkeley National Laboratory, LBNL-38537. https://doi.org/10.2172/489642
8. Walker, I., and Lutz, J. (2005). *Laboratory evaluation of residential furnace blower performance*. Lawrence Berkeley National Laboratory. https://doi.org/10.2172/860385
9. Butcher, T. (2007). *Performance of integrated hydronic heating systems*. Brookhaven National Laboratory. https://doi.org/10.2172/924431
10. Brand, L., and others (2015). *Improving gas furnace performance: a field and laboratory study at end of life*. Partnership for Advanced Residential Retrofit. https://doi.org/10.2172/1220425
11. Arena, L., and Faakye, O. (2013). *Optimizing hydronic system performance in residential applications*. Consortium for Advanced Residential Buildings. https://www.nlr.gov/docs/fy14osti/60200.pdf
12. Andrews, J. (2002). *Duct retrofit strategy to complement a modulating furnace*. Brookhaven National Laboratory. https://doi.org/10.2172/804678
13. Palmiter, L., and Francisco, P. (1994). *Measured efficiency of forced-air distribution systems in 24 homes*. Ecotope, ACEEE Summer Study on Energy Efficiency in Buildings. https://www.aceee.org/files/proceedings/1994/data/papers/SS94_Panel3_Paper20.pdf
14. Landry, R., and others (2016). *Commercial condensing boiler optimization*. Center for Energy and Environment. https://www.mncee.org/sites/default/files/report-files/386675.pdf
