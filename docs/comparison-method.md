# What a Heating System Costs, Emits and Withstands

## BLUF

The cheapest system to run is not always the cheapest to own, the cleanest or the most resilient. We extended the yearly comparison of seven heating systems with the price of equipment, greenhouse gases, and a score for resilience to outages, price jumps and shortages.

We applied the method to an invented old house in Augusta, Maine, which needs 103 million Btu a year. Ductless heat pumps there save $1,850 a year in energy over an oil boiler. If the whole house is converted before rebates, the equipment uses up that saving: both cost about $5,650 a year in all. The heat pumps emit 85% less greenhouse gas than oil. Wood from an ordinary mixed harvest emits as much as oil when counted over 40 years.

No system leads in everything. Only a stove works without electricity. A portable generator runs any boiler, but only about two thirds of the heat pumps this house needs on a very cold night.

The prices are the weakest part: published sources differ by a factor of two. The resilience score is our own design, and its total depends on how much each shock matters to the owner. Use a contractor's quote and read the three separate scores.

## Introduction

A homeowner who compares heating systems by the yearly bill leaves out three questions. What does the change cost? What does it do to the climate? And what happens when the power fails or prices jump?

Published answers exist for parts of these questions, but often in a form that favors one side. Equipment prices are quoted from cheap projects or dear ones. Electricity is counted by the average power plant or by the dirtiest. Wood is called carbon neutral, or worse than coal. Each of these choices can reverse a ranking.

This paper states the choices we made, their sources, and how much they matter. The energy that each system uses comes from the models described in the other papers. The result covers heating alone, without hot water or cooling.

## Methods

### Price of equipment

Each system is sized for the house, so a larger house needs more ductless units or a larger central heat pump. We took a low and a high installed price from two sources and used their average (Table 1). In Maine the middle price for ductless units is the state program's own example. We converted all prices to late 2026 with the consumer price index.

**Table 1. Installed prices, before rebates.**

| System | Low | High | Life | Service per year |
|---|---|---|---|---|
| Ductless heat pump, each outdoor unit | $5,000 [1] | $9,050 [2] | 15 years | $115 |
| Central heat pump, per ton (12,000 Btu/h at 5 °F) | $3,300 [3] | $8,660 [2] | 15 years | $170 per unit |
| Gas or propane boiler, condensing | $6,800 [3] | $13,500 [4] | 25 years | $180 |
| Oil boiler | $6,300 [3] | $13,500 [4] | 23 years | $195 |
| Stove with hearth and chimney liner | $5,400 [5] | $8,850 [3] | 18 years | $220 |
| Electric baseboards, per 1,000 Btu/h | $88 [3] | $270 [3] | 23 years | none |

The high price for heat pumps is the average of 2024 invoices in a study of Massachusetts rebates, which covered 1,047 projects from 2023 and 2024 [2]. We left out the federal estimate of $2,030 for a ductless unit [3], because the recent projects that we found cost at least twice as much.

The yearly cost of equipment is a loan payment over its usual life, at 3% interest above inflation. Prices assume that the house already has radiators for a boiler, ducts for a central heat pump and a flue for a stove. The federal tax credit for heat pumps ended with 2025 [6], and state rebates differ, so the page asks for the price after rebates.

### Greenhouse gases

We count carbon dioxide, methane and nitrous oxide by their warming over 100 years, and call the sum CO₂e.

**Fuels.** Emissions include the supply of the fuel. For oil and propane we used the factors of the US standard for home energy ratings [7]. For natural gas we combined the federal factor for burning [8] with the supply factors that the National Laboratory of the Rockies uses for power plants [9]. Those assume that 2.3% of the gas leaked in 2022 and that the leaks shrink by 30% by 2030. Gas burned at home and at a power plant thus counts alike.

**Electricity.** Two rates are in common use, and they answer different questions. The *average* rate divides the emissions of all power plants by their output. The *long-run marginal* rate estimates what a lasting new load adds, including the plants that are built because of it. A new heating system is such a load, and the rating standard also uses this rate [7]. We therefore used it, averaged over 15 years from 2027 for the grid region of the county [9]. The page can switch to the average rate of 2023 [10].

**Refrigerant.** A three-ton heat pump holds 7.9 lb of refrigerant, leaks 5.8% of it a year, and loses 15% when it is scrapped [11]. We scaled the amount to the size of the equipment and used R-32, one of the two refrigerants in new units. The older R-410A warms three times as much.

**Wood.** Burning wood releases more CO₂ than burning oil for the same heat. A growing forest takes it back, but the timing depends on the wood. The Manomet Center modeled this for Massachusetts forests [12]:

- Wood from a mixed harvest breaks even with oil after 15 to 30 years, and with natural gas after 60 to 90 years.
- Logging leftovers would have rotted anyway. They break even with oil in under 5 years and with natural gas in about 10.

We count the share of the chimney's CO₂ that is still in the air, on average over 40 years of steady burning. For a mixed harvest this share is 77%. It follows from the study's result that total emissions from 2010 to 2050 would be 7% to 34% below those of oil heat, with a median of 15.5% over six harvest scenarios. For leftovers we assumed that they would have decayed at 10% a year, which gives 25%. This rate also reproduces the study's break-even times: 2 years against oil, 10 against gas heat and 28 against gas power, where the study gives under 5, 10 and 30.

Making the equipment is left out.

### Resilience

We found no published index that rates home heating systems for outages, prices and shortages together. A review by the National Renewable Energy Laboratory concluded that no single metric can express resilience for everyone [13]. We therefore built three scores with a physical meaning and show them next to the total. The construction follows usual steps for composite indicators: scale each part, weigh the parts, and test how the weights affect the ranking [14].

**Power outage.** The score is the share of the heat on a very cold night that stays on. A stove scores 100. Everything else scores 0 without a generator, including gas, oil and propane boilers, because their pumps, burners and controls need electricity. With a portable generator of 4.5 kW, a common size for backup heat [5], the score is the generator's power divided by the power the system draws.

The page adds two facts that no equipment changes. One is the time without power of the average customer in the state from 2015 to 2025 [15]. The other is the *hours of safety* [16]: we simulate the house in the coldest three days of a typical year, turn off the heat, and count the hours until the rooms fall below 50 °F and 40 °F.

**Price jump.** For each fuel we found the largest rise of the state's home price from one year to the next since 2000 [17]. The score compares the dollars that this rise adds to the bill. The system with the largest increase scores 0, and a system without any increase would score 100. Dollars matter more to a household than percentages: a small bill can double with less harm than a large bill can rise by half.

No agency records the price of firewood, so we gave it the median rise of the other fuels.

**Shortage.** A house is protected from a shortage by a store of its own, or by a supplier who can switch between sources. Stored fuel scores by the number of midwinter days that it lasts, and 30 days or more score 100. We assumed 240 gallons of oil, 190 gallons of propane, or wood for the whole winter. Electricity scores by the variety of its sources, as the chance that two kWh come from different ones (Simpson's index). Natural gas has neither protection and scores 0.

The total is the average of the three. We also computed it for all weights in steps of 10%, and the page shows the best and the worst place that each system takes.

## Results

Table 2 shows the example house. On a night at −5 °F it needs 48,000 Btu/h, or five ductless units. Prices are the averages for Maine in late 2026.

**Table 2. Comparison for the example house, before rebates.**

| System | Energy per year | To buy and install | All costs per year | CO₂e, tons per year |
|---|---|---|---|---|
| Natural gas boiler | $2,150 | $10,200 | $2,900 | 9.5 |
| Wood stove | $2,600 | $7,100 | $3,350 | 14 |
| Propane boiler | $4,750 | $10,200 | $5,500 | 10 |
| Oil boiler | $4,850 | $9,900 | $5,650 | 14 |
| Ductless heat pumps | $3,000 | $25,000 | $5,700 | 2.1 |
| Central heat pump | $4,100 | $26,300 | $6,650 | 2.7 |
| Electric baseboards | $9,100 | $8,600 | $9,650 | 5.4 |

For an owner whose oil boiler still works, the ductless system does not pay for itself within its life of 15 years at these prices. If the boiler needs replacing, it does so in about 10 years. At the invoice prices of Massachusetts, all costs of the ductless system rise to $7,400 a year. Few streets in Maine have natural gas.

The choice of electricity rate does not change the ranking for greenhouse gases here. With the average rate, the ductless system emits 3.1 tons instead of 2.1. The choice of wood does: with leftovers instead of a mixed harvest, the stove emits 4.9 tons instead of 14.

**Table 3. Resilience of the example house.** The place is among the seven systems, under all weights, with a generator.

| System | Outage, without generator | Outage, with generator | Price jump | Shortage | Total, with generator | Place |
|---|---|---|---|---|---|---|
| Wood stove | 100 | 100 | 66 | 100 | 89 | 1 to 3 |
| Propane boiler | 0 | 100 | 54 | 54 | 69 | 1 to 6 |
| Ductless heat pumps | 0 | 68 | 67 | 62 | 66 | 2 to 5 |
| Oil boiler | 0 | 100 | 0 | 85 | 62 | 1 to 7 |
| Natural gas boiler | 0 | 100 | 68 | 0 | 56 | 1 to 7 |
| Central heat pump | 0 | 47 | 55 | 62 | 55 | 3 to 6 |
| Electric baseboards | 0 | 32 | 0 | 62 | 31 | 3 to 7 |

A generator moves the boilers more than any other change. The stove leads under almost all weights. The places of the boilers depend entirely on the weights, so their totals say little by themselves.

The average customer in Maine was without power for 18 hours a year, and for 42 hours in 2017. In the coldest spell of a typical winter, this old and leaky house falls below 50 °F after 3 hours and below 40 °F after 6.

## Conclusions

Ductless heat pumps cut the greenhouse gases of this house by 85% against oil, or by 77% if electricity counts at today's average rate. Whether they also save money depends on the price of the installation, which varies more than the price of energy. A quote is worth more than any refinement of the model.

Three limits matter most:

- **Prices of equipment.** They come mainly from New England and from federal averages. Homes in other regions may pay less.
- **Wood.** The forest results are for Massachusetts, and the authors warn that Maine differs. The smoke also harms health, which no score here shows.
- **Warming over 100 years.** Methane warms far more in the short run. Over 20 years, natural gas would count about 30% more than here.

The resilience score describes the equipment, not the grid's future or the owner's skill with a generator. Its shortage score rests on tank sizes that we assumed, and it treats pipeline gas severely, since gas service rarely fails. Nobody has yet compared the score with what happened to real homes in a long outage. Such a comparison would be its first real test.

## References

1. Efficiency Maine. *Heat Pump Systems for Maine Homes*. Example with two indoor units for $10,000, 2026. https://www.efficiencymaine.com/heat-pumps/
2. NMR Group. *2024/2025 Residential Heat Pump Pricing Study (MA25X05)*. Tables 44 and 56, 2026. https://ma-eeac.org/wp-content/uploads/MA25X05-BR-RHPINV2_Res-HP-Invoice-Cost-Report_Final_2026.03.06.pdf
3. US Energy Information Administration. *Updated Buildings Sector Appliance and Equipment Costs and Efficiencies*, 2023. https://www.eia.gov/analysis/studies/buildings/equipcosts/pdf/full.pdf
4. *Boston Globe*, October 16, 2026: $12,000 to $15,000 to replace a boiler. Read as a search extract. https://www.bostonglobe.com/2026/10/16/real-estate/heat-pump-oil-prices-winter-massachusetts/
5. Barnhart, C., and I. Sheikh. *Resilience, Emissions and Costs of Various Residential Space Heating Technologies*. ACEEE Summer Study, 2022. https://www.aceee.org/wp-content/uploads/2026/10/resilience-emissions-and-costs-of-various-residential.pdf
6. Internal Revenue Service. *FAQs for modification of sections 25C, 25D and others under Public Law 119-21*. Read as a search extract. https://www.irs.gov/newsroom/faqs-for-modification-of-sections-25c-25d-25e-30c-30d-45l-45w-and-179d-under-public-law-119-21-139-stat-72-july-4-2025-commonly-known-as-the-one-big-beautiful-bill-act-obbb
7. *ANSI/RESNET/ICC 301-2022 Addendum B*, Table 7.1.2(1) and Section 8.2. https://www.resnet.us/wp-content/uploads/ANSIRESNETICC_301-2022_Addendum-B-202263.pdf
8. US Environmental Protection Agency. *GHG Emission Factors Hub*, 2025. https://www.epa.gov/system/files/documents/2025-01/ghg-emission-factors-hub-2025.pdf
9. National Laboratory of the Rockies. *Cambium 2024*: data, https://data.nlr.gov/submissions/289, and documentation, https://docs.nlr.gov/docs/fy25osti/93005.pdf
10. US Environmental Protection Agency. *eGRID2023 Summary Tables*, 2025. https://www.epa.gov/egrid
11. Langevin, J., and others. *Cold hard facts: Impact of refrigerant leakage emissions*. ACEEE Summer Study, 2024. https://www.aceee.org/wp-content/uploads/2026/08/cold-hard-facts-impact-of-refrigerant-leakage.pdf
12. Walker, T. *Massachusetts Forest Biomass Sustainability and Carbon Policy Study*. Manomet Center for Conservation Sciences, presentation, 2010. https://portal.ct.gov/-/media/deep/air/siprac/2010/massbiomasssustainablestudypdf.pdf
13. Murphy, C., and others. *Adapting Existing Energy Planning, Simulation, and Operational Models for Resilience Analysis*. NREL/TP-6A20-74241, 2020. https://docs.nlr.gov/docs/fy20osti/74241.pdf
14. OECD and Joint Research Centre. *Handbook on Constructing Composite Indicators*, 2008. Read as a search extract. https://www.oecd.org/en/publications/handbook-on-constructing-composite-indicators-methodology-and-user-guide_9789264043466-en.html
15. US Energy Information Administration. *Electric Power Annual*, Table 11.4. https://www.eia.gov/electricity/annual/html/epa_11_04.html
16. Corvidae, J., S. Ayyagari and M. Gartman. *Hours of Safety in Cold Weather*. RMI, 2020. https://rmi.org/resources/hours-of-safety-in-cold-weather/
17. US Energy Information Administration. Prices of heating oil, propane, natural gas and electricity for homes. The files are listed in `studies/create_shocks.py`.
