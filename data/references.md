# References

This page lists every publication that the numbers in this repository come from. The first table gives the source of each
file in this folder. The sections after it hold the full references, with the tables and figures that were used. The last
two sections cover numbers that stand in the code itself. Studies that the papers in `docs/` mention only for comparison
are in the reference lists of those papers.

Each data file also names its source in the comments at its top. Most values were copied from tables, and some were
converted to US units. Below, "digitized" marks those that were read off a figure.

## Which file comes from where

| File | Holds | Source |
|---|---|---|
| `lab_heating_tests.csv` | Heat pumps tested in laboratories | [1](#heat-pumps), 2, 3, 4 |
| `marsik_2023_fig4.csv` | Heat pump efficiency by load and temperature | [5](#heat-pumps) |
| `field_hours.csv`, `field_units.csv` | Heat pumps metered in homes | [6](#heat-pumps), 7, 8 |
| `field_electricity_split.csv` | Electricity of ducted heat pumps by component | [7](#heat-pumps), 8 |
| `field_ratings.csv` | Ratings of the heat pumps metered by NREL | [7](#heat-pumps) |
| `maine_metered_curve.csv`, `maine_unit_cop.csv` | Heat pumps metered in Maine | [9](#heat-pumps) |
| `boiler_tests.csv`, `boiler_units.csv` | Boilers tested in a laboratory | [10](#boilers) |
| `older_boiler_seasons.csv` | Older oil boilers over a season | [11](#boilers) |
| `baseboard_ratings.csv` | Heat output of hot water baseboards | [12](#boilers) |
| `duct_benchmarks.csv` | Duct losses in basements | [13](#ducts-and-furnaces), 14 |
| `duct_cold_homes.csv` | Duct efficiency in 24 homes | [15](#ducts-and-furnaces) |
| `duct_home_efficiency.csv` | Duct efficiency in nine manufactured homes | [16](#ducts-and-furnaces) |
| `duct_tests.csv` | Duct losses before and after repair | [17](#ducts-and-furnaces) |
| `furnace_tests.csv` | Used furnaces, in homes and in a laboratory | [18](#ducts-and-furnaces) |
| `stove_tests.csv` | Wood stoves tested in laboratories | [19](#wood-stoves), 20 |
| `stove_surface_tests.csv` | Surface temperatures of a wood stove | [21](#wood-stoves) |
| `stove_home_efficiency.csv` | Wood stoves measured in homes | [22](#wood-stoves) |
| `stove_certification.csv`, `stove_certification_temps.csv` | Certification tests of one stove | [23](#wood-stoves) |
| `envelope_houses.csv` | Heat loss of whole houses | [24](#houses), 25, 26 |
| `envelope_infiltration.csv` | Air leakage of ten homes | [27](#houses) |
| `augusta_weather.csv` | Outdoor temperature in Augusta, Maine, over a year | [28](#weather-and-prices) |
| `validation.csv` | Results of this project's own heat pump model | `studies/validate_heat_pump.py` |

## Heat pumps

1. Munk, J., and Gehl, A. (2022). *Cold Climate Heat Pump Evaluation*. Oak Ridge National Laboratory, ORNL/TM-2021/2029. https://doi.org/10.2172/1905425. Tables 7 to 15 and 17.
2. Shoukas, G., Bonnema, E., Paranjothi, G., Faramarzi, R., and Klun, L. (2022). *Performance Assessment of High Efficiency Variable Speed Air-Source Heat Pump in Cold Climate Applications*. National Renewable Energy Laboratory, NREL/TP-5500-80802. https://doi.org/10.2172/1847877. Tables 19 and 20.
3. Winkler, J. (2011). *Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA Mini-Split Heat Pumps*. National Renewable Energy Laboratory, NREL/TP-5500-52175. https://doi.org/10.2172/1219231. Tables 5 and 6.
4. Kowalski, S., and Munk, J. (2024). *Residential Cold Climate Heat Pump Technology Challenge (Rheem)*. Oak Ridge National Laboratory, ORNL/TM-2024/3515. https://doi.org/10.2172/2441057. Tables 7 and 9.
5. Marsik, T., Stevens, V., Garber-Slaght, R., Dennehy, C., Strunk, R. T., and Mitchell, A. (2023). Empirical Study of the Effect of Thermal Loading on the Heating Efficiency of Variable-Speed Air Source Heat Pumps. *Sustainability* 15(3), 1880. https://doi.org/10.3390/su15031880. Figure 4, digitized. The article is licensed under CC BY 4.0.
6. Cadmus (2022). *Residential ccASHP Building Electrification Study*. https://neep.org/sites/default/files/media-files/residential_ccashp_building_electrification_study_cadmus_final_031022_public.pdf. The measurements themselves are from source 8.
7. Winkler, J., and Ramaraj, S. (2023). *Field Validation of Air-Source Heat Pumps for Cold Climates*. National Renewable Energy Laboratory, NREL/TP-5500-84745. https://doi.org/10.2172/1973090. Table 4 for the ratings and Figure 56, digitized, for the electricity used while idle. The other measurements are from source 8.
8. US Department of Energy. *Heat Pump Field Database*. https://heatpumpdata.energy.gov. `studies/extract_field_data.py` turns its minute-by-minute measurements into the files here.
9. Efficiency Maine Trust (2026). *Assessment of Heat Pumps in Maine Homes*. Prepared by Ridgeline Energy Analytics and Demand Side Analytics. https://www.efficiencymaine.com/docs/Efficiency_Maine_Whole_Home_Heat_Pump_Study_2026.pdf. Figures 29, 55 and 59, digitized, and Table 14, which is in `studies/validate_installed.py`.

## Boilers

10. Butcher, T. (2007). *Performance of Integrated Hydronic Heating Systems*. Brookhaven National Laboratory, BNL-79814-2008-IR. https://doi.org/10.2172/924431. Tables 1 to 3 and Appendices 1 to 12.
11. Batey, J., Allen, T., McDonald, R., Hoppe, R., Salzano, F., and Berlad, A. (1978). *Direct measurement of the overall efficiency and annual fuel consumption of residential oil-fired boilers*. Brookhaven National Laboratory, BNL-50853. https://doi.org/10.2172/6483756. Tables 1a to 4.
12. Arena, L. (2013). *Measure Guideline: Condensing Boilers. Control Strategies for Optimizing Performance and Comfort in Residential Applications*. Consortium for Advanced Residential Buildings, DOE/GO-102013-3895. https://docs.nlr.gov/docs/fy13osti/57826.pdf. Table 3, from a maker's catalog, and Table 4, which reproduces the I=B=R guide of the Air-Conditioning, Heating, and Refrigeration Institute.

## Ducts and furnaces

13. Andrews, J. (1994). *Measurement of thermal regain in duct systems located in partially conditioned buffer spaces*. Brookhaven National Laboratory, BNL-60978. https://doi.org/10.2172/10108333. It tabulates results of ASHRAE's Special Project 43.
14. Treidler, B., and Modera, M. (1994). *Thermal performance of residential duct systems in basements*. Lawrence Berkeley Laboratory, LBL-33962. https://doi.org/10.2172/10129027. Table 9.
15. Palmiter, L., and Francisco, P. (1994). *Measured efficiency of forced-air distribution systems in 24 homes*. Ecotope, ACEEE Summer Study on Energy Efficiency in Buildings. https://www.aceee.org/files/proceedings/1994/data/papers/SS94_Panel3_Paper20.pdf. Tables 1 and 2.
16. Davis, B., Siegel, J., Palmiter, L., and Baylon, D. (1996). *Field Measurements of Heating System Efficiency in Nine Electrically-Heated Manufactured Homes*. Ecotope, DOE/BP-2458. https://doi.org/10.2172/279656. Tables 5.2 and 6.2.
17. Jump, D., Walker, I., and Modera, M. (1996). *Field measurements of efficiency and duct retrofit effectiveness in residential forced air distribution systems*. Lawrence Berkeley National Laboratory, LBL-38537. https://doi.org/10.2172/489642. Tables 2 and 3.
18. Brand, L., Yee, S., and Baker, J. (2015). *Improving Gas Furnace Performance: A Field and Laboratory Study at End of Life*. Partnership for Advanced Residential Retrofit, DOE/GO-102015-4624. https://doi.org/10.2172/1220425. Tables 19 to 26.

## Wood stoves

19. Shelton, J., and Gay, L. (1986). *Evaluation of Low-Emission Wood Stoves*. Shelton Research, final report on contract A3-122-32 for the California Air Resources Board. https://www.osti.gov/biblio/5131062. Appendix "Main load data".
20. Jaasma, D., and Shelton, J. (1988). *Technology for Efficiency Measurement of Woodburning and Other Solid Fuel Appliances: Phase III Report*. Virginia Polytechnic Institute and State University, DOE/CE/23858-T5. https://doi.org/10.2172/6842612. Appendix 1, tests 4 to 30.
21. Butcher, T., Trojanowski, R., and Wei, G. (2014). *Cord Wood Testing in a Non-Catalytic Wood Stove*. Brookhaven National Laboratory, BNL-106158-2014-IR. https://doi.org/10.2172/1193192. Tables 3 to 5 and the text.
22. Barnett, S., and Bidhouse, R. (1992). *In-Home Demonstration of the Reduction of Woodstove Emissions from the Use of Densified Logs*. OMNI Environmental Services, DOE/BP-35836-1. https://doi.org/10.2172/10178450. Tables 8 and 13.
23. OMNI-Test Laboratories (2019). *Certification Test Report, Model: Dauntless FlexBurn*. Report 0061WS104E, prepared for Hearth and Home Technologies. https://downloads.hearthnhome.com/communications/EPA%20Test%20Report%20Summaries/Vermont%20Castings/Dauntless_Non-Catalytic_WebsiteReport.pdf

## Houses

24. Burch, D., and Hunt, C. (1978). *Retrofitting an existing wood-frame residence for energy conservation: an experimental study*. National Bureau of Standards, Building Science Series 105. https://nvlpubs.nist.gov/nistpubs/Legacy/BSS/nbsbuildingscience105.pdf. Equations 15 to 17.
25. Judkoff, R., Hancock, C., and Franconi, E. (1990). *Testing the Effectiveness of Mobile Home Weatherization Measures in a Controlled Environment: The SERI CMFERT Project*. Solar Energy Research Institute, SERI/TP-254-3629. https://docs.nlr.gov/docs/legosti/old/3629.pdf. Table 3.2.
26. Levy, E., Dentz, J., Ansanelli, E., Barker, G., Rath, P., and Dadia, D. (2016). *Field Evaluation of Advances in Energy-Efficiency Practices for Manufactured Homes*. ARIES Collaborative, NREL/SR-5500-65436. https://docs.nlr.gov/docs/fy16osti/65436.pdf. Table 18.
27. Francisco, P., and Palmiter, L. (1996). *Modeled and measured infiltration in ten single-family homes*. Ecotope, ACEEE Summer Study on Energy Efficiency in Buildings. https://www.aceee.org/files/proceedings/1996/data/papers/SS96_Panel1_Paper11.pdf. Tables 1, 2, 3, 7, 8 and 10.

## Weather and prices

Sources 29 to 31 give the prices in `examples/compare_heaters.py`.

28. National Oceanic and Atmospheric Administration. *Global Hourly*, Augusta State Airport, Maine (station 72618514605). https://noaa-global-hourly-pds.s3.amazonaws.com/2024/72618514605.csv, and the same file for 2025. Routine hourly reports (type FM-15), with their times rounded to the hour.
29. US Energy Information Administration. *Electric Power Monthly*, Table 5.6.B. https://www.eia.gov/electricity/monthly/
30. US Energy Information Administration. *Weekly Heating Oil and Propane Prices*. https://www.eia.gov/petroleum/heatingoilpropane/
31. US Energy Information Administration. *Natural Gas Prices*. https://www.eia.gov/dnav/ng/ng_pri_sum_dcu_nus_m.htm

## Values in the code: equipment and houses

32. Bell, I., Wronski, J., Quoilin, S., and Lemort, V. (2014). Pure and Pseudo-pure Fluid Thermophysical Property Evaluation and the Open-Source Thermophysical Property Library CoolProp. *Industrial & Engineering Chemistry Research* 53(6), 2498–2508. https://doi.org/10.1021/ie4033999. Refrigerant properties in `birches/heat_pump/refrigerant.py`, fitted by `studies/fit_refrigerant.py`.
33. Williamson, J., and Aldrich, R. (2015). *Field Performance of Inverter-Driven Heat Pumps in Cold Climates*. Consortium for Advanced Residential Buildings, NREL/SR-5500-63913. https://docs.nlr.gov/docs/fy15osti/63913.pdf. Used in `birches/heat_pump/heat_pump.py`.
34. Northeast Energy Efficiency Partnerships (2018). *Cold Climate Air-Source Heat Pump Specification Product Listing*. https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx. Used by `studies/makers.py`, and not copied here.
35. US Department of Energy. *Energy and water conservation standards and their compliance dates*, 10 CFR 430.32. https://www.law.cornell.edu/cfr/text/10/430.32. Used in `birches/heat_pump/heat_pump.py`.
36. Arena, L., and Faakye, O. (2013). *Optimizing Hydronic System Performance in Residential Applications*. Consortium for Advanced Residential Buildings, DOE/GO-102013-4108. https://docs.nlr.gov/docs/fy14osti/60200.pdf. Used in `birches/boiler/base.py` and `studies/validate_ducts.py`.
37. Slant/Fin. *Fine/Line 15 ratings chart*. https://slantfin.com/images/stories/Technical-Literature/ratings_fineline15_r.pdf. Used in `birches/boiler/base.py`.
38. US Energy Information Administration. *Units and calculators explained*. https://www.eia.gov/energyexplained/units-and-calculators/. Energy in a gallon of oil and of propane and in a therm, in `birches/fuel.py`.
39. National Institute of Standards and Technology. *NIST Chemistry WebBook*. https://webbook.nist.gov/chemistry/. Properties of gases in `birches/fuel.py`.
40. Andrews, J. (1996). *Field comparison of design and diagnostic pathways for duct efficiency evaluation*. Brookhaven National Laboratory, BNL-63174. https://doi.org/10.2172/266695. Duct areas in `birches/furnace/ducts.py`.
41. Walker, I. (2001). *Sensitivity of forced air distribution system efficiency to climate, duct location, air leakage and insulation*. Lawrence Berkeley National Laboratory, LBNL-43371. https://doi.org/10.2172/792920. Share of the lost heat that is recovered, in `birches/furnace/ducts.py`.
42. Walker, I., and Lutz, J. (2005). *Laboratory Evaluation of Residential Furnace Blower Performance*. Lawrence Berkeley National Laboratory, LBNL-58742. https://doi.org/10.2172/860385. Power of the fan in `birches/furnace/furnace.py`.
43. Hartmann, H., Mack, R., and Volz, F. (2017). *Quantification of energy losses during wood combustion in stoves*. Slides from the European Biomass Conference, Stockholm. Technology and Support Centre (TFZ), Straubing, Germany. https://www.tfz.bayern.de/mam/cms08/en/dateien/vortrag_mack_quantification_of_energy_losses_2017.pdf. Loss up the chimney after a fire, in `birches/stove.py`.
44. Klems, J. (2002). *Measured winter performance of storm windows*. Lawrence Berkeley National Laboratory, LBNL-51453. https://doi.org/10.2172/829983. Windows in `birches/house/building.py`.
45. Peavy, B., Burch, D., Powell, F., and Hunt, C. (1975). *Comparison of measured and computer-predicted thermal performance of a four bedroom wood-frame townhouse*. National Bureau of Standards, Building Science Series 57. https://nvlpubs.nist.gov/nistpubs/Legacy/BSS/nbsbuildingscience57.pdf. Double windows in `birches/house/building.py`.
46. Chan, W., Joh, I., and Sherman, M. (2012). *Analysis of Air Leakage Measurements from Residential Diagnostics Database*. Lawrence Berkeley National Laboratory, LBNL-5967E. https://doi.org/10.2172/1163524. Air leakage by age of the house, in `birches/house/building.py`.
47. Blonsky, M., Maguire, J., McKenna, K., Cutler, D., Balamurugan, S. P., and Jin, X. (2021). OCHRE: The Object-oriented, Controllable, High-resolution Residential Energy Model for Dynamic Integration Studies. *Applied Energy* 290, 116732. https://doi.org/10.1016/j.apenergy.2021.116732. The simulator behind `birches/house/`.
48. Alduchov, O., and Eskridge, R. (1996). Improved Magnus Form Approximation of Saturation Vapor Pressure. *Journal of Applied Meteorology* 35(4), 601–609. https://doi.org/10.1175/1520-0450(1996)035<0601:IMFAOS>2.0.CO;2. Humid air and flue gas, in `birches/common/psychrometrics.py`.

## Values in the code: greenhouse gases

These are in `birches/emissions.py`. [emissions-model](../docs/emissions-model.md) explains how they are used.

49. Environmental Protection Agency (2025). *Emission Factors for Greenhouse Gas Inventories*. https://www.epa.gov/system/files/documents/2025-01/ghg-emission-factors-hub-2025.pdf
50. Environmental Protection Agency (2024). *Inventory of US Greenhouse Gas Emissions and Sinks: 1990–2022*, Annex 3, Table A-66. https://www.epa.gov/system/files/documents/2024-04/us-ghg-inventory-2024-annex-3-additional-source-or-sink-categories-part-a.pdf
51. Intergovernmental Panel on Climate Change (2019). *2019 Refinement to the 2006 IPCC Guidelines for National Greenhouse Gas Inventories*, volume 2, chapter 2, Stationary Combustion. https://www.ipcc-nggip.iges.or.jp/public/2019rf/pdf/2_Volume2/19R_V2_2_Ch02_Stationary_Combustion.pdf
52. Searchinger, T. et al. (2009). Fixing a Critical Climate Accounting Error. *Science* 326, 527–528. https://doi.org/10.1126/science.1178797
53. Cherubini, F., Peters, G., Berntsen, T., Strømman, A., and Hertwich, E. (2011). CO₂ emissions from biomass combustion for bioenergy: atmospheric decay and contribution to global warming. *GCB Bioenergy* 3(5), 413–426. https://doi.org/10.1111/j.1757-1707.2011.01102.x
54. Manomet Center for Conservation Sciences (2010). *Biomass Sustainability and Carbon Policy Study*. Report to the Massachusetts Department of Energy Resources. https://www.manomet.org/wp-content/uploads/old-files/Manomet_Biomass_Report_Full_June2010.pdf
