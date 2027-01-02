# Changelog

## 0.1.0

First release.

- **Heating equipment**: heat pumps, oil boilers, condensing propane and natural gas boilers, furnaces and ducts, wood
  stoves, and electric heaters. All except wood stoves share the methods `compute_max_heat`, `run_at_load` and
  `compute_running_power`. Heat pumps, furnaces and wood stoves are corrected for their performance in real homes.
- **Houses**: describe a house with `Building`, compute its heat loss with `compute_zone_loss`, and simulate it hour by
  hour with `HouseSimulation`. The simulation needs `pip install "birches[house]"`.
- **Insulation and windows**: R-values of common insulation types, and single-, double- and triple-pane windows with
  optional storm windows.
- **Power outages**: run any heater on a generator or battery with `HeaterOnBackup`, and estimate indoor temperature,
  battery life and hours until freezing.
- **Emissions**: CO2 equivalent from every energy source, with three ways to count the CO2 from wood.
- **Examples**: five case studies with figures, in `examples/`.
