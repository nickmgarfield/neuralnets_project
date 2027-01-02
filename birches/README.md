# Library guide

How to use each part of Birches. For an overview and accuracy figures, see the [main README](../README.md).

- [Heating equipment](#heating-equipment)
- [Houses](#houses)
- [Power outages](#power-outages)
- [Emissions](#emissions)
- [Modules](#modules)

Units are in the names: `outdoor_temp_f` is in °F, `heat_btu_per_h` in Btu/h and `power_kw` in kW. Arguments can be
numbers or arrays, and results are NumPy arrays.

## Heating equipment

| Class | Equipment | What it needs |
|---|---|---|
| `HeatPump` | Air-source heat pump | Maximum heat output at 47 °F, and whether it is ducted or ductless. A data sheet makes it more accurate |
| `OilBoiler` | Oil boiler | Heat output. A service tag makes it more accurate |
| `CondensingBoiler` | Condensing propane or natural gas boiler | Heat output |
| `Furnace` | Furnace, or a room heater without ducts | Heat output and rated efficiency (AFUE) |
| `ElectricHeater` | Electric baseboards or space heaters | Heat output |
| `WoodStove` | Wood stove | Type of stove. An EPA certification report makes it more accurate |

All of these except wood stoves have the same three methods:

| Method | Returns |
|---|---|
| `compute_max_heat` | Heating capacity at a given outdoor temperature |
| `run_at_load` | Heat output and energy use at a given heating load |
| `compute_running_power` | Power draw while running, for sizing a generator or battery |

`run_at_load` returns an `OperatingPoint` with the heat output, electricity, fuel and unmet load, and three efficiencies:

| Attribute | Heat delivered divided by | Use it to |
|---|---|---|
| `efficiency` | electricity and fuel | Compare different kinds of equipment |
| `fuel_efficiency` | fuel only | Compare with the rating of a boiler or furnace |
| `cop` | electricity | Compare heat pumps |

Here is a ducted heat pump on three winter days:

```python
import birches

heat_pump = birches.HeatPump(24_000, birches.HeatPumpSystemType.DUCTED)
result = heat_pump.run_at_load(12_000, outdoor_temp_f=[17, 35, 47])
print(result.cop.round(1))
```

    [2.1 2.6 2.8]

A wood stove burns at a rate that you set, so it has `run_at_burn_rate` instead:

```python
import birches

stove = birches.WoodStove.from_type(birches.StoveType.NONCATALYTIC)
result = stove.run_at_burn_rate(dry_burn_rate_lb_per_h=3, wood_moisture=0.2)
print(f"{result.heat_btu_per_h:,.0f} Btu/h at {result.efficiency:.0%} efficiency")
```

    16,066 Btu/h at 63% efficiency

### Homes and laboratories

Most equipment is less efficient in a home than in the laboratory test behind its label. The models correct for this by
default, where enough homes have been measured:

| Equipment | Correction | Typical value |
|---|---|---|
| `HeatPump` | `field_factor`: COP in the home divided by laboratory COP | 1.03 ductless single-zone, 0.74 ductless multi-zone, 0.75 ducted |
| `WoodStove` | `field_factor`: efficiency in the home divided by laboratory efficiency | 0.91 certified, 0.84 older stoves |
| `Furnace` | `installed_loss`: efficiency lost in the home | 0.038, or 3.8 percentage points |
| Boilers | None, because too few have been measured in homes | |

Set the correction yourself if you know how well a system is installed. For heat pumps, `compute_field_factor` gives the
range found in real homes:

```python
import birches
from birches.heat_pump import compute_field_factor

ducted = birches.HeatPumpSystemType.DUCTED
for percentile in (25, 50, 75):
    heat_pump = birches.HeatPump(24_000, ducted, field_factor=compute_field_factor(ducted, percentile))
    print(f"{percentile}th percentile: COP {heat_pump.run_at_load(12_000, outdoor_temp_f=17).cop:.1f}")
```

    25th percentile: COP 1.7
    50th percentile: COP 2.1
    75th percentile: COP 2.5

For laboratory performance, use `HeatPump(24_000, system_type=None)`, `WoodStove.from_type(..., field_factor=1)` or
`Furnace(..., installed_loss=0)`.

### Calibration

To model a unit more closely, calibrate it. `HeatPump.calibrate_to_tests` takes the performance table of a data sheet,
`OilBoiler.from_inspection` takes the efficiency on a service tag, and `WoodStove.from_certification` takes a stove's EPA
certification report. Data sheets and certification reports come from laboratories, so the correction for homes still
applies.

Most furnace and condensing boiler measurements are from units that burned natural gas. You can choose other fuels, but
those results are less certain. There is no model of a non-condensing gas boiler.

## Houses

A `Building` has one or more `Zone`s, each with its own dimensions, walls, windows, attic and foundation. Leave out what
you don't know:

```python
import birches
from birches.house import compute_zone_loss

house = birches.Zone(
    "house",
    width_ft=28,
    length_ft=32,
    stories=2,
    ceiling_height_ft=8,
    walls=(birches.Wall(birches.WallSection(cavity_r=13, stud_depth_in=3.5)),),
    openings=(birches.Opening(birches.OpeningType.WINDOW, width_ft=3, height_ft=5, count=16),),
    glazing=birches.SinglePane(storm=birches.ExteriorStorm()),
)
building = birches.Building((house,), year_built=1930).fill_with_typical()

zone = building.zones[0]
loss = compute_zone_loss(zone, building.compute_air_changes(zone), outdoor_temp_f=5)
print(f"{loss.total_btu_per_h:,.0f} Btu/h, including {loss.openings_btu_per_h:,.0f} through the windows")
```

    40,234 Btu/h, including 6,992 through the windows

- `building.list_unknowns()` lists what you left out, and `fill_with_typical()` fills it in with values for an old house
  in Maine.
- A `WallSection` is what a wall is made of: studs, cavity insulation and foam board. If a house has several kinds of
  wall, give the zone one `Wall` for each, with its `area_share`.
- `compute_insulation_r` gives the R-value of common insulation types by thickness.
- Window types are `SinglePane`, `DoublePane`, `TriplePane` and `RatedWindow`, which takes the numbers on an NFRC label.
  A `SinglePane` can have an `ExteriorStorm` or `InteriorStorm`.
- `Building.from_toml` and `Building.to_toml` read and write the description as a file.

To simulate a house hour by hour with its heaters and thermostats, use `HouseSimulation`:

```python
import numpy as np

import birches

house = birches.Zone("house", 28, 32, unlisted_windows=birches.UnlistedWindows(wall_share=1))
building = birches.Building((house,)).fill_with_typical()
site = birches.Site.from_constant_weather(outdoor_temp_f=17, hour_count=48)
heat_pump = birches.HeatPump(36_000, birches.HeatPumpSystemType.DUCTED)
heaters = [birches.ZoneHeater(heat_pump, zones=[0])]
simulation = birches.HouseSimulation(building, site, heaters=heaters)
result = simulation.run_hours(setting_f=np.full((1, 24), 68.0))
print(f"{result.equipment.power_kw.sum():.0f} kWh of electricity in a day")
```

    88 kWh of electricity in a day

For real weather, pass hourly observations to `Site.from_weather`.

Describing a house and computing its surface areas works with the basic install. `compute_zone_loss`, `HouseSimulation`
and `Site` need `pip install "birches[house]"`.

## Power outages

`HeaterOnBackup` runs any heater on a generator or battery with limited power. Here are an oil boiler and a heat pump on
1 kW of backup power, at 5 °F outdoors:

```python
import birches

for heater in (birches.OilBoiler(85_000), birches.HeatPump(41_000, birches.HeatPumpSystemType.DUCTED)):
    on_backup = birches.HeaterOnBackup(heater, max_power_kw=1.0)
    indoor_temp_f = birches.compute_holding_temp(on_backup, heat_loss_btu_per_h_per_f=467, outdoor_temp_f=5)
    print(f"{heater.energy_source.value}: {indoor_temp_f:.0f} F")
```

    oil: 68 F
    electricity: 30 F

| Function | Answers |
|---|---|
| `compute_holding_temp` | What indoor temperature does the house settle at in a long outage? |
| `compute_supply_hours` | How long does the battery last? |
| `compute_hours_above` | How many hours does a simulated house stay above freezing? |

To size a generator, use `compute_running_power`. `run_at_load` gives average power over the heater's on and off cycles,
which is lower. Leave room for the surge when a motor starts, which is not modeled.

`compute_hours_above` is the least certain of the three, because no measurements were available to test how fast a
simulated house cools down. It probably cools too fast, so treat the result as a low estimate.

## Emissions

`compute_emissions` returns pounds of CO2 equivalent from fuel and electricity use:

```python
import birches

oil_gallons = 500
pounds = birches.compute_emissions(birches.EnergySource.OIL, fuel_btu=oil_gallons * birches.OIL.btu_per_unit)
print(f"{pounds:,.0f} lb")
```

    11,358 lb

Electricity uses the New England average unless you set `grid_lb_per_kwh`. For wood, `wood_carbon` chooses between three
published ways to count its CO2.

## Modules

The main classes and functions can be imported from `birches`. Everything else is in these modules:

| Module | Contents | Paper |
|---|---|---|
| `birches.heater` | `Heater`, the interface shared by all equipment, `OperatingPoint` and `HeaterGroup` | |
| `birches.heat_pump` | `heat_pump`, `field_factors` (COP in real homes), `cycle` (the refrigeration cycle) and `refrigerant` (R-410A) | [laboratory](../docs/heat-pump-model.md), [homes](../docs/installed-heat-pump-model.md) |
| `birches.boiler` | `oil`, `condensing`, and `base`, which they share | [oil](../docs/oil-boiler-model.md), [condensing](../docs/duct-propane-model.md) |
| `birches.furnace` | `furnace` and `ducts` | [ducts and propane](../docs/duct-propane-model.md) |
| `birches.stove` | `WoodStove`, `StoveType` | [wood stoves](../docs/wood-stove-model.md) |
| `birches.electric_heater` | `ElectricHeater` | |
| `birches.fuel` | `OIL`, `KEROSENE`, `PROPANE`, `NATURAL_GAS`, `WOOD`, and flue losses | [ducts and propane](../docs/duct-propane-model.md) |
| `birches.emissions` | `compute_emissions`, `WoodCarbon` | [emissions](../docs/emissions-model.md) |
| `birches.resilience` | `HeaterOnBackup` and the outage functions | |
| `birches.house` | See below | [house](../docs/house-model.md) |
| `birches.common` | Unit conversions, input checks, TOML files, parallel runs | |

`birches.house` contains:

| Module | Contents |
|---|---|
| `building` | `Building`, `Zone`, `Wall` and the other parts of a house |
| `windows` | Window types, with and without storm windows |
| `insulation` | Insulation types and their R-values |
| `air_leakage` | Converts leakage areas to blower door airflow |
| `geometry` | Surface areas of a house |
| `heat_loss` | Steady heat loss, by component |
| `weather` | `Site`, the hourly weather |
| `simulation` | `HouseSimulation`, for a whole house and its heaters |
| `zone_simulation` | `ZoneSimulation`, for a single zone |
| `ochre_model`, `ochre_loader` | The interface to OCHRE |
