# Birches

Birches is a Python library that simulates home heating: how much energy a heating system uses, what it costs, what it
emits, and how it holds up in a power outage.

It models heat pumps, oil, propane and natural gas boilers, furnaces and their ducts, wood stoves, electric baseboards,
and the houses they heat. The name stands for **B**uilding **I**nsulation, **R**esilience, **C**arbon and **H**eating
**E**quipment **S**imulator.

## Install

    pip install birches

This needs Python 3.11 or newer, and installs only NumPy and SciPy. To simulate whole houses as well, use Python 3.11 or
3.12 and install the `house` extra:

    pip install "birches[house]"

## Quick start

Compare three heating systems at the same heating load, at 17 °F outdoors:

```python
import birches

heaters = {
    "Heat pump": birches.HeatPump(24_000, birches.HeatPumpSystemType.DUCTED),
    "Oil boiler": birches.OilBoiler(85_000),
    "Gas furnace": birches.Furnace(60_000, rated_efficiency=0.95),
}
for name, heater in heaters.items():
    result = heater.run_at_load(12_000, outdoor_temp_f=17)
    print(f"{name}: {result.power_kw:.2f} kW of electricity, {result.fuel_btu_per_h:,.0f} Btu/h of fuel")
```

    Heat pump: 1.64 kW of electricity, 0 Btu/h of fuel
    Oil boiler: 0.05 kW of electricity, 16,765 Btu/h of fuel
    Gas furnace: 0.09 kW of electricity, 12,805 Btu/h of fuel

Sizes and loads are in Btu/h. Every argument can also be an array, so you can simulate the 8,760 hours of a year in one
call that takes less than a second.

## Why use it

The efficiency on a label is measured in a laboratory, under fixed conditions. Real equipment often does worse, and by
how much depends on the weather, the house and the installation. Birches models those effects:

- **Heat pumps** lose efficiency in cold weather and when they cycle on and off. In real homes, ducted systems reach
  about three quarters of their laboratory efficiency.
- **Boilers** lose heat whenever they are hot. An oil boiler that is three times too large and also makes hot water
  typically uses 16% more fuel in a year than its label suggests.
- **Ducts** leak. A 95% furnace with bare, leaky ducts in the basement delivers about 74% of its fuel energy to the
  rooms.

You can start with very little information. A heater needs little more than its size, and you can add a data sheet or service tag to
make it more accurate. For a house, describe what you know, and Birches fills in the rest with typical values.

## What you can do with it

Each example below is a short script. [examples/README.md](https://github.com/nickmgarfield/birches/blob/main/examples/README.md)
shows their full output and assumptions.

### Compare heating systems

What would it cost to heat your house with a heat pump, and what would it emit?
[compare_heaters.py](https://github.com/nickmgarfield/birches/blob/main/examples/compare_heaters.py) compares seven
systems in an average Maine house.

![Yearly energy cost and emissions of seven heating systems](https://raw.githubusercontent.com/nickmgarfield/birches/main/examples/figures/compare_heaters.png)

### Plan renovations

Which renovation pays back first?
[renovate_old_house.py](https://github.com/nickmgarfield/birches/blob/main/examples/renovate_old_house.py) models an old
house and compares attic insulation, basement insulation, air sealing and storm windows.

![Yearly savings, payback and cost of nine renovations](https://raw.githubusercontent.com/nickmgarfield/birches/main/examples/figures/renovate_next.png)

### Check whether an upgrade paid off

[replace_old_heaters.py](https://github.com/nickmgarfield/birches/blob/main/examples/replace_old_heaters.py) follows a
house that switched from kerosene to heat pumps and a wood stove in 2020, using actual energy prices since then.

![Cumulative cost of three heating systems from 2020 to 2035](https://raw.githubusercontent.com/nickmgarfield/birches/main/examples/figures/replace_cost.png)

### Prepare for power outages

Almost every heating system needs electricity. How warm will the house stay on a battery or generator, and for how long?
[ride_out_outage.py](https://github.com/nickmgarfield/birches/blob/main/examples/ride_out_outage.py) tests each system on
a home battery, and [choose_backup_power.py](https://github.com/nickmgarfield/birches/blob/main/examples/choose_backup_power.py)
compares generators, using 13 years of outage data from Central Maine Power.

![Indoor temperature on a home battery with each heating system](https://raw.githubusercontent.com/nickmgarfield/birches/main/examples/figures/ride_out_outage.png)

## How accurate is it?

Every model was tested against published measurements. The papers in
[docs/](https://github.com/nickmgarfield/birches/blob/main/docs) give the full results.

| Model | Tested against | Result | Paper |
|---|---|---|---|
| Heat pump, laboratory | 218 tests of 13 units | Median COP error of 4% on held-out tests when calibrated to the unit, 8% uncalibrated | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/heat-pump-model.md) |
| Heat pump, installed | 58 heat pumps in 44 homes, and 160 more in Maine | Correct on average for each type of system. A single home is typically off by 24% | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/installed-heat-pump-model.md) |
| Oil boiler | 10 heating systems in a laboratory | Median error of 3% when calibrated, and 4% over a year from a service tag | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/oil-boiler-model.md) |
| Furnace and ducts | 22 and 17 homes | Predicts that 75% of the heat reaches the average home. Measured: 71% | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/duct-propane-model.md) |
| Wood stove | 73 laboratory tests, and 9 stoves in homes | Median efficiency error of 3 percentage points on 27 tests held out of the fit | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/wood-stove-model.md) |
| House | 4 houses, and 10 more for air leakage | Mean error of 12% in heat loss and 22% in air leakage | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/house-model.md) |
| Emissions | | Uses EPA emission factors, with a choice of three published methods for wood | [Read](https://github.com/nickmgarfield/birches/blob/main/docs/emissions-model.md) |

House simulations run on [OCHRE](https://github.com/NREL/OCHRE), the residential building model of the National Renewable
Energy Laboratory.

You can check the work yourself. Every constant in the code cites its source or is marked `ASSUMED:`, the measurements
are in [data/](https://github.com/nickmgarfield/birches/blob/main/data), and the scripts in
[studies/](https://github.com/nickmgarfield/birches/blob/main/studies) repeat each fit and test. Invalid input raises an
error that names the argument, and missing weather data gives a missing result.

## Limitations

- **Defaults are for New England**: its weather, electric grid and fuels. Set your own for other regions.
- **Yearly costs have not been checked against energy bills.** Use them to compare options.
- **Cooling-down times are uncertain.** No measurements were available to test how fast a simulated house cools without
  heat. It probably cools too fast, so the hours until it freezes are a low estimate.
- **Motor starting surges are not modeled.** A generator that covers the running power of a heat pump may still fail to
  start it.
- **It does not replace a load calculation.** Have an installer size your equipment.

## Documentation

- [Library guide](https://github.com/nickmgarfield/birches/blob/main/birches/README.md): how to use each part of the
  library, with a list of modules
- [Examples](https://github.com/nickmgarfield/birches/blob/main/examples/README.md): five case studies with their results
- [Papers](https://github.com/nickmgarfield/birches/blob/main/docs): how each model works and how it was tested, also as
  [PDFs](https://github.com/nickmgarfield/birches/blob/main/docs/pdfs)
- [Data sources](https://github.com/nickmgarfield/birches/blob/main/data/references.md)
- [Changelog](https://github.com/nickmgarfield/birches/blob/main/CHANGELOG.md)

## Contributing

Clone the repository, run `uv sync`, and read
[CONTRIBUTING.md](https://github.com/nickmgarfield/birches/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/nickmgarfield/birches/blob/main/LICENSE)
