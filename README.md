# Which heat?

Compares ways to heat a house: heat pumps, oil, propane and wood. The equipment models are tested against published
measurements, and the house is simulated by [OCHRE](https://github.com/NREL/OCHRE), from a national laboratory. Heat is in
Btu, temperature in °F and money in dollars.

This is a proof of concept. It estimates the heat loss of a US address from public data. For each heating system it then compares
the yearly cost, the price of the equipment, the greenhouse gases and the resilience to outages, price jumps and shortages. For one house in detail, it plans the cheapest day of heating.

## Try it

Needs Python 3.11 or 3.12 and [Poetry](https://python-poetry.org). OCHRE does not support newer versions of Python.

    poetry install
    poetry run python -m heating.plan --date 2025-01-21    # the cheapest day for the example house
    poetry run python -m heating.sensitivity               # does a wood stove pay, by size and insulation?
    poetry run python -m homescan.server                   # 3D model and comparison for an address, in the browser
    poetry run python -m comparison.compare "address"      # the comparison alone, as text
    poetry run python -m pytest tests

## What is where

| Folder | What it holds |
|---|---|
| `model/` | Physics of heat pumps, boilers, furnaces, ducts, stoves and houses |
| `comparison/` | Cost, greenhouse gases and resilience of each heating system for one house |
| `heating/` | The planner, which finds the cheapest way to heat a house for a day |
| `homescan/` | A 3D model and heat-loss estimate from an address |
| `example/` | An invented house, with real weather and a simulated meter |
| `data/` | Published measurements that the models are tested against, with their sources |
| `studies/` | Programs that fit and test the models |
| `docs/` | Papers on how well each model works |

To describe your own house, copy `example/` to `my-house/`. Git ignores that folder. See `heating/README.md`.

## How the comparison works

1. The scan gives a low, a middle and a high estimate of the heat loss. See `homescan/`.
2. OCHRE heats each version to 68 °F through a typical year of weather in that county.
3. Each system is sized for the house. The equipment models give the fuel and electricity it uses in every hour.
4. Average prices for homes in the state turn that into dollars. You can change them on the page.
5. Equipment and installation cost a range from published invoices and federal estimates. Enter your own quote instead.
6. Greenhouse gases count from the well or the forest to the house, with methane leaks and refrigerant.
7. The resilience score rates each system from 0 to 100 against a power outage, a price jump and a shortage.

[What a heating system costs, emits and withstands](docs/comparison-method.md) explains steps 5 to 7. Hot water is left out.
Nobody has checked the results against yearly bills yet. The data come from these programs, which can update them:

| Data | Program |
|---|---|
| `data/fuel_prices.csv` | `studies/create_fuel_prices.py` |
| `data/grid_emissions.csv`, `data/grid_regions.csv` | `studies/create_grid_data.py` |
| `data/shocks.csv` | `studies/create_shocks.py` |

## The papers

- [Heat pumps in the laboratory](docs/heat-pump-model.md)
- [Heat pumps installed in homes](docs/installed-heat-pumps.md)
- [Oil boilers](docs/oil-boiler-model.md)
- [Wood stoves](docs/wood-stove-model.md)
- [Ducts and propane](docs/ducts-and-propane.md)
- [The house and the planner](docs/house-model.md)
- [What a heating system costs, emits and withstands](docs/comparison-method.md)

## License

[MIT](LICENSE)
