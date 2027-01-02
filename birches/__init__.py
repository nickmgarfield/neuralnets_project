"""birches: Building Insulation, Resilience, Carbon and Heating Equipment Simulator.

Models of houses and the equipment that heats them. Import the main classes from here, such as birches.HeatPump, and
everything else from its submodule:

  heat_pump        Air-source heat pumps.
  boiler           Oil, propane and natural gas boilers.
  furnace          Furnaces, room heaters and ductwork.
  stove            Wood stoves.
  electric_heater  Electric baseboards and other resistance heaters.
  heater           The interface shared by all heating equipment.
  fuel             Heating fuels and their energy content.
  emissions        Greenhouse gas emissions.
  house            House descriptions, heat loss and hourly simulation.
  resilience       Heating during a power outage.
  common           Shared utilities, such as unit conversions.
"""

import importlib.metadata

from birches import house
from birches.boiler import Boiler, BoilerControl, CondensingBoiler, OilBoiler
from birches.common.checks import CalibrationWarning
from birches.electric_heater import ElectricHeater
from birches.emissions import WoodCarbon, compute_emissions
from birches.fuel import KEROSENE, NATURAL_GAS, OIL, PROPANE, WOOD, Fuel
from birches.furnace import DuctLocation, DuctSystem, Furnace
from birches.heat_pump import HeatPump, HeatPumpConstants, HeatPumpSystemType
from birches.heater import EnergySource, Heater, HeaterGroup, OperatingPoint, ZoneHeater
from birches.house import (
    AtticConstruction,
    Building,
    DoublePane,
    ExteriorStorm,
    FoundationConstruction,
    FoundationType,
    InteriorStorm,
    Opening,
    OpeningType,
    RatedWindow,
    Side,
    SinglePane,
    TriplePane,
    UnlistedWindows,
    Wall,
    WallSection,
    Zone,
)
from birches.resilience import HeaterOnBackup, compute_holding_temp, compute_hours_above, compute_supply_hours
from birches.stove import StoveType, WoodStove

# Read from pyproject.toml, the only place where the version is set.
__version__ = importlib.metadata.version("birches")

# These need OCHRE, so they load on first use.
_SIMULATOR_NAMES = ("HouseSimulation", "Site", "ZoneSimulation")

__all__ = [
    "AtticConstruction", "Boiler", "BoilerControl", "Building", "CalibrationWarning", "compute_emissions",
    "compute_holding_temp", "compute_hours_above", "compute_supply_hours", "CondensingBoiler", "DoublePane",
    "DuctLocation", "DuctSystem", "ElectricHeater", "EnergySource", "ExteriorStorm", "FoundationConstruction",
    "FoundationType", "Fuel", "Furnace", "Heater", "HeaterGroup", "HeaterOnBackup", "HeatPump", "HeatPumpConstants",
    "HeatPumpSystemType", "HouseSimulation", "InteriorStorm", "KEROSENE",
    "NATURAL_GAS", "OIL", "OilBoiler", "Opening", "OpeningType", "OperatingPoint", "PROPANE", "RatedWindow", "Side",
    "SinglePane", "Site", "StoveType", "TriplePane", "UnlistedWindows", "Wall", "WallSection", "WOOD", "WoodCarbon",
    "WoodStove", "Zone", "ZoneHeater", "ZoneSimulation",
]  # fmt: skip
# Left out if OCHRE isn't installed, as in birches.house.
__all__ = [name for name in __all__ if name not in _SIMULATOR_NAMES or name in house.__all__]


def __getattr__(name: str) -> object:
    if name not in _SIMULATOR_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(house, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
