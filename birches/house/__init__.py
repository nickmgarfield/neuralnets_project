"""House descriptions, heat loss and hourly simulation. See docs/house-model.md.

  building         Building, which describes a house: its dimensions, walls, windows, attic and foundation.
  insulation       Insulation types and their R-values.
  windows          Window types, with and without storm windows.
  air_leakage      Converts leakage areas to blower door airflow.
  geometry         Surface areas of a house.
  heat_loss        Steady heat loss of a house, by component.
  weather          Site, the hourly weather at a house.
  simulation       HouseSimulation, which simulates a house and its heaters hour by hour.
  zone_simulation  ZoneSimulation, which simulates a single zone.
  ochre_model      Translates a house into inputs for OCHRE.
  ochre_loader     Imports OCHRE.

Everything from heat_loss down needs OCHRE. Install it with `pip install "birches[house]"`. These modules load on first
use, because importing OCHRE takes a second.
"""

import importlib
import importlib.util

from birches.house.building import (
    AtticConstruction,
    Building,
    FoundationConstruction,
    FoundationType,
    Opening,
    OpeningType,
    Side,
    UnlistedWindows,
    Wall,
    WallSection,
    Zone,
)
from birches.house.geometry import SurfaceAreas, compute_surface_areas
from birches.house.insulation import R_PER_IN, Insulation, compute_insulation_r
from birches.house.windows import DoublePane, ExteriorStorm, InteriorStorm, RatedWindow, SinglePane, TriplePane

_SIMULATOR_MODULES = {
    "ZoneLoss": "heat_loss",
    "compute_buildings_ua": "heat_loss",
    "compute_zone_loss": "heat_loss",
    "HouseResult": "simulation",
    "HouseSimulation": "simulation",
    "ZoneSimulation": "zone_simulation",
    "Site": "weather",
}

__all__ = [
    "AtticConstruction",
    "Building",
    "DoublePane",
    "ExteriorStorm",
    "FoundationConstruction",
    "FoundationType",
    "HouseResult",
    "HouseSimulation",
    "Insulation",
    "InteriorStorm",
    "Opening",
    "OpeningType",
    "R_PER_IN",
    "RatedWindow",
    "Side",
    "SinglePane",
    "Site",
    "SurfaceAreas",
    "TriplePane",
    "UnlistedWindows",
    "Wall",
    "WallSection",
    "Zone",
    "ZoneLoss",
    "ZoneSimulation",
    "compute_buildings_ua",
    "compute_insulation_r",
    "compute_surface_areas",
    "compute_zone_loss",
]
# `from birches.house import *` imports every name in this list, so leave out those that need OCHRE if it isn't
# installed.
if importlib.util.find_spec("ochre") is None:
    __all__ = [name for name in __all__ if name not in _SIMULATOR_MODULES]


def __getattr__(name: str) -> object:
    if name not in _SIMULATOR_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    importlib.import_module("birches.house.ochre_loader")  # Says what to install if OCHRE is missing.
    return getattr(importlib.import_module(f"birches.house.{_SIMULATOR_MODULES[name]}"), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
