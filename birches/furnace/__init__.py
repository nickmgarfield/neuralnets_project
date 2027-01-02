"""Furnaces, room heaters and ductwork. See docs/duct-propane-model.md.

furnace  Furnace, for warm-air furnaces and for room heaters without ducts.
ducts    DuctSystem, which computes the heat lost by ducts.
"""

from birches.furnace.ducts import DuctLocation, DuctOperatingPoint, DuctSystem
from birches.furnace.furnace import Furnace

__all__ = ["DuctLocation", "DuctOperatingPoint", "DuctSystem", "Furnace"]
