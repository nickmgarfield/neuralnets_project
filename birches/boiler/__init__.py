"""Oil, propane and natural gas boilers.

base        Boiler, the part of the model that all boilers share.
oil         OilBoiler. See docs/oil-boiler-model.md.
condensing  CondensingBoiler, for propane or natural gas. See docs/duct-propane-model.md.
"""

from birches.boiler.base import Boiler
from birches.boiler.condensing import CondensingBoiler
from birches.boiler.oil import BoilerControl, OilBoiler

__all__ = ["Boiler", "BoilerControl", "CondensingBoiler", "OilBoiler"]
