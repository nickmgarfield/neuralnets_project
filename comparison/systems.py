"""The ways to heat a house that are compared, each sized for the house as an installer would.

A system must hold the house at temperature in all but the coldest 1% of hours. What a heat pump cannot deliver in the
rest comes from electric baseboards.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from comparison.demand import Demand
from model.boiler import BTU_PER_GALLON_OIL, OilBoiler
from model.combustion import BTU_PER_GALLON_PROPANE, NATURAL_GAS, PROPANE
from model.electric import ElectricHeater
from model.equipment import EnergySource, Heater, HeaterGroup
from model.heat_pump import HeatPump
from model.installed import InstalledHeatPump, SystemType
from model.propane import CondensingBoiler
from model.stove import CERTIFIED_HOME_FACTOR, StoveType, WoodStove
from model.units import BTU_PER_KWH

BTU_PER_THERM = 100_000
# Gross heat in a cord of mixed hardwood, as state energy offices count it.
BTU_PER_CORD = 22_000_000

# Highest output at 47 F of a typical single-zone ductless unit, and of the largest ducted unit for homes.
_DUCTLESS_BTU_PER_H = 22_000.0
_LARGEST_DUCTED_BTU_PER_H = 60_000.0
# ASSUMED: boilers are 40% larger than needed, and not made smaller than this.
_BOILER_MARGIN = 1.4
_SMALLEST_OIL_BOILER_BTU_PER_H = 85_000.0
_SMALLEST_GAS_BOILER_BTU_PER_H = 60_000.0
# ASSUMED: a stove's usual fire, in lb of dry wood per hour.
_BURN_RATE_LB_PER_H = 3.0
# Typical rating in the federal study of equipment costs.
_STOVE_BTU_PER_H = 50_000.0

# The unit on the bill, and the energy in it.
_FUEL_UNITS = {
    EnergySource.OIL: ("oil_gallon", BTU_PER_GALLON_OIL),
    EnergySource.PROPANE: ("propane_gallon", BTU_PER_GALLON_PROPANE),
    EnergySource.NATURAL_GAS: ("gas_therm", BTU_PER_THERM),
}


class Plan(NamedTuple):
    """Equipment chosen for a house.

    Attributes:
        heater: Model of all the equipment together.
        size: Description for people.
        quantity: How much of it there is, in the unit that its price in comparison/installation.py is for.
        pieces: Pieces of equipment that need service.
        refrigerant_tons: Heat that heat pumps deliver at 5 F, in tons of 12,000 Btu/h, which sets their refrigerant.
    """

    heater: Heater
    size: str
    quantity: float = 1.0
    pieces: int = 1
    refrigerant_tons: float = 0.0


def _count_units(demand: Demand, unit: Heater) -> int:
    at_design = float(unit.compute_max_heat(demand.design_temp_f))
    # Below its lowest temperature a heat pump is no help, however many there are.
    at_design = at_design or float(unit.compute_max_heat(0.0))
    return max(1, math.ceil(demand.design_heat_btu_per_h / at_design))


def _compute_tons(unit: HeatPump) -> float:
    return float(unit.compute_max_heat(5.0)) / 12_000


def _create_ductless(demand: Demand, percentile: float) -> Plan:
    unit = InstalledHeatPump.from_system_type(
        HeatPump(_DUCTLESS_BTU_PER_H), SystemType.DUCTLESS_SINGLE_ZONE, percentile
    )
    count = _count_units(demand, unit)
    size = f"{count} outdoor {'unit' if count == 1 else 'units'}, each with one indoor unit"
    heater = HeaterGroup(unit, count)
    return Plan(heater, size, count, count, _compute_tons(HeatPump(_DUCTLESS_BTU_PER_H)) * count)


def _create_ducted(demand: Demand, percentile: float) -> Plan:
    count = _count_units(demand, HeatPump(_LARGEST_DUCTED_BTU_PER_H))
    share = demand.design_heat_btu_per_h / count
    fraction = float(HeatPump(1.0).compute_max_heat(max(demand.design_temp_f, 0.0)))
    heat_pump = HeatPump(share / fraction)
    unit = InstalledHeatPump.from_system_type(heat_pump, SystemType.DUCTED, percentile)
    size = f"{count} central {'unit' if count == 1 else 'units'}"
    tons = _compute_tons(heat_pump) * count
    return Plan(HeaterGroup(unit, count), f"{size}, with ducts inside the heated rooms", tons, count, tons)


def _create_oil_boiler(demand: Demand, _) -> Plan:
    size = max(_SMALLEST_OIL_BOILER_BTU_PER_H, _BOILER_MARGIN * demand.design_heat_btu_per_h)
    return Plan(OilBoiler(size), "typical boiler, kept warm all winter")


def _create_gas_boiler(fuel) -> Callable:
    def create(demand: Demand, _) -> Plan:
        size = max(_SMALLEST_GAS_BOILER_BTU_PER_H, _BOILER_MARGIN * demand.design_heat_btu_per_h)
        return Plan(CondensingBoiler(size, fuel=fuel), "condensing boiler with ordinary baseboards")

    return create


def _create_baseboards(demand: Demand, _) -> Plan:
    heater = ElectricHeater(2 * demand.design_heat_btu_per_h)
    return Plan(heater, "a thermostat in every room", demand.design_heat_btu_per_h / 1000)


class Use(NamedTuple):
    """What a system uses in a year.

    Attributes:
        amounts: Energy in the units on the bill: electricity_kwh, oil_gallon, propane_gallon, gas_therm and wood_cord.
        size: Description of the equipment.
        backup_share: Share of the heat that electric baseboards have to deliver.
        cold_night_kw: Electric power on a very cold night, baseboards included.
        quantity: See Plan.
        pieces: See Plan.
        refrigerant_tons: See Plan.
    """

    amounts: dict[str, float]
    size: str
    backup_share: float = 0.0
    cold_night_kw: float = 0.0
    quantity: float = 1.0
    pieces: int = 1
    refrigerant_tons: float = 0.0


def _run_heater(create: Callable, demand: Demand, percentile: float) -> Use:
    plan = create(demand, percentile)
    heater = plan.heater
    # A boiler that nobody needs is off, so days without heating do not count.
    is_on = demand.heat_btu_per_h.reshape(-1, 24).sum(axis=1).repeat(24) > 0
    heat, temp_f = demand.heat_btu_per_h[is_on], demand.outdoor_temp_f[is_on]
    point = heater.run_at_load(heat, temp_f)
    unmet_btu = float(point.unmet_load_btu_per_h.sum())
    amounts = {"electricity_kwh": float(point.power_kw.sum()) + unmet_btu / BTU_PER_KWH}
    if heater.energy_source in _FUEL_UNITS:
        unit, btu = _FUEL_UNITS[heater.energy_source]
        amounts[unit] = float(point.fuel_btu_per_h.sum()) / btu
    night = heater.run_at_load(np.array([demand.design_heat_btu_per_h]), np.array([demand.design_temp_f]))
    night_kw = float(night.power_kw[0]) + float(night.unmet_load_btu_per_h[0]) / BTU_PER_KWH
    return Use(
        amounts, plan.size, unmet_btu / max(demand.total_btu, 1.0), night_kw,
        plan.quantity, plan.pieces, plan.refrigerant_tons,
    )  # fmt: skip


def _burn_wood(demand: Demand, _) -> Use:
    point = WoodStove.from_type(StoveType.NONCATALYTIC).run_at_burn_rate(_BURN_RATE_LB_PER_H, wood_moisture=0.2)
    efficiency = float(point.efficiency) * CERTIFIED_HOME_FACTOR
    count = math.ceil(demand.design_heat_btu_per_h / _STOVE_BTU_PER_H)
    size = f"{count} {'stove' if count == 1 else 'stoves'}, if the heat could reach every room"
    return Use({"wood_cord": demand.total_btu / efficiency / BTU_PER_CORD}, size, quantity=count, pieces=count)


class System(NamedTuple):
    """A way to heat a house.

    Attributes:
        key: Short name for programs.
        name: Name for people.
        run: Computes the use of energy for a demand and a percentile of the quality of installation.
        has_spread: Whether that quality makes a measured difference.
    """

    key: str
    name: str
    run: Callable[[Demand, float], Use]
    has_spread: bool = False


def _create_system(key: str, name: str, create: Callable, **options) -> System:
    return System(key, name, lambda demand, percentile: _run_heater(create, demand, percentile), **options)


SYSTEMS = (
    _create_system("ductless", "Ductless heat pumps", _create_ductless, has_spread=True),
    _create_system("ducted", "Central heat pump", _create_ducted, has_spread=True),
    _create_system("gas", "Natural gas boiler", _create_gas_boiler(NATURAL_GAS)),
    _create_system("oil", "Oil boiler", _create_oil_boiler),
    _create_system("propane", "Propane boiler", _create_gas_boiler(PROPANE)),
    System("wood", "Wood stove", _burn_wood),
    _create_system("baseboard", "Electric baseboards", _create_baseboards),
)
