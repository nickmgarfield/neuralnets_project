"""Translates a Zone into inputs for OCHRE: surfaces, their material layers, and the spaces they enclose.

OCHRE comes with a library of standard assemblies. Walls get layers computed from their WallSection. Every other surface
uses the closest standard assembly, adjusted to the R-value of the zone. OCHRE uses metric units.
"""

import functools
import pathlib
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import pandas as pd

from birches.common.checks import get_known
from birches.common.units import M2_PER_FT2, M_PER_FT, W_PER_M2_K_PER_BTU_PER_H_PER_FT2_F
from birches.house.building import FoundationType, Side, Wall, WallSection, Zone
from birches.house.geometry import ROOF_PITCH_DEG, SurfaceAreas, compute_attic_height, compute_surface_areas
from birches.house.ochre_loader import envelope_utils, load_csv

_AZIMUTHS = {Side.NORTH: 0, Side.EAST: 90, Side.SOUTH: 180, Side.WEST: 270}

# Fraction of sunlight that gets through curtains and shades, as OCHRE assumes.
_SHADING = 0.7

# Surfaces exposed to the sun.
OUTDOOR_SURFACES = ("Exterior Wall", "Window", "Door", "Attic Wall", "Attic Roof", "Rim Joist")

# ASSUMED: attic vent area divided by attic floor area.
_ATTIC_VENT_SHARE = 1 / 300
# ASSUMED: air changes per hour in the crawlspace or basement.
_AIR_CHANGES_BELOW = {FoundationType.VENTED_CRAWLSPACE: 2.0, FoundationType.HEATED_BASEMENT: 0.1}
_USUAL_AIR_CHANGES_BELOW = 0.3
# Fraction of the heat delivered to a heated basement, as OCHRE assumes.
BASEMENT_HEAT_SHARE = 0.2

# OCHRE's standard assemblies, by their insulation. OCHRE's R-13 basement walls are left out, because they lose more
# heat than its R-10 ones.
_ATTICS = {0: "Uninsulated", 7: "R-7", 13: "R-13", 19: "R-19", 30: "R-30", 38: "R-38", 49: "R-49", 60: "R-60"}
_FLOORS = {0: "Uninsulated", 13: "Ceiling R-13", 19: "Ceiling R-19", 30: "Ceiling R-30", 38: "Ceiling R-38"}
_FOUNDATION_WALLS = {0: "Uninsulated", 5: "R5", 10: "R10", 15: "R15"}
_RIM_JOISTS = {0: "Uninsulated", 5: "R-5, Exterior", 10: "R-10, Exterior", 15: "R-15, Exterior"}
_SLABS = {0: "Uninsulated", 5: "2ft R5 Exterior", 10: "2ft R10 Exterior"}
_FOUNDATION_NAMES = {
    FoundationType.HEATED_BASEMENT: "Finished Basement",
    FoundationType.UNHEATED_BASEMENT: "Unfinished Basement",
    FoundationType.VENTED_CRAWLSPACE: "Crawlspace",
    FoundationType.SEALED_CRAWLSPACE: "Crawlspace",
}


class _Layer(NamedTuple):
    """One material layer of a wall, floor or ceiling, such as the drywall.

    Attributes:
        insulation_r: R-value.
        capacity_kj_per_m2_k: Heat capacity per area, in OCHRE's units.
    """

    insulation_r: float
    capacity_kj_per_m2_k: float


# Heat capacity of foam board, which is small. From OCHRE's rigid insulation.
_FOAM_CAPACITY_PER_R = 0.2
# R-value per inch of wood studs, fraction of the wall taken up by framing, and R-value of an empty cavity. The last two
# were fitted to OCHRE's five wood-stud walls, and reproduce their R-values within 3%.
_STUD_R_PER_IN = 1.25
_FRAMING_SHARE = 0.22
_AIR_GAP_R = 1.2
# Combined R-value of the air films on both faces of a wall, equivalent to OCHRE's convection and radiation. With this
# value, a zone with two different walls comes within 0.3% of running OCHRE on each wall separately, for cavities from
# empty to R-21.
_AIR_FILMS_R = 1.5
# R-value per inch of glass fiber batts. Insulation thinner than the studs leaves an air gap.
_BATT_R_PER_IN = 3.2


def _compute_stud_layer_r(cavity_r: float, stud_depth_in: float) -> float:
    """Computes the R-value of a stud layer, with heat flowing through the studs and the insulation in parallel."""
    gap_in = min(max(stud_depth_in - cavity_r / _BATT_R_PER_IN, 0.0), 1.0)
    cavity_u = (1 - _FRAMING_SHARE) / (cavity_r + gap_in * _AIR_GAP_R)
    return 1 / (cavity_u + _FRAMING_SHARE / (stud_depth_in * _STUD_R_PER_IN))


def _list_wall_layers(section: WallSection) -> list[_Layer]:
    """Lists the layers of a wood-frame wall from the outside in: siding, foam board, sheathing, studs and drywall."""
    siding, sheathing, studs, drywall = _load_layers("Exterior Wall", "WoodStud", "wood siding", "Uninsulated")
    cavity_r = get_known(section.cavity_r, "walls.section.cavity_r")
    stud_depth_in = get_known(section.stud_depth_in, "walls.section.stud_depth_in")
    studs = studs._replace(insulation_r=_compute_stud_layer_r(cavity_r, stud_depth_in))
    foam_r = section.foam_board_r
    foam = [_Layer(foam_r, foam_r * _FOAM_CAPACITY_PER_R)] if foam_r else []
    return [siding, *foam, sheathing, studs, drywall]


def _average_walls(walls: tuple[Wall, ...]) -> list[_Layer]:
    """Combines the walls of a zone into one wall with the same heat loss, because OCHRE accepts only one.

    U-factors are averaged by area. The result has the layers of the first wall, with their R-values scaled to match.
    """
    sections = [_list_wall_layers(wall.section) for wall in walls]
    if len(walls) == 1:
        return sections[0]
    totals_r = [sum(layer.insulation_r for layer in layers) for layers in sections]
    u_factor = sum(wall.area_share / (total_r + _AIR_FILMS_R) for wall, total_r in zip(walls, totals_r, strict=True))
    scale = (1 / u_factor - _AIR_FILMS_R) / totals_r[0]
    return [layer._replace(insulation_r=layer.insulation_r * scale) for layer in sections[0]]


def _adjust_layers(
    insulation_r: float, assemblies: dict[int, str], boundary: str, construction: str = "", finish: str = ""
) -> list[_Layer]:
    """Returns the layers of the closest OCHRE assembly, with the insulation layer adjusted to the requested R-value.

    The R-value of the whole assembly is interpolated between OCHRE's assemblies, and extrapolated beyond the best one.
    """
    names = [_load_layers(boundary, construction, finish, name) for name in assemblies.values()]
    steps, totals = list(assemblies), [sum(layer.insulation_r for layer in layers) for layers in names]
    beyond_r = max(insulation_r - steps[-1], 0.0)
    total_r = np.interp(insulation_r, steps, totals) + beyond_r * (totals[-1] - totals[-2]) / (steps[-1] - steps[-2])
    nearest = min(range(len(steps)), key=lambda i: abs(steps[i] - insulation_r))
    layers = list(names[nearest])
    # The layer with the highest R-value is the insulation, or stands in for the air and soil around the surface.
    best = max(range(len(layers)), key=lambda i: layers[i].insulation_r)
    layers[best] = layers[best]._replace(insulation_r=layers[best].insulation_r + float(total_r) - totals[nearest])
    return layers


@functools.cache
def _load_layers(boundary: str, construction: str = "", finish: str = "", insulation: str = "") -> tuple[_Layer, ...]:
    """Loads the layers of an assembly from OCHRE's library."""
    assemblies, materials = _load_library()
    chosen = assemblies[assemblies["Boundary Name"] == boundary]
    for column, value in (
        ("Construction Type", construction),
        ("Finish Type", finish),
        ("Insulation Details", insulation),
    ):
        if value:
            chosen = chosen[chosen[column] == value]
    (kind,) = chosen["Boundary Type"]
    rows = materials[(materials["Boundary Name"] == boundary) & (materials["Boundary Type"] == kind)]
    return tuple(
        _Layer(resistance * W_PER_M2_K_PER_BTU_PER_H_PER_FT2_F, capacity)
        for resistance, capacity in zip(rows[_RESISTANCE], rows[_CAPACITY], strict=True)
    )


_RESISTANCE = "Resistance (m^2-K/W)"
_CAPACITY = "Capacitance (kJ/m^2-K)"


@functools.lru_cache(maxsize=1)
def _load_library() -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(
        load_csv(name, sub_folder="Envelope").fillna("")
        for name in ("Envelope Boundary Types.csv", "Envelope Materials.csv")
    )


def write_library(surfaces: dict[str, dict], folder: pathlib.Path) -> dict[str, str]:
    """Writes the layers to library files in the format OCHRE reads, and returns the names it needs to find them."""
    layers = [(name, layer) for name, surface in surfaces.items() for layer in surface.get("Layers", ())]
    materials = pd.DataFrame(
        {
            "Boundary Name": [name for name, _ in layers],
            "Boundary Type": "custom",
            _RESISTANCE: [layer.insulation_r / W_PER_M2_K_PER_BTU_PER_H_PER_FT2_F for _, layer in layers],
            _CAPACITY: [layer.capacity_kj_per_m2_k for _, layer in layers],
        }
    )
    totals = materials.groupby("Boundary Name", as_index=False)[_RESISTANCE].sum()
    assemblies = pd.DataFrame(
        {
            "Boundary Name": totals["Boundary Name"],
            "Boundary Type": "custom",
            "Assembly R Value": totals[_RESISTANCE] * W_PER_M2_K_PER_BTU_PER_H_PER_FT2_F,
        }
    )
    files = {"boundary_types_file": assemblies, "materials_file": materials}
    for name, table in files.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return {name: str(folder / f"{name}.csv") for name in files}


def _describe_surface(
    areas_ft2: Iterable[float], azimuths: Iterable[float] | None = None, **properties: object
) -> dict[str, object]:
    surface = {"Area (m^2)": [area * M2_PER_FT2 for area in areas_ft2]}
    if azimuths is not None:
        surface["Azimuth (deg)"] = list(azimuths)
    names = {
        "layers": "Layers",
        "u_factor": "U Factor (W/m^2-K)",
        "solar_heat_gain": "SHGC (-)",
        "shading": "Shading Fraction (-)",
        "tilt": "Tilt (deg)",
    }
    return surface | {names[key]: value for key, value in properties.items()}


def create_boundaries(zone: Zone) -> dict[str, dict]:
    """Creates OCHRE's list of surfaces for a zone, each with its layers."""
    foundation = zone.foundation
    areas = compute_surface_areas(zone)
    foundation_wall_r = get_known(foundation.wall_r, "foundation.wall_r")
    foundation_kind = get_known(foundation.kind, "foundation.kind")
    above_ground_r = foundation_wall_r if foundation.above_ground_wall_r is None else foundation.above_ground_wall_r
    # Split the walls equally among the four sides. Orientation hardly matters, because little solar heat gets through
    # an opaque wall.
    sides = _AZIMUTHS.values()
    describe = _describe_surface
    surfaces = {
        "Exterior Wall": describe([areas.walls_ft2 / 4] * 4, sides, layers=_average_walls(zone.walls)),
        "Attic Floor": describe(
            [areas.ceiling_ft2],
            layers=_adjust_layers(get_known(zone.attic.insulation_r, "attic.insulation_r"), _ATTICS, "Attic Floor"),
        ),
        "Attic Wall": describe(
            [areas.gables_ft2 / 2] * 2,
            (90, 270),
            layers=_load_layers("Attic Wall", "WoodStud", "wood siding", "Est. R-3.1"),
        ),
        "Attic Roof": describe(
            [areas.roof_ft2 / 2] * 2,
            (0, 180),
            tilt=ROOF_PITCH_DEG,
            layers=_load_layers("Attic Roof", "Pitched", "asphalt or fiberglass shingles"),
        ),
        "Interior Wall": describe([zone.floor_area_ft2], layers=_load_layers("Interior Wall")),
        "Indoor Furniture": describe([0.4 * zone.floor_area_ft2], layers=_load_layers("Indoor Furniture")),
    }
    if areas.windows_ft2:
        surfaces["Window"] = _describe_windows(areas)
    if areas.doors_ft2:
        surfaces["Door"] = describe([areas.doors_ft2], [0], layers=_load_layers("Door", insulation="R-2.1"))
    if areas.shared_wall_ft2:
        surfaces["Adjacent Wall"] = describe([areas.shared_wall_ft2], layers=_load_layers("Adjacent Wall", "WoodStud"))

    if foundation_kind is FoundationType.SLAB:
        surfaces["Floor"] = describe([zone.footprint_ft2], layers=_adjust_layers(foundation_wall_r, _SLABS, "Floor"))
    else:
        kind = _FOUNDATION_NAMES[foundation_kind]
        surfaces |= {
            "Foundation Ceiling": describe(
                [zone.footprint_ft2],
                layers=_adjust_layers(
                    get_known(foundation.floor_insulation_r, "foundation.floor_insulation_r"),
                    _FLOORS,
                    "Foundation Ceiling",
                ),
            ),
            "Foundation Floor": describe(
                [zone.footprint_ft2], layers=_load_layers("Foundation Floor", insulation="Uninsulated")
            ),
            "Foundation Wall": describe(
                [areas.foundation_wall_ft2],
                layers=_adjust_layers(foundation_wall_r, _FOUNDATION_WALLS, "Foundation Wall", kind),
            ),
            # OCHRE has no surface for the foundation wall above the ground, so model it as part of the rim joist.
            "Rim Joist": describe(
                [areas.rim_ft2 / 4] * 4,
                sides,
                layers=_adjust_layers(above_ground_r, _RIM_JOISTS, "Rim Joist", finish="wood siding"),
            ),
            "Foundation Furniture": describe([0.4 * zone.footprint_ft2], layers=_load_layers("Foundation Furniture")),
        }
    for name, surface in surfaces.items():
        surface["Exterior Zone"] = "Outdoor" if name in OUTDOOR_SURFACES else "Elsewhere"
    return surfaces


def _describe_windows(areas: SurfaceAreas) -> dict:
    """Combines all windows into one surface with their average properties."""
    by_glazing, window_ft2 = areas.windows_by_glazing_ft2, areas.windows_ft2
    windows = [(get_known(glazing, "The glazing of a window"), area) for glazing, area in by_glazing]
    u_factor = sum(area * window.u_factor for window, area in windows) / window_ft2
    solar_heat_gain = sum(area * window.solar_heat_gain for window, area in windows) / window_ft2
    by_side = {side: areas.windows_by_side_ft2[side] for side in _AZIMUTHS if areas.windows_by_side_ft2[side]}
    return _describe_surface(
        by_side.values(),
        [_AZIMUTHS[side] for side in by_side],
        u_factor=u_factor * W_PER_M2_K_PER_BTU_PER_H_PER_FT2_F,
        solar_heat_gain=solar_heat_gain,
        shading=_SHADING,
    )


def create_spaces(zone: Zone, air_changes_at_50_pa: float) -> dict[str, dict]:
    """Creates OCHRE's description of the rooms, attic and foundation space: their volumes and air leakage."""
    foundation, foundation_kind = zone.foundation, get_known(zone.foundation.kind, "foundation.kind")
    attic_height_ft = compute_attic_height(zone)
    footprint_m2 = zone.footprint_ft2 * M2_PER_FT2
    construction = {
        "Conditioned Volume (m^3)": zone.volume_ft3 * M_PER_FT**3,
        "Indoor Floor Area (m^2)": zone.floor_area_ft2 * M2_PER_FT2,
        "Ceiling Height (m)": get_known(zone.ceiling_height_ft, "ceiling_height_ft") * M_PER_FT,
        "Indoor Floors": zone.stories,
        # OCHRE distributes air leakage differently for a house on a vented crawlspace.
        "Foundation Type": "Crawlspace" if foundation_kind is FoundationType.VENTED_CRAWLSPACE else None,
    }
    spaces = {
        "Indoor": {
            "Zone Area (m^2)": construction["Indoor Floor Area (m^2)"],
            "Volume (m^3)": construction["Conditioned Volume (m^3)"],
            **_compute_infiltration(zone, construction, air_changes_at_50_pa),
        },
        "Attic": {
            "Zone Area (m^2)": footprint_m2,
            "Volume (m^3)": footprint_m2 * attic_height_ft * M_PER_FT / 2,
            "Infiltration Method": "ELA",
            "ELA (cm^2)": _ATTIC_VENT_SHARE * footprint_m2 * 1e4,
            **envelope_utils.calculate_ela_coefficients("Attic", attic_height_ft * M_PER_FT, zone.height_ft * M_PER_FT),
        },
    }
    if foundation_kind is not FoundationType.SLAB:
        floor_height_ft = get_known(foundation.floor_height_ft, "foundation.floor_height_ft")
        height_ft = floor_height_ft + get_known(foundation.depth_ft, "foundation.depth_ft")
        spaces["Foundation"] = {
            "Zone Type": _FOUNDATION_NAMES[foundation_kind],
            "Zone Area (m^2)": footprint_m2,
            "Volume (m^3)": footprint_m2 * height_ft * M_PER_FT,
            "Infiltration Method": "ACH",
            "Air Changes (1/hour)": _AIR_CHANGES_BELOW.get(foundation_kind, _USUAL_AIR_CHANGES_BELOW),
        }
    return spaces


def _compute_infiltration(zone: Zone, construction: dict, air_changes_at_50_pa: float) -> dict:
    return envelope_utils.calculate_ashrae_infiltration_params(
        {
            "HousePressure": 50,
            "BuildingAirLeakage": {"UnitofMeasure": "ACH", "AirLeakage": air_changes_at_50_pa},
            "InfiltrationHeight": zone.height_ft,
        },
        construction,
        site={},
        has_flue_or_chimney=False,
    )
