"""Runs all steps from an address to a 3D model and a heat-loss estimate.

Typical usage example:

  result = scan("1600 Main St, Anytown, ME", Building(zones=(), year_built=1900))

From the command line, `python -m homescan.scan "address" --year 1900 --meter 600 --out house.html` writes a page that
opens in any browser without a server.
"""

import argparse
import base64
import dataclasses
import json
import pathlib
from collections.abc import Callable

import numpy as np
import pandas as pd
import requests
import shapely

from comparison.compare import compare
from homescan import construction, details, shape, sources
from model.building import Building, Zone

_VIEW_HALF_WIDTH_FT = 75.0
_PHOTO_HALF_WIDTH_FT = 110.0
_MAX_POINTS_SHOWN = 14_000
_MIN_POINTS_PER_FT2 = 0.05
# Below this share of laser points on the fitted roofs, the shape is only a rough guess.
_GOOD_FIT_SHARE = 0.6


def _choose_building(buildings: list[dict], local_map: sources.LocalMap) -> tuple[dict, object, float]:
    """Chooses the building at the center of the map, or else the nearest."""
    center = shapely.Point(0, 0)
    best = None
    for building in buildings:
        outline = local_map.from_degrees(shapely.from_wkb(building["geometry"]))
        if outline.geom_type == "MultiPolygon":
            outline = max(outline.geoms, key=lambda part: part.area)
        # A shed closer to the address point than the house must not win.
        if outline.area < 250:
            continue
        distance_ft = outline.distance(center)
        if best is None or distance_ft < best[2]:
            best = building, outline, distance_ft
    if best is None or best[2] > 120:
        raise sources.ScanError("No building outline was found near this address.")
    return best


def _load_points(place, outline) -> tuple[pd.DataFrame, dict]:
    """Loads the newest laser survey that has enough points on the house."""
    surveys = sources.find_lidar_surveys(place)
    if not surveys:
        raise sources.ScanError("The federal laser survey does not cover this address yet.")
    for survey in surveys:
        points = sources.load_lidar(survey, place)
        if len(points):
            density = shapely.contains_xy(outline, points["x"], points["y"]).sum() / outline.area
            if density >= _MIN_POINTS_PER_FT2:
                return points, survey | {"points_per_ft2": float(density)}
    raise sources.ScanError("The laser survey has too few points on this house.")


def _describe_section(section: shape.Section, share: float, zone: Zone, windows: int) -> dict:
    west, south, east, north = section.wall_box.bounds
    sides = sorted((east - west, north - south))
    return dataclasses.asdict(section) | {
        "corner_heights": section.compute_corner_heights(),
        "wall_height": section.wall_height,
        "ridge_height": section.ridge_height,
        "width_ft": sides[0],
        "length_ft": sides[1],
        "pitch": abs(section.slope) * 12,
        "stories": zone.stories,
        "floor_height_ft": zone.foundation.floor_height_ft,
        "windows": windows,
        "heat_loss_share": share,
    }


def scan(
    address: str,
    known: Building | None = None,
    metered_loss: float | None = None,
    overhang: float | None = None,
    report: Callable[[str], None] = lambda message: None,
) -> dict:
    """Builds a model of the house at an address.

    Args:
        address: Street address in the United States.
        known: What the owner knows about the house. Its zones are the parts of the house, largest first, or empty. Their
            sizes come from the laser scan.
        metered_loss: Heat loss in Btu/h per F, if known from the meter. None uses that of the known zones, if any.
        overhang: Distance in feet from the walls to the edge of the roof, or None to assume a typical one.
        report: Function that is told what is happening.

    Returns:
        A dictionary that can be written as JSON, for the web page.
    """
    known = known or Building(zones=())
    metered_loss = metered_loss or known.metered_ua_btu_per_h_per_f
    overhang = shape.OVERHANG_FT if overhang is None else overhang
    report("Finding the address")
    approximate = sources.find_place(address)
    place, is_surveyed = sources.refine_place(approximate, sources.load_overture("addresses", "address", approximate))
    local_map = sources.LocalMap(place.longitude, place.latitude)

    report("Finding the outline of the house")
    buildings = sources.load_overture("buildings", "building", place)
    building, outline, distance_ft = _choose_building(buildings, local_map)

    report("Downloading the federal laser scan")
    points, survey = _load_points(place, outline)

    report("Fitting walls and roofs")
    angle = shape.compute_rotation(outline)
    points["x"], points["y"] = shape.rotate(points["x"].to_numpy(), points["y"].to_numpy(), angle)
    traced = shape.rotate_outline(outline, angle)
    try:
        ground_height, ground_range = shape.compute_ground_height(traced, points)
    except ValueError as error:
        raise sources.ScanError(str(error)) from error
    points["height"] = points["z"] - ground_height
    aligned, shift = shape.align_outline(traced, points)
    sections = shape.divide_outline(aligned, points, overhang=overhang)
    if not sections:
        raise sources.ScanError("No roof could be recognized in the laser scan.")
    sections.sort(key=lambda section: section.area, reverse=True)

    report("Looking for porches, decks and chimneys")
    platforms = details.find_platforms(sections, points)
    chimneys = details.find_chimneys(sections, points)

    report("Comparing with similar homes")
    homes = sources.load_state_homes(place.state)
    walls = details.describe_walls(sections, angle)
    try:
        building_known = construction.describe_building(sections, known)
        estimate, examples = construction.estimate(building_known, homes, metered_loss)
    except ValueError as error:
        raise sources.ScanError(str(error)) from error

    report("Simulating a year of heating")
    typical_year = sources.load_typical_year(place)
    heating = (
        None if typical_year is None
        else compare(examples, typical_year, place.latitude, place.longitude, place.state, place.county)
        | {"gas_share": construction.compute_gas_share(homes)}
    )  # fmt: skip

    report("Downloading the aerial photo")
    try:
        photo = base64.b64encode(sources.load_photo(local_map, _PHOTO_HALF_WIDTH_FT)).decode()
    except (sources.ScanError, requests.RequestException):
        photo = None

    near = points[(points["x"].abs() < _VIEW_HALF_WIDTH_FT) & (points["y"].abs() < _VIEW_HALF_WIDTH_FT)]
    near = near[near["height"] < 90]
    if len(near) > _MAX_POINTS_SHOWN:
        near = near.sample(_MAX_POINTS_SHOWN, random_state=0)
    cloud = np.round(near[["x", "y", "height"]].to_numpy(), 1)
    total_area = sum(section.area for section in sections)
    fit_share = sum(section.explained_share * section.area for section in sections) / total_area
    return {
        "address": place.matched_address,
        "fit_share": fit_share,
        "heating": heating,
        "is_good_fit": fit_share >= _GOOD_FIT_SHARE,
        "place": {
            "is_surveyed": is_surveyed,
            "geocoder_error_ft": sources.compute_distance_ft(approximate, place),
        },
        "outline": {
            "sources": sorted({source["dataset"] for source in building["sources"]}),
            "traced": np.round(np.array(traced.exterior.coords), 1).tolist(),
            "aligned": np.round(np.array(aligned.exterior.coords), 1).tolist(),
            "shift": [int(value) for value in shift],
            "area_ft2": float(outline.area),
            "distance_ft": float(distance_ft),
            "buildings_nearby": len(buildings),
        },
        "lidar": survey | {
            "count": len(points), "ground_range_ft": ground_range, "cloud": cloud.ravel().tolist(),
            "on_ground": (near["kind"] == 2).astype(int).tolist(),
        },
        "sections": [
            _describe_section(section, share, zone, window_count)
            for section, share, zone, window_count in zip(
                sections, estimate["section_shares"], building_known.zones, estimate["windows"], strict=True
            )
        ],
        "platforms": [dataclasses.asdict(platform) for platform in platforms],
        "chimneys": chimneys,
        "windows": details.place_windows(sections, building_known.zones, estimate["windows"]),
        "walls": walls,
        "rotation_deg": float(np.degrees(angle)),
        "photo": photo,
        "photo_half_width_ft": _PHOTO_HALF_WIDTH_FT,
        "building": building_known.to_dict(),
        "building_toml": building_known.to_toml(),
        "estimate": estimate,
        "assumptions": {
            "overhang_ft": overhang,
            "window_width_ft": details.WINDOW_WIDTH_FT,
            "window_height_ft": details.WINDOW_HEIGHT_FT,
        },
    }  # fmt: skip


def build_page(result: dict | None = None) -> str:
    """Creates the web page. With a result, the page shows that house and needs no server."""
    folder = pathlib.Path(__file__).parent / "static"

    def encode(name):
        return "data:text/javascript;base64," + base64.b64encode((folder / "vendor" / name).read_bytes()).decode()

    imports = {"three": encode("three.module.min.js"), "orbit-controls": encode("OrbitControls.js")}
    imports |= {name: encode(f"../{name}.js") for name in ("building", "costs", "resilience", "photo", "photo-panel")}
    page = (folder / "index.html").read_text()
    # Escaping "<" keeps any text in the data from ending the script element.
    data = json.dumps(result).replace("<", "\\u003c")
    return (
        page.replace("__IMPORT_MAP__", json.dumps({"imports": imports}))
        .replace("__STYLE__", (folder / "style.css").read_text())
        .replace("__RESULT__", data)
        .replace("__APP__", (folder / "app.js").read_text())
    )


def main() -> None:
    """Scans one address from the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address")
    parser.add_argument("--year", type=int, help="year built")
    parser.add_argument("--meter", type=float, help="heat loss from the meter in Btu/h per F")
    parser.add_argument(
        "--building", type=pathlib.Path, help="what you know, in the table [building] of a file like example/house.toml"
    )
    parser.add_argument("--out", type=pathlib.Path, help="web page to write")
    arguments = parser.parse_args()
    try:
        known = Building.load(arguments.building) if arguments.building else Building(zones=())
        if arguments.year:
            known = dataclasses.replace(known, year_built=arguments.year)
        result = scan(arguments.address, known, arguments.meter, report=print)
    except (sources.ScanError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    for section in result["sections"]:
        print(
            f"{section['width_ft']:.0f} x {section['length_ft']:.0f} ft, {section['stories']:g} stories, "
            f"{section['roof']} roof {section['pitch']:.0f}/12, walls {section['wall_height']:.0f} ft, ridge "
            f"{section['ridge_height']:.0f} ft, {section['heat_loss_share']:.0%} of heat loss, roof explains "
            f"{section['explained_share']:.0%} of points within {section['roughness'] * 12:.1f} in."
        )
    for item in result["platforms"]:
        length, depth = item["north"] - item["south"], item["east"] - item["west"]
        if item["side"] in ("south", "north"):
            length, depth = depth, length
        print(f"{item['kind']}, {length:.0f} x {depth:.0f} ft, {item['wall_height']:.0f} ft above the ground")
    for item in result["chimneys"]:
        print(f"chimney, top {item['height']:.0f} ft above the ground")
    if not result["place"]["is_surveyed"]:
        print("WARNING: this address has no surveyed point, so this may be a neighbor's house.")
    if not result["is_good_fit"]:
        print("WARNING: the roofs match few of the laser points, so this shape is only a rough guess.")
    loss = result["estimate"]["heat_loss"]
    print(f"Heat loss {loss['middle']:.0f} Btu/h per F, likely {loss['low']:.0f} to {loss['high']:.0f}")
    for topic, found in result["estimate"]["construction"].items():
        print(f"  {topic}: " + ", ".join(f"{item['label']} {item['share']:.0%}" for item in found["odds"]))
    if arguments.out:
        arguments.out.write_text(build_page(result))


if __name__ == "__main__":
    main()
