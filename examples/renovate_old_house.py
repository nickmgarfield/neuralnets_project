"""Estimates what each renovation of an old house saved, and which ones to do next.

Usage: python examples/renovate_old_house.py

It needs `pip install "birches[house]"`, which installs the house simulator. It prints four tables:

1. Heat loss and yearly heating cost after each past renovation.
2. Heat loss of each room today.
3. Heat loss of the windows, with and without storm windows.
4. Cost, savings and payback of the next renovations: basement ceiling insulation, more attic insulation, attic air
sealing and storm windows.

The house is a made-up example of a common type in Maine: built in 1930 without insulation and improved a piece at a
time. It has two floors of four rooms and a one-story ell with two rooms.

- Walls: dense-packed cellulose, except the south wall, which was rebuilt with spray foam on the first floor and mineral
wool on the second.
- Attic: 6 inches of cellulose.
- Basement: spray foam on the brick above the ground, bare fieldstone below, and a dirt floor.
- Heating: a ductless heat pump downstairs, one upstairs and one in the ell.

To describe another house, change the constants at the top of the file and the rooms in create_house(). Each stack of
rooms is one zone.

Limitations:

- Costs are for materials only.
- The air leakage is the average for a house of this age. Only a blower door test can tell you the real value.
- The ground is taken to be as cold as the outdoor air, which overstates the savings from basement insulation.
- A basement under an insulated floor gets colder, and its pipes may need protection from freezing.
- The air leakage of the windows is the average of old windows tested in Vermont. See birches/house/windows.py.
"""

import dataclasses

import numpy as np

import birches
from birches import HeatPumpSystemType
from birches.common.units import BTU_PER_KWH, BTU_PER_MMBTU
from birches.house import Insulation, compute_insulation_r, compute_zone_loss
from birches.house.building import estimate_air_changes
from birches.house.heat_loss import PARTS
from birches.house.windows import Glazing

# ASSUMED: dimensions of the house. The long sides of the main house face south and north.
YEAR_BUILT = 1930
MAIN_WIDTH_FT, MAIN_LENGTH_FT, MAIN_STORIES = 28, 32, 2
ELL_WIDTH_FT, ELL_LENGTH_FT = 16, 22
CEILING_HEIGHT_FT = 8
# An interior wall divides the ell into one third and two thirds.
ELL_NEAR_SHARE = 1 / 3
# ASSUMED: window area as a fraction of the wall area.
WINDOW_SHARE = 0.12

# ASSUMED: windows are 34 inches wide and 6 ft high. Each floor of the main house has two on the south, two on the north
# and three on the east. The ell has two windows and a door on the south, and one window on the west.
WINDOW_WIDTH_FT, WINDOW_HEIGHT_FT = 34 / 12, 6.0
DOOR_WIDTH_FT, DOOR_HEIGHT_FT = 3.0, 6.7
# ASSUMED: single-pane windows without storm windows.
GLAZING = birches.SinglePane()
WINDOWS = {
    "Single pane": birches.SinglePane(),
    "Storm windows": birches.SinglePane(storm=birches.ExteriorStorm()),
    "Low-e storm windows": birches.SinglePane(storm=birches.ExteriorStorm(low_e=True)),
}

# Studs in old houses are a full 4 inches deep. The attic joists are 6 inches.
STUD_DEPTH_IN = 4.0
WALL_CELLULOSE_R = compute_insulation_r(Insulation.CELLULOSE_DENSE, STUD_DEPTH_IN)
ATTIC_CELLULOSE_R = compute_insulation_r(Insulation.CELLULOSE_LOOSE, 6.0)
ROCKWOOL_R = compute_insulation_r(Insulation.MINERAL_WOOL_BATT, 3.5)
# ASSUMED: 3 inches of closed-cell foam in the south wall and 2 inches on the brick.
WALL_FOAM_R = compute_insulation_r(Insulation.CLOSED_CELL_FOAM, 3.0)
BASEMENT_FOAM_R = compute_insulation_r(Insulation.CLOSED_CELL_FOAM, 2.0)
# ASSUMED: a 5 ft deep basement, and a first floor 1.5 ft above the ground. The ell is on a slab with R-5 around its
# edge.
BASEMENT_DEPTH_FT, FLOOR_HEIGHT_FT = 5.0, 1.5
SLAB_EDGE_R = 5

# Past renovations in order. Each step includes the ones before it.
STEPS = (
    "As built",
    "Cellulose in the walls",
    "Cellulose in the attic",
    "South wall redone",
    "Foam on the basement wall",
)

OUTDOOR_TEMP_F, ROOM_TEMP_F = 5.0, 68.0
PART_NAMES = {"openings": "windows, doors", "air_leakage": "air leakage"}

# Hours per year in each 5 F bin of outdoor temperature, by the center of the bin. Same as in
# examples/compare_heaters.py.
OUTDOOR_TEMPS_F = np.arange(-7.5, 60, 5)
HOURS = np.array([1, 21, 26, 89, 240, 452, 543, 413, 642, 773, 644, 507, 788, 752])
# ASSUMED: balance point. In warmer weather, heat from the sun, people and appliances is enough.
BALANCE_TEMP_F = 60
# Price per kWh. Average for homes in Maine from January to October 2026 (https://www.eia.gov/electricity/monthly/).
ELECTRICITY_PRICE = 0.303
# Insulation thickness of the next renovations. Batts for 2x6 and 2x8 framing both come close to the depth of the
# basement joists. In the attic, the new insulation goes on top of the existing cellulose.
JOIST_BATTS_IN = (5.5, 7.25)
ATTIC_BATT_IN, ATTIC_LOOSE_IN = 7.25, 9.0
# ASSUMED: fraction of the house's air leakage that attic air sealing removes.
ATTIC_SEALED_LEAK_SHARE = 0.15
# Material cost per square foot per inch. Mineral wool is from a pallet of R-30 Comfortbatt at Home Depot in January
# 2027, $3.48 per ft2. ASSUMED: wood fiber batts cost the same, a 25 lb bag of cellulose costs $17 and covers 26 ft2 at
# R-30, and a bag of loose wood fiber costs $35 and covers 23 ft2 at R-30.
PRICES_PER_FT2_IN = {
    Insulation.MINERAL_WOOL_BATT: 0.48,
    Insulation.WOOD_FIBER_BATT: 0.48,
    Insulation.CELLULOSE_LOOSE: 0.07,
    Insulation.WOOD_FIBER_LOOSE: 0.17,
}
# ASSUMED: cost of spray foam and caulk for the attic, and of each storm window.
SEALING_COST = 300
STORM_WINDOW_COST, LOW_E_STORM_WINDOW_COST = 180, 230

# ASSUMED: three ductless heat pumps of this size. Electric baseboards cover any load above their capacity.
HEAT_PUMPS = birches.HeaterGroup(birches.HeatPump(22_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE), 3)


def create_house(
    step: int = len(STEPS) - 1,
    *,
    joist_r: float = 0.0,
    added_attic_r: float = 0.0,
    sealed_leak_share: float = 0.0,
    glazing: Glazing = GLAZING,
) -> birches.Building:
    """Creates the house at any stage of its renovation.

    Args:
        step (int): Index in STEPS of the last renovation done. The default is the house today.
        joist_r (float): R-value of insulation added to the basement ceiling.
        added_attic_r (float): R-value of insulation added to the attic floor.
        sealed_leak_share (float): Fraction of the air leakage removed by air sealing.
        glazing (Glazing): Type of all the windows.

    Returns:
        birches.Building: The house, with one zone for each stack of rooms in the main house and one for each room of
        the ell.
    """
    cellulose_wall = birches.WallSection(WALL_CELLULOSE_R if step >= 1 else 0, STUD_DEPTH_IN)
    shared = {
        "ceiling_height_ft": CEILING_HEIGHT_FT,
        "walls": (birches.Wall(cellulose_wall),),
        "attic": birches.AtticConstruction((ATTIC_CELLULOSE_R if step >= 2 else 0) + added_attic_r),
        "glazing": glazing,
        "seen_sides": tuple(birches.Side),
        "unlisted_windows": birches.UnlistedWindows(wall_share=0.0),
    }

    def list_windows(**counts: int) -> tuple[birches.Opening, ...]:
        window = birches.OpeningType.WINDOW
        return tuple(
            birches.Opening(window, WINDOW_WIDTH_FT, WINDOW_HEIGHT_FT, count, side=birches.Side[side.upper()])
            for side, count in counts.items()
        )

    basement = birches.FoundationConstruction(
        birches.FoundationType.UNHEATED_BASEMENT,
        FLOOR_HEIGHT_FT,
        BASEMENT_DEPTH_FT,
        wall_r=0,
        floor_insulation_r=joist_r,
        above_ground_wall_r=BASEMENT_FOAM_R if step >= 4 else 0,
    )
    # Each stack of rooms has one exterior wall on a long side of the house and one on a short side, and touches two
    # other stacks.
    room_width_ft, room_length_ft = MAIN_WIDTH_FT / 2, MAIN_LENGTH_FT / 2
    # Windows of both floors. Each side is split between two stacks.
    windows = {
        "Southwest": list_windows(south=2),
        "Southeast": list_windows(south=2, east=3),
        "Northwest": list_windows(north=2),
        "Northeast": list_windows(north=2, east=3),
    }
    zones = []
    for name, openings in windows.items():
        zone = birches.Zone(
            f"{name} rooms",
            room_width_ft,
            room_length_ft,
            stories=MAIN_STORIES,
            foundation=basement,
            shared_wall_ft=room_width_ft + room_length_ft,
            openings=openings,
            **shared,
        )
        if name.endswith("west"):
            # ASSUMED: the ell touches both west stacks equally on the first floor. Above the ell, that wall is
            # exterior.
            above_ell_ft2 = ELL_WIDTH_FT / 2 * (zone.height_ft - CEILING_HEIGHT_FT)
            zone = dataclasses.replace(
                zone, shared_wall_ft=zone.shared_wall_ft + ELL_WIDTH_FT / 2, wall_above_neighbor_ft2=above_ell_ft2
            )
        if name.startswith("South") and step >= 3:
            # Each floor has half of the south wall.
            floor_share = room_length_ft * zone.height_ft / zone.gross_wall_area_ft2 / 2
            walls = (
                birches.Wall(cellulose_wall, area_share=1 - 2 * floor_share),
                birches.Wall(birches.WallSection(WALL_FOAM_R, STUD_DEPTH_IN), area_share=floor_share),
                birches.Wall(birches.WallSection(ROCKWOOL_R, STUD_DEPTH_IN), area_share=floor_share),
            )
            zone = dataclasses.replace(zone, walls=walls)
        zones.append(zone)
    slab = birches.FoundationConstruction(birches.FoundationType.SLAB, 0.5, wall_r=SLAB_EDGE_R)
    door = birches.Opening(birches.OpeningType.DOOR, DOOR_WIDTH_FT, DOOR_HEIGHT_FT, side=birches.Side.SOUTH)
    # ASSUMED: the door is in the room next to the main house, and the windows are in the far room.
    for name, share, shared_wall_ft, openings in (
        ("Ell, near room", ELL_NEAR_SHARE, 2 * ELL_WIDTH_FT, (door,)),
        ("Ell, far room", 1 - ELL_NEAR_SHARE, ELL_WIDTH_FT, list_windows(south=2, west=1)),
    ):
        width_ft, length_ft = sorted((ELL_WIDTH_FT, share * ELL_LENGTH_FT))
        zones.append(
            birches.Zone(
                name,
                width_ft,
                length_ft,
                stories=1,
                foundation=slab,
                shared_wall_ft=shared_wall_ft,
                openings=openings,
                **shared,
            )
        )
    # Air leakage is a property of the whole house, so estimate it from the size of the whole house.
    floor_area_ft2 = sum(zone.floor_area_ft2 for zone in zones)
    air_changes = estimate_air_changes(
        YEAR_BUILT, floor_area_ft2, zones[0].height_ft, sum(zone.volume_ft3 for zone in zones)
    )
    return birches.Building(
        tuple(zones),
        year_built=YEAR_BUILT,
        air_changes_at_50_pa=round(air_changes, 1),
        sealed_leak_share=sealed_leak_share,
    )


def list_options() -> dict[str, tuple[float, birches.Building]]:
    """Lists the renovations to consider next.

    Returns:
        dict[str, tuple[float, birches.Building]]: Material cost in dollars and the house after the renovation, by
        renovation.
    """
    today = create_house()
    main_ft2 = MAIN_WIDTH_FT * MAIN_LENGTH_FT
    attic_ft2 = main_ft2 + ELL_WIDTH_FT * ELL_LENGTH_FT
    window_count = sum(item.count for zone in today.zones for item in zone.openings if item.kind.value == "window")
    names = {
        Insulation.MINERAL_WOOL_BATT: "mineral wool",
        Insulation.WOOD_FIBER_BATT: "wood fiber batts",
        Insulation.CELLULOSE_LOOSE: "cellulose",
        Insulation.WOOD_FIBER_LOOSE: "loose wood fiber",
    }
    options = {}
    for thickness_in in JOIST_BATTS_IN:
        cost = main_ft2 * thickness_in * PRICES_PER_FT2_IN[Insulation.MINERAL_WOOL_BATT]
        joist_r = compute_insulation_r(Insulation.MINERAL_WOOL_BATT, thickness_in)
        options[f'Basement ceiling, {thickness_in:g}" mineral wool'] = cost, create_house(joist_r=joist_r)
    for kind, name in names.items():
        thickness_in = ATTIC_BATT_IN if kind.value.endswith("batt") else ATTIC_LOOSE_IN
        cost = attic_ft2 * thickness_in * PRICES_PER_FT2_IN[kind]
        house = create_house(added_attic_r=compute_insulation_r(kind, thickness_in))
        options[f'Attic, add {thickness_in:g}" {name}'] = cost, house
    options["Attic air sealing"] = SEALING_COST, create_house(sealed_leak_share=ATTIC_SEALED_LEAK_SHARE)
    for name, each in (("Storm windows", STORM_WINDOW_COST), ("Low-e storm windows", LOW_E_STORM_WINDOW_COST)):
        options[name] = window_count * each, create_house_with_windows(WINDOWS[name])
    return options


def create_house_with_windows(glazing: Glazing) -> birches.Building:
    """Creates the house today with a different type of window, including the change in air leakage.

    Args:
        glazing (Glazing): Type of all the windows.

    Returns:
        birches.Building: The house.
    """
    stopped_share = (
        create_house().compute_window_leakage_share() - create_house(glazing=glazing).compute_window_leakage_share()
    )
    return create_house(glazing=glazing, sealed_leak_share=stopped_share)


def compare_windows() -> dict[str, tuple[float, float]]:
    """Computes the heat loss of the windows and the door for each type of window.

    Returns:
        dict[str, tuple[float, float]]: Heat loss by conduction and by air leakage at OUTDOOR_TEMP_F, both in Btu/h, by
        window type.
    """
    openings, air_leakage = PARTS.index("openings"), PARTS.index("air_leakage")
    # Compare with a house whose windows don't leak at all.
    tight = create_house(sealed_leak_share=create_house().compute_window_leakage_share())
    tight_btu_per_h = compute_losses(tight).sum(axis=0)[air_leakage]
    losses = {}
    for name, glazing in WINDOWS.items():
        by_part = compute_losses(create_house_with_windows(glazing)).sum(axis=0)
        losses[name] = float(by_part[openings]), float(by_part[air_leakage] - tight_btu_per_h)
    return losses


def compute_losses(house: birches.Building) -> np.ndarray:
    """Computes the steady heat loss of every zone at OUTDOOR_TEMP_F.

    Args:
        house (birches.Building): The house.

    Returns:
        np.ndarray: Heat loss in Btu/h, with one row per zone and one column for each of PARTS.
    """
    return np.array([compute_zone_loss(zone, house.compute_air_changes(zone), OUTDOOR_TEMP_F) for zone in house.zones])


def compute_yearly_cost(loss_btu_per_h: float) -> float:
    """Computes the yearly heating cost with the heat pumps.

    Args:
        loss_btu_per_h (float): Heat loss of the house at OUTDOOR_TEMP_F.

    Returns:
        float: Cost of electricity in dollars.
    """
    load = loss_btu_per_h * (BALANCE_TEMP_F - OUTDOOR_TEMPS_F) / (ROOM_TEMP_F - OUTDOOR_TEMP_F)
    result = HEAT_PUMPS.run_at_load(load, outdoor_temp_f=OUTDOOR_TEMPS_F)
    return float(HOURS @ (result.power_kw + result.unmet_load_btu_per_h / BTU_PER_KWH) * ELECTRICITY_PRICE)


def renovate_old_house() -> dict[str, np.ndarray]:
    """Computes the heat loss of the house after each past renovation.

    Returns:
        dict[str, np.ndarray]: Heat loss in Btu/h by renovation, with one row per zone and one column for each of PARTS.
    """
    return {name: compute_losses(create_house(step)) for step, name in enumerate(STEPS)}


def compare_options() -> dict[str, tuple[float, float, float]]:
    """Computes the savings of each renovation to consider next.

    Returns:
        dict[str, tuple[float, float, float]]: Reduction in heat loss at OUTDOOR_TEMP_F in Btu/h, savings in dollars a
        year, and material cost in dollars, by renovation.
    """
    today = compute_losses(create_house()).sum()
    savings = {}
    for name, (cost, changed) in list_options().items():
        loss = compute_losses(changed).sum()
        savings[name] = today - loss, compute_yearly_cost(today) - compute_yearly_cost(loss), cost
    return savings


def main() -> None:
    """Prints the four tables."""
    losses = renovate_old_house()
    print(f"Heat loss at {OUTDOOR_TEMP_F:.0f} F outdoors in Btu/h, and yearly heating cost")
    print()
    print(f"{'':<26}" + "".join(f"{PART_NAMES.get(part, part):>15}" for part in (*PARTS, "total")) + f"{'cost':>10}")
    for name, by_zone in losses.items():
        by_part = by_zone.sum(axis=0)
        cost = compute_yearly_cost(by_part.sum())
        print(
            f"{name:<26}" + "".join(f"{loss:15,.0f}" for loss in (*by_part.round(-2), by_part.sum().round(-2))), end=""
        )
        print(f"{f'${round(cost, -1):,.0f}':>10}")
    today = losses[STEPS[-1]]
    house = create_house()
    print()
    heat_mmbtu = (
        today.sum() * (BALANCE_TEMP_F - OUTDOOR_TEMPS_F) @ HOURS / (ROOM_TEMP_F - OUTDOOR_TEMP_F) / BTU_PER_MMBTU
    )
    print(f"Yearly heating load today: {heat_mmbtu:.0f} million Btu")
    print()
    print(f"{'Heat loss today':<26}{'Btu/h':>8}{'Btu/h per ft2':>16}")
    for zone, loss in zip(house.zones, today.sum(axis=1), strict=True):
        print(f"{zone.name:<26}{loss.round(-2):8,.0f}{loss / zone.floor_area_ft2:16.1f}")

    print()
    print("Heat loss of the windows and door in Btu/h")
    print()
    print(f"{'':<22}{'conduction':>14}{'air leakage':>13}{'total':>8}")
    for name, (conduction, leakage) in compare_windows().items():
        print(f"{name:<22}{round(conduction, -2):14,.0f}{round(leakage, -2):13,.0f}", end="")
        print(f"{round(conduction + leakage, -2):8,.0f}")
    print()
    print(f"{'Next renovation':<38}{'Btu/h saved':>12}{'saved/year':>12}{'materials':>11}{'payback':>10}")
    for name, (saved_btu_per_h, saved, cost) in compare_options().items():
        print(f"{name:<38}{round(saved_btu_per_h, -2):12,.0f}{f'${round(saved, -1):,.0f}':>12}", end="")
        print(f"{f'${round(cost, -1):,.0f}':>11}{f'{cost / saved:.0f} years':>10}")


if __name__ == "__main__":
    main()
