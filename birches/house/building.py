"""Describes a house: its dimensions, walls, windows, attic and foundation.

A Building is made of zones, such as a main house and an ell. Each Zone has its own dimensions and construction:

    Building
      Zone
        Wall, each with a WallSection
        AtticConstruction
        FoundationConstruction
        Opening, for each window and door
        UnlistedWindows

Typical usage example:

  known = Building.from_toml("building.toml")
  print(known.list_unknowns())
  building = known.fill_with_typical()
  losses = compute_zone_loss(building.zones[0], building.compute_air_changes(building.zones[0]))

You don't need to know everything about a house. Leave out what you don't know and it stays None. list_unknowns() shows
what is missing, and fill_with_typical() fills it in with typical values for an old house.

Lengths are in feet. R-values are in ft2 F h/Btu, the units printed on insulation in the US.
"""

import dataclasses
import enum
import math
import pathlib
import tomllib
from collections.abc import Callable

import tomli_w

from birches.common import records
from birches.common.checks import check_finite, check_not_negative, check_positive, check_share, get_known
from birches.common.units import M2_PER_FT2, M_PER_FT
from birches.house.air_leakage import compute_blower_door_flow
from birches.house.windows import DoublePane, Glazing

# Thickness of the floor between two stories. Its edge also loses heat.
_FLOOR_THICKNESS_FT = 1.0

# Allowed range for year_built, to catch typing errors.
_EARLIEST_YEAR, _LATEST_YEAR = 1600, 2100

# Regression of the logarithm of normalized leakage in 134,000 homes (LBNL-5967E, https://doi.org/10.2172/1163524), for
# a cold and humid climate. The age effects apply to houses built since the given year.
_AGE_LEAKAGE_EFFECTS = ((2000, -1.058), (1990, -0.915), (1980, -0.654), (1970, -0.452), (1960, -0.433), (0, -0.250))
_AREA_LEAKAGE_EFFECT_PER_M2 = -0.00208
_HEIGHT_LEAKAGE_EFFECT_PER_M = 0.0638
# Normalized leakage is 1,000 times the leakage area divided by the floor area, times the height relative to one story
# raised to this power.
_NORMALIZED_STORY_M = 2.5
_NORMALIZED_HEIGHT_EXPONENT = 0.3


class Side(enum.Enum):
    """Sides of a zone, in the order of the edges of a box: lowest x, lowest y, highest x, highest y."""

    WEST = "west"
    SOUTH = "south"
    EAST = "east"
    NORTH = "north"


class OpeningType(enum.Enum):
    """Windows and doors."""

    WINDOW = "window"
    DOOR = "door"


class FoundationType(enum.Enum):
    """Types of foundation."""

    HEATED_BASEMENT = "heated_basement"
    UNHEATED_BASEMENT = "unheated_basement"
    VENTED_CRAWLSPACE = "vented_crawlspace"
    SEALED_CRAWLSPACE = "sealed_crawlspace"
    SLAB = "slab"


def _check_glazing(glazing: Glazing | None) -> None:
    if not isinstance(glazing, Glazing | None):
        raise ValueError(f"glazing must be a window such as DoublePane() or RatedWindow(0.3), but is {glazing!r}.")


@dataclasses.dataclass(frozen=True)
class WallSection:
    """What a wood-frame wall is made of: studs, cavity insulation and foam board.

    The heat loss also includes the siding, sheathing and drywall. You don't need to list them.

    Attributes:
        cavity_r: R-value of the insulation between the studs, as printed on the package. 0 for an empty cavity.
        stud_depth_in: Depth of the studs: 3.5 for a 2x4, 5.5 for a 2x6.
        foam_board_r: R-value of continuous foam board over the studs. 0 if there is none.

    Example:
        >>> WallSection(cavity_r=13, stud_depth_in=3.5)
        WallSection(cavity_r=13, stud_depth_in=3.5, foam_board_r=0.0)
    """

    cavity_r: float | None = None
    stud_depth_in: float | None = None
    foam_board_r: float = 0.0

    def __post_init__(self) -> None:
        check_not_negative(cavity_r=self.cavity_r, foam_board_r=self.foam_board_r)
        check_positive(stud_depth_in=self.stud_depth_in)


@dataclasses.dataclass(frozen=True)
class Wall:
    """An exterior wall of a zone.

    One Wall covers the whole zone by default. If some walls are built differently from others, list each one with its
    share of the area.

    Attributes:
        section: What the wall is made of.
        area_share: Fraction of the zone's exterior wall area that this wall covers. The fractions of all walls in a
            zone must add up to 1.

    Example:
        >>> old, new = WallSection(cavity_r=0, stud_depth_in=3.5), WallSection(cavity_r=13, stud_depth_in=3.5)
        >>> walls = (Wall(old, area_share=0.75), Wall(new, area_share=0.25))
    """

    section: WallSection = WallSection()
    area_share: float = 1.0

    def __post_init__(self) -> None:
        check_share(area_share=self.area_share)
        check_positive(area_share=self.area_share)


@dataclasses.dataclass(frozen=True)
class AtticConstruction:
    """The ceiling below a vented attic.

    Attributes:
        insulation_r: R-value of the attic insulation.
    """

    insulation_r: float | None = None

    def __post_init__(self) -> None:
        check_not_negative(insulation_r=self.insulation_r)


@dataclasses.dataclass(frozen=True)
class FoundationConstruction:
    """The foundation: a basement, crawlspace or slab.

    Attributes:
        kind: Type of foundation.
        floor_height_ft: Height of the first floor above the ground. The exposed foundation wall and the rim joist both
            lose heat here.
        depth_ft: Depth of the basement or crawlspace below the ground.
        wall_r: R-value of the insulation on the foundation wall.
        above_ground_wall_r: R-value above the ground, if it differs from wall_r.
        floor_insulation_r: R-value of the insulation under the first floor.
    """

    kind: FoundationType | None = None
    floor_height_ft: float | None = None
    depth_ft: float | None = None
    wall_r: float | None = None
    floor_insulation_r: float | None = None
    above_ground_wall_r: float | None = None

    def __post_init__(self) -> None:
        check_not_negative(
            floor_height_ft=self.floor_height_ft,
            depth_ft=self.depth_ft,
            wall_r=self.wall_r,
            above_ground_wall_r=self.above_ground_wall_r,
            floor_insulation_r=self.floor_insulation_r,
        )


@dataclasses.dataclass(frozen=True)
class Opening:
    """A window or door, or several identical ones.

    Attributes:
        kind: Window or door.
        width_ft: Width of one.
        height_ft: Height of one.
        count: Number of identical windows or doors.
        glazing: Window type, such as DoublePane(). None uses the glazing of the zone.
        side: Side of the zone it is on, if known.
        along_ft: Position of its center along the wall, if known.
        bottom_ft: Height of its lower edge above the ground, if known.
    """

    kind: OpeningType
    width_ft: float
    height_ft: float
    count: int = 1
    glazing: Glazing | None = None
    side: Side | None = None
    along_ft: records.Signed | None = None
    bottom_ft: float | None = None

    def __post_init__(self) -> None:
        if not (self.width_ft > 0 and self.height_ft > 0):
            raise ValueError("Windows and doors need a width and a height.")
        check_positive(width_ft=self.width_ft, height_ft=self.height_ft, count=self.count)
        check_finite(along_ft=self.along_ft)
        check_not_negative(bottom_ft=self.bottom_ft)
        _check_glazing(self.glazing)

    @property
    def area_ft2(self) -> float:
        """Total area of all the identical windows or doors."""
        return self.count * self.width_ft * self.height_ft


@dataclasses.dataclass(frozen=True)
class UnlistedWindows:
    """An estimate of the window area that is not listed in Zone.openings.

    Attributes:
        wall_share: Fraction of the exterior wall area whose windows and doors are not listed. 0 if they all are.
        window_share: Window area as a fraction of that wall area.
    """

    wall_share: float = 0.0
    window_share: float | None = None

    def __post_init__(self) -> None:
        check_share(wall_share=self.wall_share, window_share=self.window_share)

    @property
    def share_of_walls(self) -> float:
        """Area of the unlisted windows as a fraction of the whole exterior wall area.

        Raises:
            ValueError: window_share is unknown.
        """
        if not self.wall_share:
            return 0.0
        if self.window_share is None:
            raise ValueError("The unlisted windows need a window_share.")
        return self.wall_share * self.window_share


@dataclasses.dataclass(frozen=True)
class Zone:
    """A part of a house with its own dimensions and construction, such as the main house or an ell.

    Attributes:
        name: Name, such as "main house".
        width_ft: Shorter exterior dimension.
        length_ft: Longer exterior dimension.
        stories: Number of heated stories. Use 1.5 if the upper rooms are under a sloped roof.
        ceiling_height_ft: Ceiling height.
        shared_wall_ft: Length of wall shared with another heated zone.
        wall_above_neighbor_ft2: Area of the shared wall that is exposed above a lower neighbor.
        walls: Exterior walls.
        attic: Attic insulation.
        foundation: Foundation.
        openings: Windows and doors.
        glazing: Type of all windows that don't have a glazing of their own, such as SinglePane().
        seen_sides: Sides whose windows and doors are all listed in openings.
        unlisted_windows: Estimate of the window area missing from openings.
        metered_ua_btu_per_h_per_f: Heat loss coefficient (UA) derived from energy bills, if known. Use it to check the
            heat loss computed from the other attributes, which don't affect it.
    """

    name: str
    width_ft: float | None = None
    length_ft: float | None = None
    stories: float | None = None
    ceiling_height_ft: float | None = None
    shared_wall_ft: float = 0.0
    wall_above_neighbor_ft2: float = 0.0
    walls: tuple[Wall, ...] = (Wall(),)
    attic: AtticConstruction = AtticConstruction()
    foundation: FoundationConstruction = FoundationConstruction()
    openings: tuple[Opening, ...] = ()
    glazing: Glazing | None = None
    seen_sides: tuple[Side, ...] = ()
    unlisted_windows: UnlistedWindows = UnlistedWindows()
    metered_ua_btu_per_h_per_f: float | None = None

    def __post_init__(self) -> None:
        check_positive(
            width_ft=self.width_ft,
            length_ft=self.length_ft,
            stories=self.stories,
            ceiling_height_ft=self.ceiling_height_ft,
            metered_ua_btu_per_h_per_f=self.metered_ua_btu_per_h_per_f,
        )
        check_not_negative(shared_wall_ft=self.shared_wall_ft, wall_above_neighbor_ft2=self.wall_above_neighbor_ft2)
        total_share = sum(wall.area_share for wall in self.walls)
        if not math.isclose(total_share, 1, abs_tol=1e-6):
            raise ValueError(f"The area_share of the walls must add up to 1, but adds up to {total_share:g}.")
        if None not in (self.width_ft, self.length_ft) and self.exposed_perimeter_ft < 0:
            raise ValueError("shared_wall_ft is longer than all walls of the zone together.")
        _check_glazing(self.glazing)

    @property
    def footprint_ft2(self) -> float:
        """Footprint."""
        width_ft, length_ft = self._get_known("footprint_ft2", "width_ft", "length_ft")
        return width_ft * length_ft

    @property
    def floor_area_ft2(self) -> float:
        """Heated floor area of all stories."""
        stories, width_ft, length_ft = self._get_known("floor_area_ft2", "stories", "width_ft", "length_ft")
        return stories * (width_ft * length_ft)

    @property
    def volume_ft3(self) -> float:
        """Heated volume."""
        *_, ceiling_height_ft = self._get_known("volume_ft3", "stories", "width_ft", "length_ft", "ceiling_height_ft")
        return self.floor_area_ft2 * ceiling_height_ft

    @property
    def height_ft(self) -> float:
        """Height from the lowest floor to the highest ceiling."""
        stories, ceiling_height_ft = self._get_known("height_ft", "stories", "ceiling_height_ft")
        return stories * (ceiling_height_ft + _FLOOR_THICKNESS_FT) - _FLOOR_THICKNESS_FT

    @property
    def exposed_perimeter_ft(self) -> float:
        """Length of the exterior walls, without walls shared with another zone."""
        width_ft, length_ft = self._get_known("exposed_perimeter_ft", "width_ft", "length_ft")
        return 2 * (width_ft + length_ft) - self.shared_wall_ft

    @property
    def gross_wall_area_ft2(self) -> float:
        """Exterior wall area, including windows and doors."""
        self._get_known("gross_wall_area_ft2", "stories", "width_ft", "length_ft", "ceiling_height_ft")
        return self.exposed_perimeter_ft * self.height_ft + self.wall_above_neighbor_ft2

    @property
    def heated_openings(self) -> tuple[Opening, ...]:
        """Windows and doors of the heated stories. Attic windows are left out, because the attic is unheated.

        Raises:
            ValueError: An opening has a bottom_ft, but foundation.floor_height_ft is unknown.
        """
        if all(item.bottom_ft is None for item in self.openings):
            return self.openings
        if self.foundation.floor_height_ft is None:
            raise ValueError(f"The windows of the {self.name} need its foundation.floor_height_ft.")
        top_ft = self.foundation.floor_height_ft + self.height_ft
        return tuple(item for item in self.openings if item.bottom_ft is None or item.bottom_ft < top_ft)

    def list_unknowns(self) -> list[str]:
        """Lists the unknown attributes that are needed to compute the heat loss.

        Only attributes that matter for this zone are listed. A slab foundation has no depth, for example.

        Returns:
            list[str]: Path of each attribute, such as "attic.insulation_r". Empty if nothing is missing.
        """
        unneeded = {"metered_ua_btu_per_h_per_f", "foundation.above_ground_wall_r"}
        if self.foundation.kind is FoundationType.SLAB:
            unneeded |= {"foundation.depth_ft", "foundation.floor_insulation_r"}
            if all(item.bottom_ft is None for item in self.openings):
                unneeded.add("foundation.floor_height_ft")
        has_unlisted_windows = self.unlisted_windows.wall_share > 0 and self.unlisted_windows.window_share != 0
        if not has_unlisted_windows:
            unneeded.add("unlisted_windows.window_share")
            if all(item.glazing is not None for item in self.openings if item.kind is OpeningType.WINDOW):
                unneeded.add("glazing")
        wall_unknowns = [
            f"walls[{i}].{path}" for i, wall in enumerate(self.walls) for path in records.find_unknowns(wall)
        ]
        return wall_unknowns + [path for path in records.find_unknowns(self) if path not in unneeded]

    def _get_known(self, quantity: str, *names: str) -> tuple[float, ...]:
        """Returns the given attributes, or raises ValueError if any of them is unknown."""
        if unknowns := [name for name in names if getattr(self, name) is None]:
            raise ValueError(f"The {quantity} of the {self.name} needs {' and '.join(unknowns)}, which is unknown.")
        return tuple(getattr(self, name) for name in names)


# ASSUMED: an old house in Maine with some improvements.
TYPICAL_YEAR_BUILT = 1900
TYPICAL_ZONE = Zone(
    name="typical",
    width_ft=26,
    length_ft=32,
    stories=2,
    ceiling_height_ft=7.5,
    walls=(Wall(WallSection(cavity_r=11, stud_depth_in=3.5)),),
    attic=AtticConstruction(insulation_r=30),
    foundation=FoundationConstruction(FoundationType.UNHEATED_BASEMENT, 1.5, 5.5, wall_r=0, floor_insulation_r=0),
    glazing=DoublePane(),
    unlisted_windows=UnlistedWindows(window_share=0.12),
)


@dataclasses.dataclass(frozen=True)
class Building:
    """A house, made of one or more zones.

    Attributes:
        zones: Parts of the house. Each needs a different name.
        year_built: Year of construction. Used to estimate the air leakage if there is no blower door test.
        air_changes_at_50_pa: Blower door result (ACH50), in air changes per hour at 50 Pa.
        sealed_leak_share: Fraction of the air leakage removed by air sealing since then. Set this to estimate what air
            sealing would save.

    Example:
        >>> house = Zone("house", width_ft=28, length_ft=32, stories=2, ceiling_height_ft=8)
        >>> building = Building((house,), year_built=1930)
        >>> building.list_unknowns()[0]
        'house: walls[0].section.cavity_r'
        >>> round(building.compute_air_changes(house))
        12
    """

    zones: tuple[Zone, ...]
    year_built: int | None = None
    air_changes_at_50_pa: float | None = None
    sealed_leak_share: float = 0.0

    def __post_init__(self) -> None:
        if len({zone.name for zone in self.zones}) < len(self.zones):
            raise ValueError("Each zone needs a name of its own.")
        if self.year_built is not None and not _EARLIEST_YEAR <= self.year_built <= _LATEST_YEAR:
            raise ValueError(f"year_built must be between {_EARLIEST_YEAR} and {_LATEST_YEAR}, not {self.year_built}.")
        check_not_negative(air_changes_at_50_pa=self.air_changes_at_50_pa)
        check_share(sealed_leak_share=self.sealed_leak_share)

    @classmethod
    def from_dict(cls, values: dict) -> "Building":
        """Creates a building from nested dictionaries, as read from TOML or JSON.

        Args:
            values (dict): Attributes of the building. Leave out the ones you don't know.

        Returns:
            Building: The building.

        Raises:
            ValueError: An attribute has an unknown name, is missing, or has an invalid value. The message names it.
        """
        return records.from_dict(cls, values, "building")

    @classmethod
    def from_toml(cls, path: pathlib.Path | str) -> "Building":
        """Loads a building from the [building] table of a TOML file. The file may contain other tables too.

        Args:
            path (pathlib.Path | str): Path of the file.

        Returns:
            Building: The building.

        Raises:
            ValueError: The file has no [building] table, or an attribute in it is wrong.
        """
        with open(path, "rb") as file:
            values = tomllib.load(file)
        if "building" not in values:
            raise ValueError(f'{path} has no table named "building".')
        return cls.from_dict(values["building"])

    def to_dict(self) -> dict:
        """Converts the building to nested dictionaries, leaving out attributes that are unknown or at their default.

        Returns:
            dict: Attributes by name, ready for JSON or TOML.
        """
        return records.to_dict(self)

    def to_toml(self) -> str:
        """Converts the building to TOML text that from_toml() can load.

        Returns:
            str: The TOML text, with numbers at full precision.
        """
        return tomli_w.dumps({"building": self.to_dict()})

    @property
    def metered_ua_btu_per_h_per_f(self) -> float | None:
        """Heat loss coefficient (UA) of the whole house derived from energy bills. None if any zone lacks it."""
        values = [zone.metered_ua_btu_per_h_per_f for zone in self.zones]
        known = [value for value in values if value is not None]
        return sum(known) if known and len(known) == len(values) else None

    def fill_unknowns(self, guess: "Building") -> "Building":
        """Fills in the unknown attributes from another building with the same zones.

        Args:
            guess (Building): The building to take the values from.

        Returns:
            Building: The filled copy. Known attributes are unchanged.

        Raises:
            ValueError: The buildings have different numbers of zones.
        """
        if len(guess.zones) != len(self.zones):
            raise ValueError(f"The house has {len(self.zones)} zones, but the guess has {len(guess.zones)}.")
        zones = tuple(_fill_zone(mine, theirs) for mine, theirs in zip(self.zones, guess.zones, strict=True))
        return dataclasses.replace(records.fill_unknowns(self, guess), zones=zones)

    def fill_with_typical(self) -> "Building":
        """Fills in the unknown attributes with typical values for an old house in Maine.

        Windows are only added if you ask for them. If you haven't listed any windows, set
        unlisted_windows=UnlistedWindows(wall_share=1) on the zone to get a typical window area.

        Returns:
            Building: The filled copy, ready to simulate. Known attributes are unchanged.

        Example:
            >>> house = Zone("house", width_ft=28, length_ft=32, unlisted_windows=UnlistedWindows(wall_share=1))
            >>> building = Building((house,)).fill_with_typical()
            >>> building.zones[0].length_ft, building.zones[0].attic.insulation_r, building.year_built
            (32, 30, 1900)
        """
        year_built = TYPICAL_YEAR_BUILT if self.air_changes_at_50_pa is None else None
        (typical_wall,) = TYPICAL_ZONE.walls
        zones = tuple(
            dataclasses.replace(
                TYPICAL_ZONE,
                name=zone.name,
                walls=tuple(dataclasses.replace(wall, section=typical_wall.section) for wall in zone.walls),
            )
            for zone in self.zones
        )
        return self.fill_unknowns(Building(zones, year_built=year_built))

    def list_unknowns(self) -> list[str]:
        """Lists the unknown attributes that are needed to compute the heat loss, such as "ell: attic.insulation_r".

        Returns:
            list[str]: One entry per missing attribute. Empty if nothing is missing.
        """
        unknowns = [f"{zone.name}: {path}" for zone in self.zones for path in zone.list_unknowns()]
        if self.year_built is None and self.air_changes_at_50_pa is None:
            unknowns.append("air_changes_at_50_pa or year_built")
        return unknowns

    def replace_zones(self, change: Callable[[Zone], Zone]) -> "Building":
        """Applies a function to every zone.

        Args:
            change (Callable[[Zone], Zone]): Function that takes a zone and returns the new one.

        Returns:
            Building: A copy with the new zones.
        """
        return dataclasses.replace(self, zones=tuple(change(zone) for zone in self.zones))

    def compute_air_changes(self, zone: Zone) -> float:
        """Computes the air leakage of a zone as a blower door test would report it (ACH50).

        Uses air_changes_at_50_pa if it is known, and otherwise estimates the leakage from the age and size of the
        house.

        Args:
            zone (Zone): One of the zones.

        Returns:
            float: Air changes per hour at 50 Pa, after subtracting sealed_leak_share.

        Raises:
            ValueError: Both air_changes_at_50_pa and year_built are unknown.
        """
        air_changes = self.air_changes_at_50_pa
        if air_changes is None:
            if self.year_built is None:
                raise ValueError("The air leakage needs air_changes_at_50_pa or year_built.")
            air_changes = estimate_air_changes(self.year_built, zone.floor_area_ft2, zone.height_ft, zone.volume_ft3)
        return air_changes * (1 - self.sealed_leak_share)

    def compute_window_leakage_share(self) -> float:
        """Computes the fraction of the house's air leakage that comes through its windows.

        To estimate what new windows or storm windows save, compute this fraction before and after, and use the
        difference as the sealed_leak_share of the improved house.

        Returns:
            float: Fraction of the airflow at 50 Pa, from 0 to 1, before any sealed_leak_share is subtracted.

        Raises:
            ValueError: A window has no glazing or no known air leakage, some windows are unlisted, or the windows alone
                would leak more than the whole house.

        Example:
            >>> from birches.house import SinglePane
        >>> window = Opening(OpeningType.WINDOW, width_ft=3, height_ft=5, count=16)
            >>> house = Zone("house", 28, 32, stories=2, ceiling_height_ft=8, openings=(window,), glazing=SinglePane())
            >>> round(Building((house,), air_changes_at_50_pa=10).compute_window_leakage_share(), 2)
            0.27
        """
        window_cfm = house_cfm = 0.0
        unsealed = dataclasses.replace(self, sealed_leak_share=0.0)
        for zone in self.zones:
            if zone.unlisted_windows.wall_share and zone.unlisted_windows.window_share != 0:
                raise ValueError(f"The window leakage of the {zone.name} needs all its windows listed in openings.")
            house_cfm += unsealed.compute_air_changes(zone) * zone.volume_ft3 / 60
            for item in zone.heated_openings:
                if item.kind is OpeningType.WINDOW:
                    glazing = get_known(item.glazing or zone.glazing, f"The glazing of a window of the {zone.name}")
                    window_cfm += item.count * glazing.compute_air_leakage(item.width_ft, item.height_ft)
        if window_cfm > house_cfm:
            raise ValueError(
                f"The windows would leak {window_cfm:.0f} cfm at 50 Pa, more than the {house_cfm:.0f} cfm of the whole "
                "house. Check air_changes_at_50_pa and the window types."
            )
        return window_cfm / house_cfm


def _fill_zone(zone: Zone, guess: Zone) -> Zone:
    """Fills in the unknown attributes of a zone and its walls from another zone."""
    if len(zone.walls) != len(guess.walls):
        raise ValueError(f"The {zone.name} has {len(zone.walls)} walls, but the guess has {len(guess.walls)}.")
    walls = tuple(records.fill_unknowns(mine, theirs) for mine, theirs in zip(zone.walls, guess.walls, strict=True))
    return dataclasses.replace(records.fill_unknowns(zone, guess), walls=walls)


def estimate_air_changes(year_built: int, floor_area_ft2: float, height_ft: float, volume_ft3: float) -> float:
    """Estimates the air leakage (ACH50) of a house in a cold, humid climate from its age and size.

    Get a blower door test if you can. Two thirds of similar houses fall between 0.64 and 1.56 times this estimate,
    which comes from a regression over 134,000 homes (LBNL-5967E, https://doi.org/10.2172/1163524).

    Args:
        year_built (int): Year of construction.
        floor_area_ft2 (float): Heated floor area.
        height_ft (float): Height from the lowest floor to the highest ceiling.
        volume_ft3 (float): Heated volume.

    Returns:
        float: Air changes per hour at 50 Pa.
    """
    age_effect = next(effect for start, effect in _AGE_LEAKAGE_EFFECTS if year_built >= start)
    height_m, area_m2 = height_ft * M_PER_FT, floor_area_ft2 * M2_PER_FT2
    normalized_leakage = math.exp(
        age_effect + _AREA_LEAKAGE_EFFECT_PER_M2 * area_m2 + _HEIGHT_LEAKAGE_EFFECT_PER_M * height_m
    )
    leak_m2 = normalized_leakage * area_m2 / 1000 / (height_m / _NORMALIZED_STORY_M) ** _NORMALIZED_HEIGHT_EXPONENT
    leak_in2 = leak_m2 / M2_PER_FT2 * 144
    return 60 * compute_blower_door_flow(leak_in2) / volume_ft3
