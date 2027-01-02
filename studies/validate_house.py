"""Tests the house model against measured heat loss and air leakage.

Running `python -m studies.validate_house` prints the results. It takes a few seconds. Errors are predicted less
measured, as a percentage of measured.

envelope_houses.csv has the heat loss of houses heated by metered electricity, and envelope_infiltration.csv has the air
exchange of ten homes. The mobile home in the first file is left out, because OCHRE has no assemblies like its thin
walls
and floor.
"""

import numpy as np
import pandas as pd

from birches.common.units import AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM
from birches.house import (
    AtticConstruction,
    Building,
    DoublePane,
    ExteriorStorm,
    FoundationConstruction,
    FoundationType,
    Opening,
    OpeningType,
    RatedWindow,
    SinglePane,
    Site,
    UnlistedWindows,
    Wall,
    WallSection,
    Zone,
    ZoneSimulation,
    compute_buildings_ua,
)
from birches.house.zone_simulation import HELD_ROOM_TEMP_F
from studies import load_table

_NBS_VOLUME_FT3 = 18_100.0
_NO_UNLISTED_WINDOWS = UnlistedWindows(window_share=0.0)


def _create_openings(window_ft2: float, window_u: float, door_ft2: float) -> tuple[Opening, ...]:
    """Describes windows and doors by their areas."""
    return (
        Opening(OpeningType.WINDOW, width_ft=window_ft2, height_ft=1.0, glazing=RatedWindow(window_u)),
        Opening(OpeningType.DOOR, width_ft=door_ft2, height_ft=1.0),
    )


def create_test_houses() -> dict[tuple[str, str], Building]:
    """Describes each measured house from its published construction, without air leakage.

    Returns:
        dict[tuple[str, str], Building]: The buildings by source and house.
    """
    houses = {}
    # A one-story house near Washington, partly over a crawlspace and partly over a basement.
    for stage, window_u, wall_r, attic_r, crawlspace_floor_r, basement_floor_r in (
        ("original", SinglePane().u_factor, 0, 10.8, 0, 0),
        ("storm windows", SinglePane(storm=ExteriorStorm()).u_factor, 0, 10.8, 0, 10.8),
        ("storm windows and insulation", SinglePane(storm=ExteriorStorm()).u_factor, 12.7, 31.6, 18.5, 10.8),
    ):
        # The picture windows had double panes.
        mean_u = (228 * window_u + 80 * DoublePane().u_factor) / 308
        zones = [
            Zone(
                name=kind.value, width_ft=26.6, length_ft=length_ft, stories=1, ceiling_height_ft=8.0,
                shared_wall_ft=26.6, walls=(Wall(WallSection(wall_r, 3.5)),), attic=AtticConstruction(attic_r),
                foundation=FoundationConstruction(kind, 1.0, depth_ft, 0, floor_r), glazing=RatedWindow(mean_u),
                openings=_create_openings(308 / 2, mean_u, 91.5 / 2), unlisted_windows=_NO_UNLISTED_WINDOWS,
            )
            for kind, length_ft, depth_ft, floor_r in (
                (FoundationType.VENTED_CRAWLSPACE, 36, 2.0, crawlspace_floor_r),
                (FoundationType.UNHEATED_BASEMENT, 41.2, 6.0, basement_floor_r),
            )
        ]  # fmt: skip
        houses["nbs", stage] = Building(tuple(zones), air_changes_at_50_pa=0.0)

    # Three manufactured houses side by side in Alabama.
    for name, wall_r, foam_r, window_u, attic_r, floor_r in (
        ("A", 11, 0, 0.47, 22, 14),
        ("B", 13, 0, 0.31, 33, 28),
        ("C", 13, 5, 0.30, 45, 28),
    ):
        zone = Zone(
            name=name, width_ft=27.33, length_ft=44, stories=1, ceiling_height_ft=7.9,
            walls=(Wall(WallSection(wall_r, 3.5, foam_r)),), attic=AtticConstruction(attic_r),
            foundation=FoundationConstruction(FoundationType.VENTED_CRAWLSPACE, 2.0, 0.5, 0, floor_r),
            glazing=RatedWindow(window_u), openings=_create_openings(118, window_u, 40),
            unlisted_windows=_NO_UNLISTED_WINDOWS,
        )  # fmt: skip
        houses["hud", name] = Building((zone,), air_changes_at_50_pa=0.0)
    return houses


def compare_houses() -> pd.DataFrame:
    """Compares the predicted and measured heat loss of whole houses.

    This tests the walls, ceilings, windows and floors. Where the measured heat loss includes air leakage, the measured
    air
    leakage is added to the prediction.

    Returns:
        pd.DataFrame: Heat loss in Btu/h per F and the error in percent, for each house.
    """
    results = load_table("envelope_houses.csv").set_index(["source", "house"])
    houses = create_test_houses()
    results = results.loc[list(houses)]
    predicted = np.array([compute_buildings_ua([house]).sum() for house in houses.values()])
    leakage_cfm = results["air_changes_per_hour"].fillna(0) * _NBS_VOLUME_FT3 / 60
    results["predicted_ua"] = predicted + AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM * leakage_cfm
    results["error_pct"] = 100 * (results["predicted_ua"] / results["measured_ua"] - 1)
    return results


def compare_air_leakage() -> pd.DataFrame:
    """Compares the predicted and measured air exchange of ten homes, given their blower door results.

    Returns:
        pd.DataFrame: Air changes per hour and the error in percent, for each home.
    """
    homes = load_table("envelope_infiltration.csv")
    predictions = []
    for home in homes.itertuples():
        stories = 2 if home.height_ft > 12 else 1
        ceiling_height_ft = (home.height_ft - (stories - 1)) / stories
        side_ft = np.sqrt(home.volume_ft3 / stories / ceiling_height_ft)
        zone = Zone(
            name="home", width_ft=side_ft, length_ft=side_ft, stories=stories, ceiling_height_ft=ceiling_height_ft,
            walls=(Wall(WallSection(11, 3.5)),), attic=AtticConstruction(30), glazing=DoublePane(),
            foundation=FoundationConstruction(FoundationType.UNHEATED_BASEMENT, 1.0, 6.0, 0, 0),
        )  # fmt: skip
        # Air leakage depends on the difference between indoor and outdoor temperature, so each test is run at 68 F
        # indoors with the same difference.
        outdoor_temp_f = HELD_ROOM_TEMP_F - (home.indoor_temp_f - home.outdoor_temp_f)
        site = Site.from_constant_weather(outdoor_temp_f, home.wind_mph, hour_count=30)
        simulation = ZoneSimulation(zone, 60 * home.cfm50 / zone.volume_ft3, site)
        for _ in range(24):
            simulation.run_hour()
        flow_cfm = simulation.compute_air_leakage() / (HELD_ROOM_TEMP_F - outdoor_temp_f)
        flow_cfm /= AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM
        predictions.append(60 * flow_cfm / zone.volume_ft3)
    homes["predicted_ach"] = predictions
    homes["error_pct"] = 100 * (homes["predicted_ach"] / homes["measured_ach"] - 1)
    return homes


def summarize(errors_pct: pd.Series) -> str:
    """Formats the mean absolute error and the mean error.

    Args:
        errors_pct (pd.Series): Errors in percent.

    Returns:
        str: The text.
    """
    return f"mean error {errors_pct.abs().mean():.0f}%, bias {errors_pct.mean():+.0f}%"


def main() -> None:
    """Prints both comparisons."""
    houses = compare_houses()
    print("Whole houses, Btu/h per F")
    print(houses[["measured_ua", "predicted_ua", "error_pct"]].round(0).astype(int).to_string())
    print(" ", summarize(houses["error_pct"]))
    homes = compare_air_leakage()
    print("\nAir changes per hour")
    print(homes[["site", "wind_mph", "measured_ach", "predicted_ach", "error_pct"]].round(2).to_string(index=False))
    print(" ", summarize(homes["error_pct"]))


if __name__ == "__main__":
    main()
