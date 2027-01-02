"""Measures how well the duct and propane models predict tests in homes and laboratories.

Running `python -m studies.validate_ducts` prints the results. It takes a few seconds. Errors are predicted less
measured, in percentage points.
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize

from birches.boiler import CondensingBoiler
from birches.common.units import (
    AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM,
    CFM_PER_M3_PER_H,
    FT2_PER_M2,
    celsius_to_fahrenheit,
)
from birches.fuel import NATURAL_GAS, PROPANE, Fuel, compute_dew_point, compute_flue_loss
from birches.furnace import DuctLocation, DuctSystem, Furnace, ducts
from studies import load_table
from studies.validate_boiler import load_boiler_tests

# Conditions in the California homes. The source reports neither the insulation nor the temperatures of each house. R-4
# was the usual insulation there, and the work added R-6. Typical temperature rises are for gas or electric furnaces and
# for heat pumps or air conditioners. The attic was close to room temperature on average, as the average return loss of
# 2% implies.
_ORIGINAL_INSULATION_R = 4.0
_ADDED_INSULATION_R = 6.0
_FURNACE_RISE_F = 45.0
_HEAT_PUMP_RISE_F = 25.0
# Assumed wherever the source gives no room temperature.
_ROOM_TEMP_F = 68.0
_ROOM_LESS_OUTDOOR_F = 3.6

# Average loss through supply duct walls in the same homes, which is the only one of their results used in the fit.
_AVERAGE_CONDUCTION_LOSS = 0.16

# A condensing boiler in a home in Ithaca, New York, read by a combustion analyzer with its water at 144 F
# (https://www.nlr.gov/docs/fy14osti/60200.pdf).
ITHACA_WATER_TEMP_F = 144.0
ITHACA_COMBUSTION_EFFICIENCY = 0.89


def load_duct_tests() -> pd.DataFrame:
    """Loads the tests of ducts in California homes. A missing airflow is taken from the other test of the house.

    Returns:
        pd.DataFrame: One row for each house and stage of the work.
    """
    tests = load_table("duct_tests.csv")
    tests["airflow_cfm"] = tests.groupby("house")["airflow_m3_per_h"].ffill() * CFM_PER_M3_PER_H
    tests["floor_area_ft2"] = tests["floor_area_m2"] * FT2_PER_M2
    return tests


def load_duct_home_efficiency() -> pd.DataFrame:
    """Loads the efficiency of duct systems in manufactured homes.

    Returns:
        pd.DataFrame: One row for each home.
    """
    return load_table("duct_home_efficiency.csv").set_index("site")


def load_duct_benchmarks() -> pd.DataFrame:
    """Loads the simulated delivery efficiency of basement ducts.

    Returns:
        pd.DataFrame: One row for each simulated case.
    """
    benchmarks = load_table("duct_benchmarks.csv")
    benchmarks["floor_area_ft2"] = benchmarks["floor_area_m2"] * FT2_PER_M2
    benchmarks["airflow_cfm"] = benchmarks["airflow_m3_per_h"] * CFM_PER_M3_PER_H
    benchmarks["outdoor_temp_f"] = celsius_to_fahrenheit(benchmarks["outdoor_temp_c"])
    return benchmarks


def load_furnace_tests() -> pd.DataFrame:
    """Loads the tests of furnaces in homes and in the laboratory.

    Returns:
        pd.DataFrame: One row for each furnace.
    """
    return load_table("furnace_tests.csv").set_index("furnace")


def _create_ducts(row, insulation_r: float, location: DuctLocation, **resistances) -> DuctSystem:
    return DuctSystem(
        supply_area_ft2=ducts.SUPPLY_AREA_PER_FLOOR_AREA * row.floor_area_ft2,
        return_area_ft2=ducts.RETURN_AREA_PER_FLOOR_AREA * row.floor_area_ft2,
        supply_leakage=row.supply_leakage_pct / 100,
        return_leakage=row.return_leakage_pct / 100,
        insulation_r=insulation_r,
        location=location,
        **resistances,
    )


def predict_benchmarks(benchmarks: pd.DataFrame, **resistances) -> np.ndarray:
    """Predicts the delivery efficiency of each simulated case.

    Args:
        benchmarks (pd.DataFrame): The cases.
        **resistances (float): Attributes of DuctSystem to try, such as bare_duct_r.

    Returns:
        np.ndarray: Delivery efficiency as a fraction.
    """
    return np.array(
        [
            _create_ducts(row, row.insulation_r, DuctLocation.BASEMENT, **resistances)
            .run_at_heat(
                row.heat_btu_per_h,
                airflow_cfm=row.airflow_cfm,
                outdoor_temp_f=row.outdoor_temp_f,
                room_temp_f=_ROOM_TEMP_F,
            )
            .delivery_efficiency
            for row in benchmarks.itertuples()
        ]
    )


def _run_duct_test(row, **resistances) -> ducts.DuctOperatingPoint:
    """Predicts one test in a California home from its leakage, airflow and floor area."""
    insulation_r = _ORIGINAL_INSULATION_R + (_ADDED_INSULATION_R if row.stage == "after" else 0.0)
    rise_f = _FURNACE_RISE_F if row.equipment.endswith("furnace") else _HEAT_PUMP_RISE_F
    heat_btu_per_h = rise_f * AIR_CAPACITY_BTU_PER_H_PER_F_PER_CFM * row.airflow_cfm
    # Cooling losses mirror heating losses, so cooling is computed as heating.
    return _create_ducts(row, insulation_r, DuctLocation.ATTIC, **resistances).run_at_heat(
        heat_btu_per_h,
        airflow_cfm=row.airflow_cfm,
        outdoor_temp_f=_ROOM_TEMP_F - _ROOM_LESS_OUTDOOR_F,
        room_temp_f=_ROOM_TEMP_F,
    )


def fit_duct_resistance(benchmarks: pd.DataFrame, tests: pd.DataFrame) -> dict[str, float]:
    """Fits the R-value of duct walls to the simulated cases and to the average conduction loss in homes.

    Args:
        benchmarks (pd.DataFrame): The simulated cases.
        tests (pd.DataFrame): Tests of ducts in homes.

    Returns:
        dict[str, float]: The best bare_duct_r and insulation_effectiveness.
    """

    def compute_errors(parameters):
        resistances = dict(zip(("bare_duct_r", "insulation_effectiveness"), parameters, strict=True))
        average_loss = np.mean([_run_duct_test(row, **resistances).conduction_loss for row in tests.itertuples()])
        benchmark_errors = predict_benchmarks(benchmarks, **resistances) - benchmarks["delivery_pct"] / 100
        return np.append(benchmark_errors, average_loss - _AVERAGE_CONDUCTION_LOSS)

    solution = optimize.least_squares(compute_errors, x0=(1.5, 0.4), bounds=((0.3, 0.02), (6.0, 1.5)))
    return dict(zip(("bare_duct_r", "insulation_effectiveness"), solution.x.tolist(), strict=True))


def evaluate_duct_tests(tests: pd.DataFrame) -> pd.DataFrame:
    """Predicts the delivery efficiency in each California home.

    Args:
        tests (pd.DataFrame): Tests of ducts in homes.

    Returns:
        pd.DataFrame: Measured and predicted efficiency in percent, and the error in points.
    """
    results = tests[["house", "stage", "delivery_pct"]].copy()
    results["predicted_pct"] = [100 * float(_run_duct_test(row).delivery_efficiency) for row in tests.itertuples()]
    results["error"] = results["predicted_pct"] - results["delivery_pct"]
    return results


def load_cold_homes() -> pd.DataFrame:
    """Loads the average results of ducts in homes tested in cold weather.

    Returns:
        pd.DataFrame: Results by group of homes.
    """
    return load_table("duct_cold_homes.csv").set_index("group")


def predict_cold_homes(homes: pd.DataFrame, supply_share: float = 0.5, pressure_share: float = 0.5) -> pd.DataFrame:
    """Predicts the average efficiency of ducts in cold weather. These homes were not used in any fit.

    Args:
        homes (pd.DataFrame): Average conditions from load_cold_homes.
        supply_share (float): Fraction of the leakage that is in the supply ducts, which the source does not report.
        pressure_share (float): Average pressure at the leaks, as a fraction of the pressure at the furnace. Also not
            reported.

    Returns:
        pd.DataFrame: Delivery and distribution efficiency, in percent.
    """

    def compute_leakage(share, furnace_pressure_pa):
        leak_pressure_pa = pressure_share * furnace_pressure_pa
        # Flow through duct leaks varies with about the 0.65 power of pressure.
        return share * homes["outside_leakage_cfm50"] * (leak_pressure_pa / 50.0) ** 0.65

    supply_leak_cfm = compute_leakage(supply_share, homes["supply_pressure_pa"])
    return_leak_cfm = compute_leakage(1 - supply_share, homes["return_pressure_pa"])
    fan_flow_cfm = homes["register_flow_cfm"] + supply_leak_cfm
    predictions = {}
    for group, home in homes.iterrows():
        system = DuctSystem(
            supply_area_ft2=ducts.SUPPLY_AREA_PER_FLOOR_AREA * home["floor_area_ft2"],
            return_area_ft2=ducts.RETURN_AREA_PER_FLOOR_AREA * home["floor_area_ft2"],
            supply_leakage=supply_leak_cfm[group] / fan_flow_cfm[group],
            return_leakage=return_leak_cfm[group] / fan_flow_cfm[group],
            insulation_r=home["insulation_r"],
            location=DuctLocation.CRAWLSPACE,
        )
        point = system.run_at_heat(
            home["heat_btu_per_h"],
            airflow_cfm=fan_flow_cfm[group],
            outdoor_temp_f=home["outdoor_temp_f"],
            room_temp_f=home["room_temp_f"],
        )
        predictions[group] = {
            "delivery_pct": 100 * float(point.delivery_efficiency),
            "system_pct": 100 * float(point.distribution_efficiency),
        }
    return pd.DataFrame(predictions).T


def evaluate_recovery(homes: pd.DataFrame) -> pd.DataFrame:
    """Predicts each home's system efficiency using the heat recovered in the others.

    Args:
        homes (pd.DataFrame): Results of the manufactured homes.

    Returns:
        pd.DataFrame: The fraction recovered in each home, and the error of the prediction in percentage points.
    """
    results = pd.DataFrame(index=homes.index)
    results["recovered"] = (homes["system_pct"] - homes["delivery_pct"]) / (100 - homes["delivery_pct"])
    count = len(homes)
    others_average = (results["recovered"].sum() - results["recovered"]) / (count - 1)
    predicted_pct = homes["delivery_pct"] + others_average * (100 - homes["delivery_pct"])
    results["error"] = predicted_pct - homes["system_pct"]
    return results


def evaluate_furnaces(tests: pd.DataFrame) -> pd.DataFrame:
    """Predicts steady efficiency in homes from the temperature and oxygen of the flue gas.

    Args:
        tests (pd.DataFrame): Tests of furnaces.

    Returns:
        pd.DataFrame: Measured and predicted efficiency in percent, and the error in points.
    """
    results = tests[["type", "home_steady_pct"]].copy()
    flue_loss = compute_flue_loss(NATURAL_GAS, tests["flue_temp_f"], tests["oxygen_pct"] / 100)
    results["predicted_pct"] = 100 * (1 - flue_loss)
    results["error"] = results["predicted_pct"] - results["home_steady_pct"]
    return results


def load_condensing_tests() -> pd.DataFrame:
    """Loads the tests of a condensing gas boiler with its burner on, at any firing rate and temperature.

    Returns:
        pd.DataFrame: One row for each test.
    """
    tests = load_boiler_tests(representative_only=False)
    tests = tests[(tests["unit"] == "11") & (tests["mode"] == "steady")].copy()
    tests["efficiency"] = tests["heat_btu_per_h"] / tests["fuel_btu_per_h"]
    return tests


def fit_condensing_boiler(tests: pd.DataFrame) -> CondensingBoiler:
    """Fits the flue temperature and jacket loss of a condensing boiler to steady tests.

    Args:
        tests (pd.DataFrame): Steady tests of the boiler.

    Returns:
        CondensingBoiler: The fitted boiler.
    """

    def create_boiler(parameters):
        return CondensingBoiler(85_000, fuel=NATURAL_GAS, approach_f=parameters[0], jacket_loss=parameters[1])

    solution = optimize.least_squares(
        lambda parameters: (
            100 * (create_boiler(parameters).compute_steady_efficiency(tests["boiler_temp_f"]) - tests["efficiency"])
        ),
        x0=(4.0, 0.01),
        bounds=((-50.0, 0.0), (100.0, 0.1)),
    )
    return create_boiler(solution.x.tolist())


def predict_ithaca(boiler: CondensingBoiler) -> float:
    """Predicts the combustion efficiency of a condensing boiler that was not used in the fit.

    Args:
        boiler (CondensingBoiler): The fitted boiler.

    Returns:
        float: Combustion efficiency as a fraction.
    """
    return float(1 - compute_flue_loss(NATURAL_GAS, ITHACA_WATER_TEMP_F + boiler.approach_f, boiler.oxygen_fraction))


def compute_propane_advantage(flue_temp_f=(300.0, 350.0, 400.0), oxygen_fraction: float = 0.08) -> np.ndarray:
    """Computes how much more efficient propane is than natural gas at the same flue temperature.

    Args:
        flue_temp_f (float | np.ndarray): Temperature of the flue gas.
        oxygen_fraction (float): Oxygen in the dry flue gas, by volume.

    Returns:
        np.ndarray: Difference in percentage points.
    """

    def loss(fuel: Fuel):
        return compute_flue_loss(fuel, np.asarray(flue_temp_f), oxygen_fraction)

    return 100 * (loss(NATURAL_GAS) - loss(PROPANE))


def summarize_duct_types(floor_area_ft2: float = 1600.0, outdoor_temp_f: float = 25.0) -> pd.DataFrame:
    """Tabulates distribution efficiency by location and treatment, for a furnace of typical size.

    Args:
        floor_area_ft2 (float): Floor area of the house.
        outdoor_temp_f (float): Outdoor temperature.

    Returns:
        pd.DataFrame: Distribution efficiency as a fraction, with a row for each location and a column for each
        treatment.
    """
    furnace = Furnace(nominal_heat_btu_per_h=60_000, rated_efficiency=0.95)
    treatments = {"bare": (False, 0.0), "r4": (False, 4.0), "sealed": (True, 0.0), "sealed_r8": (True, 8.0)}
    return pd.DataFrame(
        {
            name: {
                location.name: float(
                    DuctSystem.from_house(floor_area_ft2, location, is_sealed, insulation_r)
                    .run_at_heat(
                        furnace.nominal_heat_btu_per_h,
                        airflow_cfm=furnace.airflow_cfm,
                        outdoor_temp_f=outdoor_temp_f,
                        room_temp_f=_ROOM_TEMP_F,
                    )
                    .distribution_efficiency
                )
                for location in DuctLocation
            }
            for name, (is_sealed, insulation_r) in treatments.items()
        }
    )


def compute_low_airflow_losses(ducts_system: DuctSystem, flow_fractions, outdoor_temp_f: float = 25.0) -> np.ndarray:
    """Computes the efficiency of ducts at part load, when a heat pump lowers its heat output and airflow together.

    Args:
        ducts_system (DuctSystem): The ducts.
        flow_fractions (float | np.ndarray): Heat and airflow as fractions of the full values.
        outdoor_temp_f (float): Outdoor temperature.

    Returns:
        np.ndarray: Distribution efficiency as a fraction.
    """
    flow_fractions = np.asarray(flow_fractions, dtype=float)
    return ducts_system.run_at_heat(
        34_000 * flow_fractions,
        airflow_cfm=1000.0 * flow_fractions,
        outdoor_temp_f=outdoor_temp_f,
        room_temp_f=_ROOM_TEMP_F,
    ).distribution_efficiency


def main() -> None:
    """Prints the results reported in docs/duct-propane-model.md."""
    benchmarks, tests = load_duct_benchmarks(), load_duct_tests()
    print("Fitted resistances:", fit_duct_resistance(benchmarks, tests))
    benchmarks["predicted_pct"] = 100 * predict_benchmarks(benchmarks)
    print(benchmarks[["study", "insulation_r", "delivery_pct", "predicted_pct"]].round(1))

    results = evaluate_duct_tests(tests)
    print(f"\nHomes: mean error {results['error'].abs().mean():.1f}, bias {results['error'].mean():.1f}")
    print(f"Average of all homes instead: {(tests['delivery_pct'] - tests['delivery_pct'].mean()).abs().mean():.1f}")
    for stage, rows in results.groupby("stage"):
        guess_error = (rows["delivery_pct"] - rows["delivery_pct"].mean()).abs().mean()
        print(
            f"  {stage}: mean error {rows['error'].abs().mean():.1f}, bias {rows['error'].mean():.1f}, "
            f"average of the {stage} homes instead {guess_error:.1f}"
        )
    by_stage = results.pivot(index="house", columns="stage", values=["delivery_pct", "predicted_pct"])
    gains = pd.DataFrame(
        {name: by_stage[name]["after"] - by_stage[name]["before"] for name in ("delivery_pct", "predicted_pct")}
    )
    print("Gain from sealing and insulating:", gains.mean().round(1).to_dict(), f"r {gains.corr().iloc[0, 1]:.2f}")

    recovery = evaluate_recovery(load_duct_home_efficiency())
    print(f"\nRecovered {recovery['recovered'].mean():.2f}, mean error {recovery['error'].abs().mean():.1f}")

    cold_homes = load_cold_homes()
    print("\nHomes in cold weather, measured\n", cold_homes[["delivery_pct", "system_pct"]])
    print("Predicted\n", predict_cold_homes(cold_homes).round(1))
    for supply_share, pressure_share in ((0.35, 0.35), (0.35, 0.7), (0.65, 0.35), (0.65, 0.7)):
        predicted = predict_cold_homes(cold_homes, supply_share, pressure_share).loc["all"]
        print(f"Supply share {supply_share}, pressure share {pressure_share}:", predicted.round(1).to_dict())

    furnaces = load_furnace_tests()
    print("\nFurnaces\n", evaluate_furnaces(furnaces).round(1))
    print("Lab less home:", (furnaces["lab_steady_pct"] - furnaces["home_steady_pct"]).mean().round(1))
    print("Lab less as installed:", (furnaces["lab_steady_pct"] - furnaces["lab_as_installed_pct"]).mean().round(1))
    print("Lab annual less label:", (furnaces["lab_annual_pct"] - furnaces["label_pct"]).mean().round(1))

    condensing = load_condensing_tests()
    boiler = fit_condensing_boiler(condensing)
    print(f"\nCondensing boiler: approach {boiler.approach_f:.1f} F, jacket loss {boiler.jacket_loss:.3f}")
    errors = 100 * (boiler.compute_steady_efficiency(condensing["boiler_temp_f"]) - condensing["efficiency"])
    print("Errors:", errors.round(1).tolist(), f"Ithaca {predict_ithaca(boiler):.3f}")
    for fuel, name in ((PROPANE, "propane"), (NATURAL_GAS, "gas")):
        water_temps_f = np.array([90, 100, 110, 120, 130, 140, 160])
        efficiency = dataclasses.replace(boiler, fuel=fuel).compute_steady_efficiency(water_temps_f)
        print(name, "dew point F", round(float(compute_dew_point(fuel, 0.05))), end=" ")
        print(dict(zip(water_temps_f.tolist(), efficiency.round(3).tolist(), strict=True)))
    print("Propane less gas, points:", compute_propane_advantage().round(1))

    print("\nDistribution efficiency\n", summarize_duct_types().round(2))
    for is_sealed, insulation_r in ((False, 0.0), (True, 8.0)):
        system = DuctSystem.from_house(1600.0, DuctLocation.BASEMENT, is_sealed, insulation_r)
        print("At 100, 70 and 40% airflow:", compute_low_airflow_losses(system, [1.0, 0.7, 0.4]).round(2))

    print("\nFuel in and heat out, 17,000 Btu/h load at 25 F")
    for efficiency in (0.80, 0.95):
        for label, system in (("no ducts", None), ("bare basement ducts", DuctSystem.from_house(1600.0))):
            point = Furnace(60_000, efficiency, ducts=system).run_at_load(
                17_000, outdoor_temp_f=25.0, room_temp_f=_ROOM_TEMP_F
            )
            fan_w = float(point.power_kw) * 1000
            print(f"{efficiency:.0%} {label}: {float(point.fuel_efficiency):.3f}, fan {fan_w:.0f} W")
    for water_temp_f in (110.0, 130.0, 150.0):
        point = CondensingBoiler(85_000, return_water_temp_f=water_temp_f).run_at_load(17_000)
        print(f"Boiler, water returning at {water_temp_f:.0f} F: {float(point.fuel_efficiency):.3f}")


if __name__ == "__main__":
    main()
