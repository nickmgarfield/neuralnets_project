"""Measures how well the duct and propane models predict tests in homes and laboratories.

Running `python -m model.validate_ducts` prints the results. It takes a few seconds. Errors are predicted less measured,
in percentage points.
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize

from model import calibrate, ducts
from model.combustion import NATURAL_GAS, PROPANE, Fuel, compute_dew_point, compute_flue_loss
from model.ducts import DuctLocation, DuctSystem
from model.propane import CondensingBoiler, PropaneFurnace
from model.validate_boiler import load_boiler_tests

# Conditions in the California homes. The source reports neither the insulation nor the temperatures of each house. R-4
# was the usual insulation there, and the work added R-6. Typical temperature rises are for gas or electric furnaces and
# for heat pumps or air conditioners. The attic was close to room temperature on average, as the average return loss of
# 2% implies.
_ORIGINAL_INSULATION_R = 4.0
_ADDED_INSULATION_R = 6.0
_FURNACE_RISE_K = 25.0
_HEAT_PUMP_RISE_K = 14.0
_ROOM_LESS_OUTDOOR_K = 2.0

# Average loss through supply duct walls in the same homes, which is the only one of their results used in the fit.
_AVERAGE_CONDUCTION_LOSS = 0.16

# A condensing boiler in a home in Ithaca, New York, read by a combustion analyzer with its water at 144 F
# (https://www.nlr.gov/docs/fy14osti/60200.pdf).
ITHACA_WATER_TEMP_F = 144.0
ITHACA_COMBUSTION_EFFICIENCY = 0.89


def load_duct_tests() -> pd.DataFrame:
    """Loads the tests of ducts in California homes. A missing airflow is taken from the other test of the house."""
    tests = pd.read_csv(calibrate.DATA_DIR / "duct_tests.csv", comment="#")
    tests["airflow_m3_per_h"] = tests.groupby("house")["airflow_m3_per_h"].ffill()
    return tests


def load_duct_home_efficiency() -> pd.DataFrame:
    """Loads the efficiency of duct systems in manufactured homes."""
    return pd.read_csv(calibrate.DATA_DIR / "duct_home_efficiency.csv", comment="#").set_index("site")


def load_duct_benchmarks() -> pd.DataFrame:
    """Loads the simulated delivery efficiency of basement ducts."""
    return pd.read_csv(calibrate.DATA_DIR / "duct_benchmarks.csv", comment="#")


def load_furnace_tests() -> pd.DataFrame:
    """Loads the tests of furnaces in homes and in the laboratory."""
    return pd.read_csv(calibrate.DATA_DIR / "furnace_tests.csv", comment="#").set_index("furnace")


def _create_ducts(row, insulation_r: float, location: DuctLocation, **resistances) -> DuctSystem:
    return DuctSystem(
        supply_area_m2=ducts.SUPPLY_AREA_PER_FLOOR_AREA * row.floor_area_m2,
        return_area_m2=ducts.RETURN_AREA_PER_FLOOR_AREA * row.floor_area_m2,
        supply_leakage=row.supply_leakage_pct / 100,
        return_leakage=row.return_leakage_pct / 100,
        insulation_r=insulation_r,
        location=location,
        **resistances,
    )


def predict_benchmarks(benchmarks: pd.DataFrame, **resistances) -> np.ndarray:
    """Predicts the delivery efficiency of each simulated case, as a fraction."""
    return np.array(
        [
            _create_ducts(row, row.insulation_r, DuctLocation.BASEMENT, **resistances)
            .run(row.heat_btu_per_h, row.airflow_m3_per_h, row.outdoor_temp_c)
            .delivery_efficiency
            for row in benchmarks.itertuples()
        ]
    )


def _run_duct_test(row, **resistances) -> ducts.DuctOperatingPoint:
    """Predicts one test in a California home from its leakage, airflow and floor area."""
    insulation_r = _ORIGINAL_INSULATION_R + (_ADDED_INSULATION_R if row.stage == "after" else 0.0)
    rise_k = _FURNACE_RISE_K if row.equipment.endswith("furnace") else _HEAT_PUMP_RISE_K
    heat_btu_per_h = rise_k * ducts.AIR_CAPACITY_BTU_PER_H_PER_K_PER_M3_PER_H * row.airflow_m3_per_h
    # Cooling losses mirror heating losses, so cooling is computed as heating.
    return _create_ducts(row, insulation_r, DuctLocation.ATTIC, **resistances).run(
        heat_btu_per_h, row.airflow_m3_per_h, outdoor_temp_c=20.0 - _ROOM_LESS_OUTDOOR_K
    )


def fit_duct_resistance(benchmarks: pd.DataFrame, tests: pd.DataFrame) -> dict[str, float]:
    """Fits the resistance of duct walls to the simulated cases and to the average conduction loss in homes."""

    def compute_errors(parameters):
        resistances = dict(zip(("bare_duct_r", "insulation_effectiveness"), parameters, strict=True))
        average_loss = np.mean([_run_duct_test(row, **resistances).conduction_loss for row in tests.itertuples()])
        benchmark_errors = predict_benchmarks(benchmarks, **resistances) - benchmarks["delivery_pct"] / 100
        return np.append(benchmark_errors, average_loss - _AVERAGE_CONDUCTION_LOSS)

    solution = optimize.least_squares(compute_errors, x0=(1.5, 0.4), bounds=((0.3, 0.02), (6.0, 1.5)))
    return dict(zip(("bare_duct_r", "insulation_effectiveness"), solution.x.tolist(), strict=True))


def evaluate_duct_tests(tests: pd.DataFrame) -> pd.DataFrame:
    """Predicts the delivery efficiency in each California home, in percent."""
    results = tests[["house", "stage", "delivery_pct"]].copy()
    results["predicted_pct"] = [100 * float(_run_duct_test(row).delivery_efficiency) for row in tests.itertuples()]
    results["error"] = results["predicted_pct"] - results["delivery_pct"]
    return results


def load_cold_homes() -> pd.DataFrame:
    """Loads the average results of ducts in homes tested in cold weather."""
    return pd.read_csv(calibrate.DATA_DIR / "duct_cold_homes.csv", comment="#").set_index("group")


def predict_cold_homes(homes: pd.DataFrame, supply_share: float = 0.5, pressure_share: float = 0.5) -> pd.DataFrame:
    """Predicts the average efficiency of ducts in cold weather. None of these results was used to set the model.

    Args:
        homes: Average conditions from load_cold_homes.
        supply_share: Fraction of the leakage that is in the supply ducts, which the source does not report.
        pressure_share: Average pressure at the leaks, as a fraction of the pressure at the furnace. Also not reported.

    Returns:
        Delivery and distribution efficiency, in percent.
    """
    m3_per_h_per_cfm = 1.699

    def compute_leakage(share, furnace_pressure_pa):
        leak_pressure_pa = pressure_share * furnace_pressure_pa
        # Flow through duct leaks varies with about the 0.65 power of pressure.
        return share * homes["outside_leakage_cfm50"] * (leak_pressure_pa / 50.0) ** 0.65

    supply_leak_cfm = compute_leakage(supply_share, homes["supply_pressure_pa"])
    return_leak_cfm = compute_leakage(1 - supply_share, homes["return_pressure_pa"])
    fan_flow_cfm = homes["register_flow_cfm"] + supply_leak_cfm
    predictions = {}
    for group, home in homes.iterrows():
        floor_area_m2 = home["floor_area_ft2"] * 0.0929
        system = DuctSystem(
            supply_area_m2=ducts.SUPPLY_AREA_PER_FLOOR_AREA * floor_area_m2,
            return_area_m2=ducts.RETURN_AREA_PER_FLOOR_AREA * floor_area_m2,
            supply_leakage=supply_leak_cfm[group] / fan_flow_cfm[group],
            return_leakage=return_leak_cfm[group] / fan_flow_cfm[group],
            insulation_r=home["insulation_r"],
            location=DuctLocation.CRAWLSPACE,
        )
        point = system.run(
            home["heat_btu_per_h"],
            fan_flow_cfm[group] * m3_per_h_per_cfm,
            calibrate.fahrenheit_to_celsius(home["outdoor_temp_f"]),
            calibrate.fahrenheit_to_celsius(home["room_temp_f"]),
        )
        predictions[group] = {
            "delivery_pct": 100 * float(point.delivery_efficiency),
            "system_pct": 100 * float(point.distribution_efficiency),
        }
    return pd.DataFrame(predictions).T


def evaluate_recovery(homes: pd.DataFrame) -> pd.DataFrame:
    """Predicts each home's system efficiency using the heat recovered in the others.

    Returns:
        The fraction recovered in each home, and the error of the prediction in percentage points.
    """
    results = pd.DataFrame(index=homes.index)
    results["recovered"] = (homes["system_pct"] - homes["delivery_pct"]) / (100 - homes["delivery_pct"])
    count = len(homes)
    others_average = (results["recovered"].sum() - results["recovered"]) / (count - 1)
    predicted_pct = homes["delivery_pct"] + others_average * (100 - homes["delivery_pct"])
    results["error"] = predicted_pct - homes["system_pct"]
    return results


def evaluate_furnaces(tests: pd.DataFrame) -> pd.DataFrame:
    """Predicts steady efficiency in homes from the temperature and oxygen of the flue gas, in percent."""
    results = tests[["type", "home_steady_pct"]].copy()
    flue_loss = compute_flue_loss(
        NATURAL_GAS, calibrate.fahrenheit_to_celsius(tests["flue_temp_f"]), tests["oxygen_pct"] / 100
    )
    results["predicted_pct"] = 100 * (1 - flue_loss)
    results["error"] = results["predicted_pct"] - results["home_steady_pct"]
    return results


def load_condensing_tests() -> pd.DataFrame:
    """Loads the tests of a condensing gas boiler with its burner on, at any firing rate and temperature."""
    tests = load_boiler_tests(representative_only=False)
    tests = tests[(tests["unit"] == "11") & (tests["mode"] == "steady")].copy()
    tests["efficiency"] = tests["heat_btu_per_h"] / tests["fuel_btu_per_h"]
    tests["water_temp_c"] = calibrate.fahrenheit_to_celsius(tests["boiler_temp_f"])
    return tests


def fit_condensing_boiler(tests: pd.DataFrame) -> CondensingBoiler:
    """Fits the flue temperature and jacket loss of a condensing boiler to steady tests."""

    def create_boiler(parameters):
        return CondensingBoiler(85_000, fuel=NATURAL_GAS, approach_k=parameters[0], jacket_loss=parameters[1])

    solution = optimize.least_squares(
        lambda parameters: (
            100 * (create_boiler(parameters).compute_steady_efficiency(tests["water_temp_c"]) - tests["efficiency"])
        ),
        x0=(2.0, 0.01),
        bounds=((-30.0, 0.0), (60.0, 0.1)),
    )
    return create_boiler(solution.x.tolist())


def predict_ithaca(boiler: CondensingBoiler) -> float:
    """Predicts the combustion efficiency of a condensing boiler that was not used in the fit."""
    water_temp_c = calibrate.fahrenheit_to_celsius(ITHACA_WATER_TEMP_F)
    return float(1 - compute_flue_loss(NATURAL_GAS, water_temp_c + boiler.approach_k, boiler.oxygen_fraction))


def compute_propane_advantage(flue_temp_f=(300.0, 350.0, 400.0), oxygen_fraction: float = 0.08) -> np.ndarray:
    """Computes how much more efficient propane is than natural gas at the same flue temperature, in points."""

    def loss(fuel: Fuel):
        return compute_flue_loss(fuel, calibrate.fahrenheit_to_celsius(np.asarray(flue_temp_f)), oxygen_fraction)

    return 100 * (loss(NATURAL_GAS) - loss(PROPANE))


def summarize_duct_types(floor_area_m2: float = 150.0, outdoor_temp_c: float = -4.0) -> pd.DataFrame:
    """Tabulates distribution efficiency by location and treatment, for a furnace of typical size."""
    furnace = PropaneFurnace(nominal_heat_btu_per_h=60_000, rated_efficiency=0.95)
    treatments = {"bare": (False, 0.0), "r4": (False, 4.0), "sealed": (True, 0.0), "sealed_r8": (True, 8.0)}
    return pd.DataFrame(
        {
            name: {
                location.name: float(
                    DuctSystem.from_house(floor_area_m2, location, is_sealed, insulation_r)
                    .run(furnace.nominal_heat_btu_per_h, furnace.airflow_m3_per_h, outdoor_temp_c)
                    .distribution_efficiency
                )
                for location in DuctLocation
            }
            for name, (is_sealed, insulation_r) in treatments.items()
        }
    )


def compute_low_airflow_losses(ducts_system: DuctSystem, flow_fractions, outdoor_temp_c: float = -4.0) -> np.ndarray:
    """Computes distribution efficiency for a heat pump that lowers its heat and airflow together."""
    flow_fractions = np.asarray(flow_fractions, dtype=float)
    return ducts_system.run(34_000 * flow_fractions, 1700.0 * flow_fractions, outdoor_temp_c).distribution_efficiency


def main() -> None:
    """Prints the results reported in docs/ducts-and-propane.md."""
    benchmarks, tests = load_duct_benchmarks(), load_duct_tests()
    print("Fitted resistances:", fit_duct_resistance(benchmarks, tests))
    benchmarks["predicted_pct"] = 100 * predict_benchmarks(benchmarks)
    print(benchmarks[["study", "insulation_r", "delivery_pct", "predicted_pct"]].round(1))

    results = evaluate_duct_tests(tests)
    print(f"\nHomes: mean error {results['error'].abs().mean():.1f}, bias {results['error'].mean():.1f}")
    print(f"Average of all homes instead: {(tests['delivery_pct'] - tests['delivery_pct'].mean()).abs().mean():.1f}")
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
    print(f"\nCondensing boiler: approach {boiler.approach_k:.1f} K, jacket loss {boiler.jacket_loss:.3f}")
    errors = 100 * (boiler.compute_steady_efficiency(condensing["water_temp_c"]) - condensing["efficiency"])
    print("Errors:", errors.round(1).tolist(), f"Ithaca {predict_ithaca(boiler):.3f}")
    for fuel, name in ((PROPANE, "propane"), (NATURAL_GAS, "gas")):
        water_temps_f = np.array([90, 100, 110, 120, 130, 140, 160])
        efficiency = dataclasses.replace(boiler, fuel=fuel).compute_steady_efficiency(
            calibrate.fahrenheit_to_celsius(water_temps_f)
        )
        print(name, "dew point F", round(float(compute_dew_point(fuel, 0.05)) * 1.8 + 32), end=" ")
        print(dict(zip(water_temps_f.tolist(), efficiency.round(3).tolist(), strict=True)))
    print("Propane less gas, points:", compute_propane_advantage().round(1))

    print("\nDistribution efficiency\n", summarize_duct_types().round(2))
    for is_sealed, insulation_r in ((False, 0.0), (True, 8.0)):
        system = DuctSystem.from_house(150.0, DuctLocation.BASEMENT, is_sealed, insulation_r)
        print("At 100, 70 and 40% airflow:", compute_low_airflow_losses(system, [1.0, 0.7, 0.4]).round(2))

    print("\nFuel in and heat out, 17,000 Btu/h load at 25 F")
    for efficiency in (0.80, 0.95):
        furnace = PropaneFurnace(60_000, efficiency)
        for label, system in (("no ducts", None), ("bare basement ducts", DuctSystem.from_house(150.0))):
            point = furnace.run_at_load(17_000, -4.0, system)
            print(f"{efficiency:.0%} {label}: {float(point.efficiency):.3f}, fan {float(point.power_kw) * 1000:.0f} W")
    for water_temp_f in (110.0, 130.0, 150.0):
        point = CondensingBoiler(85_000).run_at_load(17_000, calibrate.fahrenheit_to_celsius(water_temp_f))
        print(f"Boiler, water returning at {water_temp_f:.0f} F: {float(point.efficiency):.3f}")


if __name__ == "__main__":
    main()
