"""Fits the wood stove model to laboratory tests and compares it with tests it has not seen.

Running `python -m model.validate_stove` prints the constants in model/stove.py and the accuracy of the model. It takes
a few seconds. Errors are in percentage points of efficiency, unless stated otherwise.
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize

from model import calibrate, stove
from model.stove import StoveType, WoodStove

_SURFACE_COLUMNS = ["top_f", "left_f", "right_f"]

TYPE_BY_STOVE = {
    "conventional": StoveType.CONVENTIONAL,
    "noncatalytic_k": StoveType.NONCATALYTIC,
    "noncatalytic_l": StoveType.NONCATALYTIC,
    "noncatalytic_d": StoveType.NONCATALYTIC,
    "catalytic_a": StoveType.CATALYTIC,
    "catalytic_d": StoveType.CATALYTIC,
    "open_fireplace": StoveType.OPEN_FIREPLACE,
}


def load_stove_tests() -> pd.DataFrame:
    """Loads the laboratory tests, with moisture as a share of total weight and losses as fractions."""
    tests = pd.read_csv(calibrate.DATA_DIR / "stove_tests.csv", comment="#", dtype={"test": str})
    tests["note"] = tests["note"].fillna("")
    tests["type"] = tests["stove"].map(TYPE_BY_STOVE)
    tests["moisture"] = tests["moisture_dry_pct"] / (100 + tests["moisture_dry_pct"])
    for column in ("chemical_loss", "sensible_loss", "latent_loss", "efficiency"):
        tests[column] = tests[f"{column}_pct"] / 100
    return tests


def load_surface_tests() -> pd.DataFrame:
    """Loads the tests with surface temperatures, converted to degrees Celsius."""
    tests = pd.read_csv(calibrate.DATA_DIR / "stove_surface_tests.csv", comment="#")
    tests["moisture"] = tests["moisture_wet_pct"] / 100
    tests["flue_c"] = calibrate.fahrenheit_to_celsius(tests["flue_f"])
    tests["room_c"] = calibrate.fahrenheit_to_celsius(tests["room_f"])
    return tests


def infer_conductance(tests: pd.DataFrame) -> np.ndarray:
    """Infers the heat transfer from fire to room per degree, in Btu/h per K, from measured flue temperatures."""
    capacity_btu_per_h_per_k = stove.compute_flue_capacity(
        tests["burn_rate_kg_h"], tests["flue_flow_g_s"], tests["moisture"]
    )
    fuel_btu_per_h = tests["burn_rate_kg_h"] * stove.WOOD_HEATING_VALUE_BTU_PER_KG
    sensible_loss = capacity_btu_per_h_per_k * tests["flue_rise_c"] / fuel_btu_per_h
    sensible_heat = 1 - tests["chemical_loss"] - stove.compute_latent_loss(tests["moisture"])
    return (-np.log(sensible_loss / sensible_heat) * capacity_btu_per_h_per_k).to_numpy()


def fit_conductance(tests: pd.DataFrame) -> tuple[float, float, float]:
    """Fits the power law between conductance and flue gas flow.

    Returns:
        The coefficient, the exponent, and the standard deviation of the logarithmic error.
    """
    log_flow = np.log(tests["flue_flow_g_s"])
    log_conductance = np.log(infer_conductance(tests))
    exponent, log_coefficient = np.polyfit(log_flow, log_conductance, 1)
    errors = log_conductance - (log_coefficient + exponent * log_flow)
    return float(np.exp(log_coefficient)), float(exponent), float(errors.std())


def fit_stove(tests: pd.DataFrame) -> WoodStove:
    """Fits the constants of one stove type to its tests."""
    burn_rate = tests["burn_rate_kg_h"].to_numpy()
    airflow = np.column_stack([np.ones_like(burn_rate), burn_rate / 3.6])
    leak, gas_per_kg = optimize.nnls(airflow, tests["flue_flow_g_s"].to_numpy())[0]

    usable = tests[tests["note"] == ""]
    chemical_loss = usable["chemical_loss"].to_numpy()
    if tests["type"].iloc[0] in (StoveType.CATALYTIC, StoveType.OPEN_FIREPLACE):
        # Neither type shows a consistent trend with burn rate.
        return WoodStove(leak, gas_per_kg, float(chemical_loss.mean()), 0.0)
    smolder = np.exp(-usable["burn_rate_kg_h"].to_numpy() / stove.SMOLDER_BURN_RATE_KG_H)
    clean_loss, smolder_loss = optimize.nnls(np.column_stack([np.ones_like(smolder), smolder]), chemical_loss)[0]
    return WoodStove(leak, gas_per_kg, clean_loss, smolder_loss)


def predict_efficiency(model_stove: WoodStove, tests: pd.DataFrame) -> np.ndarray:
    """Predicts the efficiency of each test from its burn rate and moisture alone."""
    return np.array(
        [
            float(model_stove.run_at_burn_rate(rate, moisture).efficiency)
            for rate, moisture in zip(tests["burn_rate_kg_h"], tests["moisture"], strict=True)
        ]
    )


def evaluate_efficiency(tests: pd.DataFrame) -> pd.DataFrame:
    """Predicts efficiency for tests that were used in the fit and tests that were not.

    Returns:
        One row per test, with the error of the published constants ("fitted" for the California study, "new_study" for
        the DOE study) and the error when the test's own stove was left out ("new_stove", noncatalytic only).
    """
    results = tests.copy()
    results["predicted"] = np.nan
    results["left_out"] = np.nan
    for stove_type, rows in tests.groupby("type", sort=False):
        results.loc[rows.index, "predicted"] = predict_efficiency(WoodStove.from_type(stove_type), rows)
    pairs = (("noncatalytic_k", "noncatalytic_l"), ("noncatalytic_l", "noncatalytic_k"))
    for left_out, training in pairs:
        rows = tests[tests["stove"] == left_out]
        other = fit_stove(tests[tests["stove"] == training])
        results.loc[rows.index, "left_out"] = predict_efficiency(other, rows)
    results["error_points"] = 100 * (results["predicted"] - results["efficiency"])
    results["left_out_error_points"] = 100 * (results["left_out"] - results["efficiency"])
    return results


def evaluate_surface_tests(tests: pd.DataFrame) -> pd.DataFrame:
    """Compares predicted heat output with the temperature of the stove's surface.

    Returns:
        One row per test, with the predicted flue temperature and the surface area implied by the predicted heat.
    """
    results = tests.copy()
    noncatalytic = WoodStove.from_type(StoveType.NONCATALYTIC)
    points = [noncatalytic.run_at_burn_rate(row.burn_rate_kg_h, row.moisture, row.room_c) for row in tests.itertuples()]
    results["heat_btu_per_h"] = [float(point.heat_btu_per_h) for point in points]
    results["predicted_flue_c"] = [float(point.flue_temp_c) for point in points]
    faces_c = calibrate.fahrenheit_to_celsius(tests[_SURFACE_COLUMNS])
    results["surface_c"] = faces_c.mean(axis=1)
    fluxes = [stove.compute_surface_heat_flux(faces_c[face], tests["room_c"]) for face in _SURFACE_COLUMNS]
    results["flux_btu_per_h_per_m2"] = np.mean(fluxes, axis=0)
    results["area_m2"] = results["heat_btu_per_h"] / results["flux_btu_per_h_per_m2"]
    return results


def load_certification_tests() -> pd.DataFrame:
    """Loads the test runs of a stove's certification report, with efficiencies and moisture as fractions."""
    runs = pd.read_csv(calibrate.DATA_DIR / "stove_certification.csv", comment="#").set_index("run")
    runs["moisture"] = runs["moisture_wet_pct"] / 100
    runs["efficiency"] = runs["efficiency_pct"] / 100
    return runs


def load_certification_temps() -> pd.DataFrame:
    """Loads the surface temperatures during the certification runs."""
    return pd.read_csv(calibrate.DATA_DIR / "stove_certification_temps.csv", comment="#")


def create_certified_stove(runs: pd.DataFrame) -> WoodStove:
    """Creates the certified stove from its airflow and combustion efficiency."""
    return WoodStove.from_certification(
        runs["burn_rate_kg_h"], runs["air_fuel_ratio"], runs["combustion_efficiency_pct"] / 100
    )


def evaluate_certification(runs: pd.DataFrame) -> pd.DataFrame:
    """Predicts the certified efficiency of each run.

    Returns:
        The measured efficiency, and predictions from the stove's own airflow and combustion efficiency ("report") and
        from the constants of its type ("type"), in percent.
    """
    results = runs[["burn_rate_kg_h", "efficiency_pct"]].copy()
    results["report"] = 100 * predict_efficiency(create_certified_stove(runs), runs)
    results["type"] = 100 * predict_efficiency(WoodStove.from_type(StoveType.NONCATALYTIC), runs)
    return results


def evaluate_certified_surface(runs: pd.DataFrame, temps: pd.DataFrame) -> pd.DataFrame:
    """Compares surface temperature with heat output in the certification runs.

    Returns:
        One row per run. The area is the reported heat over the flux at the average surface temperature.
    """
    groups = temps.groupby("run")
    fluxes = stove.compute_surface_heat_flux(
        calibrate.fahrenheit_to_celsius(temps["surface_f"]), calibrate.fahrenheit_to_celsius(temps["room_f"])
    )
    results = groups[["griddle_f", "surface_f"]].mean()
    results["share_300_to_500_f"] = temps["griddle_f"].between(300, 500).groupby(temps["run"]).mean()
    results["heat_btu_per_h"] = runs["heat_btu_per_h"]
    results["area_m2"] = results["heat_btu_per_h"] / pd.Series(fluxes, index=temps.index).groupby(temps["run"]).mean()
    return results


def evaluate_homes(wood_moisture: float = 0.18) -> pd.DataFrame:
    """Compares measured efficiency in homes with the laboratory model at the same burn rate."""
    homes = pd.read_csv(calibrate.DATA_DIR / "stove_home_efficiency.csv", comment="#")
    homes["laboratory_pct"] = [
        100
        * sum(
            share * float(WoodStove.from_type(kind).run_at_burn_rate(row.burn_rate_kg_h, wood_moisture).efficiency)
            for kind, share in HOME_STOVE_SHARES[row.stove_type].items()
        )
        for row in homes.itertuples()
    ]
    homes["factor"] = homes["efficiency_pct"] / homes["laboratory_pct"]
    return homes


# Three of the five certified stoves were noncatalytic and two were catalytic.
HOME_STOVE_SHARES = {
    "conventional": {StoveType.CONVENTIONAL: 1.0},
    "certified": {StoveType.NONCATALYTIC: 0.6, StoveType.CATALYTIC: 0.4},
}


def _describe(errors) -> str:
    errors = np.asarray(errors, dtype=float)
    errors = errors[~np.isnan(errors)]
    return (
        f"n {len(errors):3d}   median |error| {np.median(np.abs(errors)):4.1f}"
        f"   mean |error| {np.abs(errors).mean():4.1f}   bias {errors.mean():+5.1f}"
        f"   within 5 points {np.mean(np.abs(errors) <= 5):4.0%}"
    )


def main() -> None:
    """Prints the constants and every comparison in docs/wood-stove-model.md."""
    tests = load_stove_tests()
    training = tests[tests["study"] == "arb"]
    coefficient, exponent, spread = fit_conductance(training)
    print(f"Conductance {coefficient:.3f} * flow ** {exponent:.3f} Btu/h per K, spread {spread:.0%}")
    for stove_name, rows in tests.groupby("stove"):
        predicted = stove.compute_conductance(rows["flue_flow_g_s"])
        ratio = np.exp(np.mean(np.log(infer_conductance(rows) / predicted)))
        print(f"  {stove_name:16s} measured / curve {ratio:.2f}")

    print("\nConstants by type")
    for stove_type, rows in training.groupby("type", sort=False):
        values = ", ".join(f"{value:.3f}" for value in dataclasses.astuple(fit_stove(rows)))
        print(f"  {stove_type.value:16s} {values}")

    results = evaluate_efficiency(tests)
    results = results[results["note"] == ""]
    print("\nErrors in efficiency")
    for (study, stove_name), rows in results.groupby(["study", "stove"]):
        print(f"  {study} {stove_name:16s} {_describe(rows['error_points'])}")
    in_training = results["study"] == "arb"
    constant = results[in_training].groupby("type", sort=False)["efficiency_pct"].mean()
    for study, rows in results.groupby("study"):
        print(f"  {study} model            {_describe(rows['error_points'])}")
        type_average = rows["type"].map(constant).astype(float)
        print(f"  {study} average of type  {_describe(type_average - rows['efficiency_pct'])}")
    print(f"  new stove            {_describe(results['left_out_error_points'])}")

    surface = evaluate_surface_tests(load_surface_tests())
    flue_errors = (surface["predicted_flue_c"] - surface["flue_c"]) * 1.8
    print(f"\nFlue temperature error, F: bias {flue_errors.mean():+.0f}, mean |error| {flue_errors.abs().mean():.0f}")
    print(
        surface[["burn_rate_kg_h", "surface_c", "flue_c", "predicted_flue_c", "heat_btu_per_h", "area_m2"]]
        .round(2)
        .to_string()
    )
    area_m2 = surface["area_m2"]
    print(f"Surface area: mean {area_m2.mean():.2f} m2, spread {area_m2.std() / area_m2.mean():.0%}")
    print("\nHomes")
    print(evaluate_homes().round(3).to_string(index=False))

    print("\nEfficiency by type and burn rate")
    burn_rates = np.array([0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    by_type = {kind.value: WoodStove.from_type(kind).run_at_burn_rate(burn_rates).efficiency for kind in StoveType}
    print(pd.DataFrame(by_type, index=burn_rates).round(3))
    noncatalytic = WoodStove.from_type(StoveType.NONCATALYTIC)
    by_moisture = {
        share: float(noncatalytic.run_at_burn_rate(1.5, share).efficiency) for share in (0.15, 0.2, 0.3, 0.4)
    }
    print("By moisture at 1.5 kg/h:", {share: round(value, 3) for share, value in by_moisture.items()})

    runs = load_certification_tests()
    print("\nCertified stove, efficiency in percent")
    print("  " + ", ".join(f"{value:.3f}" for value in dataclasses.astuple(create_certified_stove(runs))))
    print(evaluate_certification(runs).round(1))
    certified = create_certified_stove(runs).run_at_burn_rate(burn_rates)
    print("By burn rate:", dict(zip(burn_rates.tolist(), certified.efficiency.round(3).tolist(), strict=True)))
    print(evaluate_certified_surface(runs, load_certification_temps()).round(2))
    print("Weight per piece, lb:", (runs["load_lb"].sum() / runs["pieces"].sum()).round(2))


if __name__ == "__main__":
    main()
