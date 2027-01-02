"""Measures how well the model predicts tests it was not calibrated to.

Running `python -m studies.validate_heat_pump` prints the results and saves the error in
each test to data/validation.csv. It takes about a minute. The errors are:

  uncalibrated_cop: Using the typical constants of the other units.
  three_point_cop: After calibrating to three standard rating tests.
  calibrated_cop: After calibrating to every test at other conditions.
  calibrated_heat, calibrated_power: The same, predicting from compressor speed.
  machine_learning_cop: A Gaussian process trained on the calibration tests.
  fitted_cop: After calibrating to every test, including the one predicted.

The typical constants are always recalculated without the unit being tested. All
errors are logarithms of predicted over measured values.
"""

import os

# One thread per process is faster, because the processes run in parallel. This
# must be set before importing NumPy.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import dataclasses
import itertools
import multiprocessing
import warnings

import numpy as np
import pandas as pd
from sklearn import gaussian_process
from sklearn.gaussian_process import kernels

from birches.common.units import celsius_to_fahrenheit
from birches.heat_pump import HeatPump
from studies import DATA_DIR, calibrate_heat_pump, load_table

RESULTS_PATH = DATA_DIR / "validation.csv"

# Names of standard rating tests. The number is the outdoor condition (1 is 47 F,
# 3 is 17 F and 4 is 5 F) and the suffix is the compressor speed.
_MAX_HEAT_47F_TESTS = ("H1N", "H12")
_MIN_HEAT_47F_TEST = "H11"
_MAX_HEAT_17F_TEST = "H32"
_MAX_HEAT_5F_TEST = "H4x"
_COLDER_MAX_HEAT_TESTS = ("H5x", "H6x")
_FROST_TESTS = ("H2v", "Estd", "Emarine")
_MARINE_FROST_TEST = "Emarine"

_ERROR_COLUMNS = (
    "fitted_cop",
    "calibrated_cop",
    "three_point_cop",
    "uncalibrated_cop",
    "machine_learning_cop",
    "calibrated_heat",
    "calibrated_power",
)


def evaluate_unit(unit: str) -> pd.DataFrame:
    """Predicts the tests of one unit in each of the ways listed above.

    Args:
        unit (str): Name of the unit.

    Returns:
        pd.DataFrame: The tests of the unit, with a column for each type of error.
    """
    all_tests = calibrate_heat_pump.load_lab_tests()
    is_this_unit = all_tests["unit"] == unit
    tests = all_tests[is_this_unit].copy()
    constants, log_spread, _ = calibrate_heat_pump.calibrate_population(all_tests[~is_this_unit])
    tests[list(_ERROR_COLUMNS)] = np.nan

    uncalibrated = calibrate_heat_pump.create_heat_pump(tests, constants)
    tests["uncalibrated_cop"] = calibrate_heat_pump.compute_cop_errors(uncalibrated, tests)
    fitted = calibrate_heat_pump.calibrate_unit(tests, constants, log_spread)
    tests["fitted_cop"] = calibrate_heat_pump.compute_cop_errors(fitted, tests)

    # Tests at the same conditions share a group and are left out together.
    for group in tests["group"].unique():
        is_left_out = tests["group"] == group
        training_tests, left_out_tests = tests[~is_left_out], tests[is_left_out]
        calibrated = calibrate_heat_pump.calibrate_unit(training_tests, constants, log_spread)
        tests.loc[is_left_out, "calibrated_cop"] = calibrate_heat_pump.compute_cop_errors(calibrated, left_out_tests)
        tests.loc[is_left_out, "machine_learning_cop"] = _compute_machine_learning_errors(
            training_tests, left_out_tests
        )
        if training_tests["speed_hz"].notna().any():
            heat_errors, power_errors = calibrate_heat_pump.compute_heat_and_power_errors(calibrated, left_out_tests)
            tests.loc[is_left_out, "calibrated_heat"] = heat_errors
            tests.loc[is_left_out, "calibrated_power"] = power_errors

    rating_tests = _select_rating_tests(tests)
    if len(rating_tests) == 3:
        rating_test_names = {*_MAX_HEAT_47F_TESTS, _MIN_HEAT_47F_TEST, _MAX_HEAT_17F_TEST}
        rating_groups = tests.loc[tests["test"].isin(rating_test_names), "group"]
        is_new = ~tests["group"].isin(rating_groups)
        calibrated = calibrate_heat_pump.calibrate_unit(rating_tests, constants, log_spread)
        tests.loc[is_new, "three_point_cop"] = calibrate_heat_pump.compute_cop_errors(calibrated, tests[is_new])
    return tests


def _select_rating_tests(tests: pd.DataFrame) -> pd.DataFrame:
    """Selects the tests a data sheet would give, without compressor speeds."""
    max_heat_47f = tests[tests["test"].isin(_MAX_HEAT_47F_TESTS)].nlargest(1, "heat_btu_per_h")
    min_heat_47f = tests[tests["test"] == _MIN_HEAT_47F_TEST].head(1)
    max_heat_17f = tests[tests["test"] == _MAX_HEAT_17F_TEST].head(1)
    return pd.concat([max_heat_17f, min_heat_47f, max_heat_47f]).assign(speed_hz=np.nan)


def _compute_machine_learning_errors(training_tests: pd.DataFrame, new_tests: pd.DataFrame) -> np.ndarray:
    """Predicts COP with a Gaussian process, as a comparison with no physics in it."""

    def get_features(tests):
        # Scaled so that a change of 1 matters about equally in each.
        return np.column_stack(
            [
                tests["outdoor_temp_f"] / 27,
                tests["indoor_temp_f"] / 9,
                2 * np.log(tests["heat_btu_per_h"] / tests["nominal_heat_btu_per_h"]),
                2.5 * np.log(tests["airflow_fraction"]),
            ]
        )

    signal = kernels.ConstantKernel(0.1, (1e-3, 3)) * kernels.RBF([2] * 4, (0.3, 30))
    noise = kernels.WhiteKernel(0.002, (2e-4, 0.05))
    log_cop = np.log(training_tests["cop"])
    with warnings.catch_warnings():
        # It warns when a length scale reaches its bound, which is harmless.
        warnings.simplefilter("ignore")
        regressor = gaussian_process.GaussianProcessRegressor(signal + noise)
        regressor.fit(get_features(training_tests), log_cop - log_cop.mean())
    predicted_log_cop = regressor.predict(get_features(new_tests)) + log_cop.mean()
    return predicted_log_cop - np.log(new_tests["cop"].to_numpy())


def evaluate_cold_max_heat(unit: str) -> pd.DataFrame:
    """Predicts maximum heat below 5 F from maximum heat at 5 F and above.

    Args:
        unit (str): Name of the unit.

    Returns:
        pd.DataFrame: One row per test below 5 F, with the error of the model and of two simpler methods. Empty if the
        unit was not tested at 5 F.
    """
    all_tests = calibrate_heat_pump.load_lab_tests()
    is_this_unit = all_tests["unit"] == unit
    tests = all_tests[is_this_unit]
    if not tests["test"].eq(_MAX_HEAT_5F_TEST).any():
        return pd.DataFrame()

    is_known = tests["test"].isin([*_MAX_HEAT_47F_TESTS, _MAX_HEAT_5F_TEST])
    max_heat_by_temp = tests[is_known].groupby("outdoor_temp_f")["heat_btu_per_h"].max().sort_index()
    known_temps_f = max_heat_by_temp.index.to_numpy()
    known_heats_btu_per_h = max_heat_by_temp.to_numpy()

    constants, _, _ = calibrate_heat_pump.calibrate_population(all_tests[~is_this_unit])
    heat_pump = dataclasses.replace(
        calibrate_heat_pump.create_heat_pump(tests, constants), has_frost_losses=False, shutoff_temp_f=-40.0
    ).calibrate_max_heat(outdoor_temp_f=known_temps_f, max_heat_btu_per_h=known_heats_btu_per_h, room_temp_f=70.0)

    rows = []
    for test in tests[tests["test"].isin(_COLDER_MAX_HEAT_TESTS)].itertuples():
        predictions_btu_per_h = {
            "model": float(heat_pump.compute_max_heat(test.outdoor_temp_f, room_temp_f=test.indoor_temp_f)),
            "constant": known_heats_btu_per_h[0],
            "straight_line": extrapolate_line(test.outdoor_temp_f, known_temps_f, known_heats_btu_per_h),
        }
        errors = {
            method: np.log(heat_btu_per_h / test.heat_btu_per_h)
            for method, heat_btu_per_h in predictions_btu_per_h.items()
        }
        rows.append({"unit": unit, "test": test.test, **errors})
    return pd.DataFrame(rows)


def extrapolate_line(x, known_x, known_y):
    """Extends the straight line through the first two known points.

    Args:
        x (float | np.ndarray): Where to evaluate the line.
        known_x (np.ndarray): Positions of the known points.
        known_y (np.ndarray): Values at the known points.

    Returns:
        float | np.ndarray: Values on the line.
    """
    slope = (known_y[1] - known_y[0]) / (known_x[1] - known_x[0])
    return known_y[0] + slope * (x - known_x[0])


def _load_marsik_measurements() -> pd.DataFrame:
    measurements = load_table("marsik_2023_fig4.csv")
    measurements["outdoor_temp_f"] = celsius_to_fahrenheit(measurements["outdoor_temp_c"])
    return measurements


def compute_marsik_errors() -> np.ndarray:
    """Computes COP errors of an uncalibrated heat pump on independent data.

    The data are for four unidentified units tested in Alaska (https://doi.org/10.3390/su15031880).

    Returns:
        np.ndarray: Logarithm of predicted over measured COP.
    """
    measurements = _load_marsik_measurements()
    # A nominal heat of 1 makes heat output equal to the load fraction.
    predicted_cop = HeatPump(1.0, system_type=None).compute_steady_cop(
        measurements["load_fraction"].to_numpy(), outdoor_temp_f=measurements["outdoor_temp_f"].to_numpy()
    )
    return np.log(predicted_cop / measurements["cop"].to_numpy())


def compute_marsik_equation_errors() -> np.ndarray:
    """Computes the errors of the equation Marsik et al. fitted to their data.

    Returns:
        np.ndarray: Logarithm of predicted over measured COP, for each measurement.
    """
    measurements = _load_marsik_measurements()
    outdoor_temp_c = measurements["outdoor_temp_c"]  # The published equation takes degrees Celsius.
    best_load_fraction = 0.0047 * outdoor_temp_c + 0.477
    predicted_cop = 4.34 + 0.0941 * outdoor_temp_c - 7.46 * (measurements["load_fraction"] - best_load_fraction) ** 2
    return np.log(predicted_cop / measurements["cop"]).to_numpy()


def compute_repeatability(tests: pd.DataFrame) -> dict[str, float]:
    """Estimates the measurement scatter from pairs of nearly identical tests.

    Args:
        tests (pd.DataFrame): Laboratory tests.

    Returns:
        dict[str, float]: The number of pairs, and the typical and RMS scatter of one test.
    """
    log_cop_differences = []
    for _, group_tests in tests.groupby("group"):
        for first, second in itertools.combinations(group_tests.itertuples(), 2):
            if (
                abs(first.outdoor_temp_f - second.outdoor_temp_f) <= 1.1
                and abs(first.indoor_temp_f - second.indoor_temp_f) <= 1.6
                and abs(np.log(first.heat_btu_per_h / second.heat_btu_per_h)) < 0.05
                and abs(np.log(first.airflow_fraction / second.airflow_fraction)) < 0.1
            ):
                log_cop_differences.append(np.log(first.cop / second.cop))
    differences = np.array(log_cop_differences)
    # A difference has the scatter of two tests, hence the square roots of 2. The
    # factor 1.4826 converts a median deviation to a standard deviation.
    return {
        "pairs": len(differences),
        "typical": 1.4826 * np.median(np.abs(differences)) / np.sqrt(2),
        "rms": np.sqrt(np.mean(differences**2) / 2),
    }


def compute_frost_factors() -> pd.DataFrame:
    """Compares frosting tests near freezing with frost-free predictions.

    Returns:
        pd.DataFrame: The frosting tests, with measured over predicted COP and heat.
    """
    heat_pumps = calibrate_heat_pump.calibrate_population(calibrate_heat_pump.load_lab_tests()).heat_pumps
    all_tests = calibrate_heat_pump.load_lab_tests(steady_only=False)
    frost_tests = all_tests[all_tests["test"].isin(_FROST_TESTS)]
    results = []
    for unit, tests in frost_tests.groupby("unit"):
        cop_errors = calibrate_heat_pump.compute_cop_errors(heat_pumps[unit], tests)
        heat_errors, _ = calibrate_heat_pump.compute_heat_and_power_errors(heat_pumps[unit], tests)
        results.append(tests.assign(cop_factor=np.exp(-cop_errors), heat_factor=np.exp(-heat_errors)))
    return pd.concat(results)


def summarize_errors(errors) -> dict[str, float]:
    """Computes statistics of the size of the errors, ignoring NaN.

    Args:
        errors (np.ndarray): The errors, as fractions.

    Returns:
        dict[str, float]: Number of tests, median, mean and root mean square, and the shares within 5 and 10%.
    """
    sizes = np.abs(np.asarray(errors, dtype=float))
    sizes = sizes[np.isfinite(sizes)]
    return {
        "tests": len(sizes),
        "median": np.median(sizes),
        "mean": sizes.mean(),
        "rms": np.sqrt((sizes**2).mean()),
        "within_5pct": (sizes < 0.05).mean(),
        "within_10pct": (sizes < 0.10).mean(),
    }


def format_error_table(errors_by_name: dict) -> str:
    """Formats the statistics of several sets of errors as a table.

    Args:
        errors_by_name (dict): Errors of each set.

    Returns:
        str: The table as text.
    """
    statistics = {name: summarize_errors(errors) for name, errors in errors_by_name.items()}
    return pd.DataFrame(statistics).T.round(3).to_string()


def _print_accuracy(results: pd.DataFrame) -> None:
    errors_by_name = {name: results[name] for name in _ERROR_COLUMNS}
    has_three_point_error = results["three_point_cop"].notna()
    errors_by_name["uncalibrated_cop, three-point tests"] = results.loc[has_three_point_error, "uncalibrated_cop"]
    errors_by_name["marsik, uncalibrated"] = compute_marsik_errors()
    errors_by_name["marsik, their equation"] = compute_marsik_equation_errors()
    print("Accuracy\n" + format_error_table(errors_by_name))

    print("\nCalibrated COP by unit")
    print(format_error_table({unit: tests["calibrated_cop"] for unit, tests in results.groupby("unit")}))
    print("\nCalibrated heat output by unit")
    tests_with_speed = results[results["calibrated_heat"].notna()]
    print(format_error_table({unit: tests["calibrated_heat"] for unit, tests in tests_with_speed.groupby("unit")}))


def _print_unit_differences(results: pd.DataFrame) -> None:
    uncalibrated = results["uncalibrated_cop"]
    unit_averages = results.groupby("unit")["uncalibrated_cop"].transform("mean")
    total = (uncalibrated**2).sum()
    removed_by_multiplier = 1 - ((uncalibrated - unit_averages) ** 2).sum() / total
    removed_by_fit = 1 - (results["fitted_cop"] ** 2).sum() / total
    print("\nSquared error of the uncalibrated model removed by")
    print(f"  one multiplier per unit: {removed_by_multiplier:.0%}")
    print(f"  calibrating each unit:   {removed_by_fit:.0%}")


def _print_frost_factors() -> None:
    frost_tests = compute_frost_factors()
    print("\nMeasured performance with frost, relative to a clean coil")
    statistics = ["count", "median", "min", "max"]
    print(frost_tests.groupby("test")[["cop_factor", "heat_factor"]].agg(statistics).round(3).to_string())
    is_standard = frost_tests["test"] != _MARINE_FROST_TEST
    print("Median without the marine test:")
    print(frost_tests.loc[is_standard, ["cop_factor", "heat_factor"]].median().round(3).to_string())


def main() -> None:
    """Runs the validation, then prints and saves the results."""
    units = sorted(calibrate_heat_pump.load_lab_tests()["unit"].unique())
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        pending_cold_results = pool.map_async(evaluate_cold_max_heat, units, chunksize=1)
        results = pd.concat(pool.map(evaluate_unit, units, chunksize=1))
        cold_results = pd.concat(pending_cold_results.get())
    results.to_csv(RESULTS_PATH, index=False, float_format="%.5g")

    _print_accuracy(results)
    _print_unit_differences(results)
    print("\nMaximum heat below 5 F")
    print(cold_results.round(3).to_string(index=False))
    print(format_error_table({method: cold_results[method] for method in ("model", "constant", "straight_line")}))
    print("\nScatter between repeated tests")
    for name, value in compute_repeatability(results).items():
        print(f"  {name}: {value:.3g}")
    _print_frost_factors()


if __name__ == "__main__":
    main()
