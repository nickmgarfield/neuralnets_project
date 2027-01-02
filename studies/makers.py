"""Tests whether knowing the brand of a heat pump improves predictions.

Usage: python -m studies.makers path/to/neep.xlsx

This uses heat output and power declared by manufacturers for about 850 products,
from the cold-climate heat pump list of March 2018 published by Northeast Energy
Efficiency Partnerships (NEEP). The file is not redistributed here:
https://neep.org/sites/default/files/ColdClimateAir-SourceHeatPumpSpecificationProductListing-Updated3.28.18.xlsx

NEEP warns that some values, especially at 5 F, are engineering data and not
standard tests. They are used here to compare products, not to judge the accuracy
of the model.
"""

import os

# One thread per process is faster, because the processes run in parallel. This
# must be set before importing NumPy.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import multiprocessing
import re
import sys
from typing import NamedTuple

import numpy as np
import openpyxl
import pandas as pd

from birches.common.units import BTU_PER_KWH
from birches.heat_pump import HeatPump, HeatPumpConstants
from birches.heat_pump.heat_pump import GENERIC_CONSTANTS, GENERIC_LOG_SPREAD
from studies import calibrate_heat_pump
from studies.validate_heat_pump import extrapolate_line, format_error_table

_INDOOR_TEMP_F = 70.0


class RatingPoint(NamedTuple):
    """A condition at which every product is rated, and its spreadsheet columns."""

    outdoor_temp_f: float
    output: str
    heat_column: int
    power_column: int


_RATING_POINTS = (
    RatingPoint(47, "min", heat_column=16, power_column=19),
    RatingPoint(47, "rated", heat_column=17, power_column=20),
    RatingPoint(47, "max", heat_column=18, power_column=21),
    RatingPoint(17, "min", heat_column=26, power_column=29),
    RatingPoint(17, "rated", heat_column=27, power_column=30),
    RatingPoint(17, "max", heat_column=28, power_column=31),
    RatingPoint(5, "min", heat_column=36, power_column=39),
    RatingPoint(5, "max", heat_column=38, power_column=41),
)
_RATING_TEMPS_F = np.array([point.outdoor_temp_f for point in _RATING_POINTS])

# Positions in _RATING_POINTS.
_MIN_47F, _MAX_47F, _MIN_17F, _MAX_17F, _MIN_5F, _MAX_5F = 0, 2, 3, 5, 6, 7
_DATA_SHEET_POINTS = [_MIN_47F, _MAX_47F, _MAX_17F]

# Other spreadsheet columns.
_FIRST_DATA_ROW = 8
_MANUFACTURER_COLUMN = 0
_BRAND_COLUMN = 1
_OUTDOOR_MODEL_COLUMN = 5
_CONFIGURATION_COLUMN = 12
_COLDEST_TEMP_COLUMN = 53
_COLDEST_HEAT_COLUMN = 56

# Text to look for in the manufacturer and brand. The first match wins. Midea
# builds units sold under other names, including some of Carrier's.
_MAKER_BY_KEYWORD = {
    "midea": "Midea",
    "mitsubishi": "Mitsubishi",
    "fujitsu": "Fujitsu",
    "daikin": "Daikin",
    "amana": "Daikin",
    "lg elec": "LG",
    "gree": "Gree",
    "samsung": "Samsung",
    "panasonic": "Panasonic",
    "haier": "Haier",
    "trane": "Trane",
    "american standard": "Trane",
    "lennox": "Lennox",
    "bryant": "Carrier",
    "carrier": "Carrier",
    "payne": "Carrier",
    "international comfort": "Carrier",
}

# A brand needs this many other units before its typical constants are used.
_MIN_SIBLINGS = 3
# Weight of the typical unit of the type when averaging a brand, counted in units.
_TYPE_WEIGHT = 2
_POPULATION_PASSES = 2
_BOOTSTRAP_SAMPLES = 2000


class Product(NamedTuple):
    """Declared performance of one outdoor unit, in the order of _RATING_POINTS."""

    maker: str
    unit_type: str
    outdoor_model: str
    heat_btu_per_h: np.ndarray
    cop: np.ndarray
    coldest_temp_f: float
    coldest_heat_btu_per_h: float


class CalibrationTask(NamedTuple):
    """Arguments for calibrating one product in a worker process."""

    product: Product
    prior_constants: HeatPumpConstants
    prior_log_spread: np.ndarray


def load_products(path: str) -> list[Product]:
    """Loads the NEEP list and keeps one entry per distinct outdoor unit.

    Args:
        path (str): Path of the spreadsheet.

    Returns:
        list[Product]: Products with plausible ratings, sorted by maker.
    """
    sheet = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    all_products = [
        _parse_product(row)
        for row in sheet.iter_rows(min_row=_FIRST_DATA_ROW, values_only=True)
        if row[_MANUFACTURER_COLUMN] and row[_OUTDOOR_MODEL_COLUMN]
    ]
    plausible = [product for product in all_products if _is_plausible(product)]
    products = _remove_duplicate_ratings(_select_typical_pairings(plausible))
    print(f"{len(all_products)} products, {len(all_products) - len(plausible)} dropped as implausible")
    print(f"{len(products)} distinct outdoor units")
    return products


def _parse_product(row: tuple) -> Product:
    name = f"{row[_MANUFACTURER_COLUMN]} {row[_BRAND_COLUMN] or ''}".lower()
    maker = next((maker for keyword, maker in _MAKER_BY_KEYWORD.items() if keyword in name), "Other")
    heat_btu_per_h = np.array([_parse_number(row[point.heat_column]) for point in _RATING_POINTS])
    power_kw = np.array([_parse_number(row[point.power_column]) for point in _RATING_POINTS])
    return Product(
        maker=maker,
        unit_type="ducted" if "central" in str(row[_CONFIGURATION_COLUMN]).lower() else "ductless",
        outdoor_model=re.sub(r"[^A-Z0-9]", "", str(row[_OUTDOOR_MODEL_COLUMN]).upper()),
        heat_btu_per_h=heat_btu_per_h,
        cop=heat_btu_per_h / (power_kw * BTU_PER_KWH),
        coldest_temp_f=_parse_number(row[_COLDEST_TEMP_COLUMN]),
        coldest_heat_btu_per_h=_parse_number(row[_COLDEST_HEAT_COLUMN]),
    )


def _parse_number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _is_plausible(product: Product) -> bool:
    """Checks for impossible COPs, and heat outputs in the wrong order."""
    heat_btu_per_h, cop = product.heat_btu_per_h, product.cop
    rounding = 1.001
    return bool(
        np.all((cop > 0.9) & (cop < 9))
        and heat_btu_per_h[_MIN_47F] <= rounding * heat_btu_per_h[_MAX_47F]
        and heat_btu_per_h[_MIN_17F] <= rounding * heat_btu_per_h[_MAX_17F]
        and heat_btu_per_h[_MIN_5F] <= rounding * heat_btu_per_h[_MAX_5F]
        and heat_btu_per_h[_MAX_5F] <= 1.1 * heat_btu_per_h[_MAX_47F]
    )


def _select_typical_pairings(products: list[Product]) -> list[Product]:
    """Keeps the most typical indoor unit for each outdoor unit."""
    pairings_by_unit = {}
    for product in products:
        pairings_by_unit.setdefault((product.maker, product.outdoor_model), []).append(product)

    typical_products = []
    for pairings in pairings_by_unit.values():
        log_cops = np.log([product.cop for product in pairings])
        distances = np.abs(log_cops - np.median(log_cops, axis=0)).sum(axis=1)
        typical_products.append(pairings[distances.argmin()])
    return typical_products


def _remove_duplicate_ratings(products: list[Product]) -> list[Product]:
    """Keeps one of each set of identical ratings, which are rebadged units."""
    product_by_rating = {}
    for product in sorted(products, key=lambda product: product.maker):
        rating = (*product.heat_btu_per_h.round(1), *product.cop.round(1))
        product_by_rating.setdefault(rating, product)
    return list(product_by_rating.values())


def _create_heat_pump(product: Product, constants: HeatPumpConstants = GENERIC_CONSTANTS) -> HeatPump:
    return HeatPump(
        nominal_heat_btu_per_h=product.heat_btu_per_h[_MAX_47F],
        system_type=None,
        min_heat_fraction=0.01,
        constants=constants,
        shutoff_temp_f=-76.0,
        has_frost_losses=False,
    )


def _compute_cop_errors(product: Product, constants: HeatPumpConstants) -> np.ndarray:
    """Returns the logarithm of predicted over declared COP at each point."""
    heat_pump = _create_heat_pump(product, constants)
    predicted_cop = heat_pump.compute_steady_cop(
        product.heat_btu_per_h, outdoor_temp_f=_RATING_TEMPS_F, room_temp_f=_INDOOR_TEMP_F
    )
    return np.log(predicted_cop / product.cop)


def _calibrate(task: CalibrationTask, points) -> HeatPumpConstants:
    product = task.product
    heat_pump = _create_heat_pump(product).calibrate_to_tests(
        outdoor_temp_f=_RATING_TEMPS_F[points],
        heat_btu_per_h=product.heat_btu_per_h[points],
        cop=product.cop[points],
        room_temp_f=_INDOOR_TEMP_F,
        prior_constants=task.prior_constants,
        prior_log_spread=task.prior_log_spread,
    )
    return heat_pump.constants


def _fit_log_constants(task: CalibrationTask) -> np.ndarray:
    """Calibrates a product to all of its ratings."""
    return np.log(_calibrate(task, slice(None)))


def _compute_three_point_errors(task: CalibrationTask) -> np.ndarray:
    """Calibrates a product to three ratings and predicts the others."""
    errors = _compute_cop_errors(task.product, _calibrate(task, _DATA_SHEET_POINTS))
    errors[_DATA_SHEET_POINTS] = np.nan
    return errors


def _compute_group_errors(products: list[Product], log_constants: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicts each product from other products like it.

    Args:
        products: All products.
        log_constants: Logarithms of the fitted constants, one row per product.

    Returns:
        A tuple of the errors using the typical constants of the type of unit, and
        using those of the brand. The latter are NaN for brands with few units.
    """
    makers = np.array([product.maker for product in products])
    unit_types = np.array([product.unit_type for product in products])
    type_errors, brand_errors = [], []
    for index, product in enumerate(products):
        is_same_type = unit_types == product.unit_type
        is_same_type[index] = False
        type_constants = np.median(log_constants[is_same_type], axis=0)
        type_errors.append(_compute_cop_errors(product, HeatPumpConstants(*np.exp(type_constants))))

        siblings = log_constants[is_same_type & (makers == product.maker)]
        if len(siblings) < _MIN_SIBLINGS:
            brand_errors.append(np.full(len(_RATING_POINTS), np.nan))
            continue
        # Averaging in the type keeps brands with few units from being erratic.
        brand_constants = (siblings.sum(axis=0) + _TYPE_WEIGHT * type_constants) / (len(siblings) + _TYPE_WEIGHT)
        brand_errors.append(_compute_cop_errors(product, HeatPumpConstants(*np.exp(brand_constants))))
    return np.array(type_errors), np.array(brand_errors)


def group_cold_cop_by_maker(products: list[Product]) -> dict[str, list[float]]:
    """Collects COP at 5 F and maximum output for ductless units of named makers.

    Args:
        products (list[Product]): Products on the NEEP list.

    Returns:
        dict[str, list[float]]: COPs of each maker's units.
    """
    cops_by_maker = {}
    for product in products:
        if product.unit_type == "ductless" and product.maker != "Other":
            cops_by_maker.setdefault(product.maker, []).append(product.cop[_MAX_5F])
    return cops_by_maker


def compute_variance_share_between_makers(values: pd.Series, makers: pd.Series) -> float:
    """Computes how much of the variance is due to differences between makers.

    This is the intraclass correlation from a one-way random effects analysis of variance, for groups of unequal size.

    Args:
        values (pd.Series): A quantity for each unit.
        makers (pd.Series): The maker of each unit.

    Returns:
        float: A share between 0 and 1.
    """
    has_siblings = makers.map(makers.value_counts()) > 1
    values, makers = values[has_siblings], makers[has_siblings]
    unit_counts = makers.value_counts()
    maker_count, total_count = len(unit_counts), len(values)
    maker_means = values.groupby(makers).transform("mean")

    variance_within = ((values - maker_means) ** 2).sum() / (total_count - maker_count)
    mean_square_between = ((maker_means - values.mean()) ** 2).sum() / (maker_count - 1)
    effective_group_size = (total_count - (unit_counts**2).sum() / total_count) / (maker_count - 1)
    variance_between = max(0, (mean_square_between - variance_within) / effective_group_size)
    return variance_between / (variance_between + variance_within)


def _print_variance_shares(products: list[Product]) -> None:
    ductless = [product for product in products if product.unit_type == "ductless"]
    makers = pd.Series([product.maker for product in ductless])
    log_cop = np.log([product.cop for product in ductless])
    log_heat = np.log([product.heat_btu_per_h for product in ductless])
    quantities = {
        f"COP at {point.outdoor_temp_f} F, {point.output}": log_cop[:, index]
        for index, point in enumerate(_RATING_POINTS)
    }
    quantities["max heat, 17 F / 47 F"] = log_heat[:, _MAX_17F] - log_heat[:, _MAX_47F]
    quantities["max heat, 5 F / 47 F"] = log_heat[:, _MAX_5F] - log_heat[:, _MAX_47F]
    print("\nShare of variance between makers, for ductless units")
    for name, values in quantities.items():
        share = compute_variance_share_between_makers(pd.Series(values), makers)
        print(f"  {name:22s} {share:.2f}")


def _print_brand_improvement(type_errors: np.ndarray, brand_errors: np.ndarray, makers: np.ndarray) -> None:
    """Prints how much squared error the brand removes, with a bootstrap interval."""
    type_squares = (type_errors**2).sum(axis=1)
    brand_squares = (brand_errors**2).sum(axis=1)
    # Units of one maker are not independent, so resample whole makers.
    units_by_maker = [np.flatnonzero(makers == maker) for maker in np.unique(makers)]
    random = np.random.default_rng(0)
    samples = []
    for _ in range(_BOOTSTRAP_SAMPLES):
        chosen_makers = random.integers(len(units_by_maker), size=len(units_by_maker))
        chosen_units = np.concatenate([units_by_maker[maker] for maker in chosen_makers])
        samples.append(1 - brand_squares[chosen_units].sum() / type_squares[chosen_units].sum())
    improvement = 1 - brand_squares.sum() / type_squares.sum()
    low, high = np.percentile(samples, [5, 95])
    print(f"Squared error removed by knowing the brand: {improvement:.1%} (90% interval {low:.1%} to {high:.1%})")


def _print_brand_study(products: list[Product]) -> None:
    constants, log_spread = GENERIC_CONSTANTS, GENERIC_LOG_SPREAD
    log_constants = np.empty(0)
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        for _ in range(_POPULATION_PASSES):
            tasks = [CalibrationTask(product, constants, log_spread) for product in products]
            log_constants = np.array(pool.map(_fit_log_constants, tasks, chunksize=4))
            constants, log_spread = calibrate_heat_pump.summarize_constants(log_constants)
        tasks = [CalibrationTask(product, constants, log_spread) for product in products]
        three_point_errors = np.array(pool.map(_compute_three_point_errors, tasks, chunksize=4))

    type_errors, brand_errors = _compute_group_errors(products, log_constants)
    lab_errors = np.array([_compute_cop_errors(product, GENERIC_CONSTANTS) for product in products])
    fitted_errors = np.array(
        [
            _compute_cop_errors(product, HeatPumpConstants(*np.exp(row)))
            for product, row in zip(products, log_constants, strict=True)
        ]
    )
    has_siblings = np.isfinite(brand_errors[:, 0])
    errors_by_method = {
        "typical laboratory unit": lab_errors,
        "typical unit of the type": type_errors,
        "typical unit of the brand": brand_errors,
        "calibrated to three points": three_point_errors,
        "fitted to all eight points": fitted_errors,
    }
    print(f"\nCOP error for {has_siblings.sum()} units with at least {_MIN_SIBLINGS} others of their brand")
    print(format_error_table({name: errors[has_siblings] for name, errors in errors_by_method.items()}))
    makers = np.array([product.maker for product in products])
    _print_brand_improvement(type_errors[has_siblings], brand_errors[has_siblings], makers[has_siblings])


def _print_max_heat_and_speed(products: list[Product]) -> None:
    print("\nMaximum output relative to 47 F (10th, 50th and 90th percentiles)")
    for point in (_MAX_17F, _MAX_5F):
        speeds = [
            float(
                _create_heat_pump(product).compute_required_speed(
                    product.heat_btu_per_h[point], outdoor_temp_f=_RATING_TEMPS_F[point], room_temp_f=_INDOOR_TEMP_F
                )
            )
            for product in products
        ]
        heat_ratios = [product.heat_btu_per_h[point] / product.heat_btu_per_h[_MAX_47F] for product in products]
        print(f"  {_RATING_TEMPS_F[point]} F: speed", np.percentile(speeds, [10, 50, 90]).round(2), end=", ")
        print("heat", np.percentile(heat_ratios, [10, 50, 90]).round(2))


def _print_cold_max_heat(products: list[Product]) -> None:
    """Predicts declared maximum heat below 5 F from the ratings at 5 F and above."""
    known_points = [_MAX_5F, _MAX_17F, _MAX_47F]
    known_temps_f = _RATING_TEMPS_F[known_points]
    errors = []
    for product in products:
        if not (product.coldest_temp_f < 5 and product.coldest_heat_btu_per_h > 0):
            continue
        known_heats_btu_per_h = product.heat_btu_per_h[known_points]
        heat_pump = _create_heat_pump(product).calibrate_max_heat(
            outdoor_temp_f=known_temps_f, max_heat_btu_per_h=known_heats_btu_per_h, room_temp_f=_INDOOR_TEMP_F
        )
        predictions_btu_per_h = {
            "model": float(heat_pump.compute_max_heat(product.coldest_temp_f, room_temp_f=_INDOOR_TEMP_F)),
            "constant": known_heats_btu_per_h[0],
            "straight line": extrapolate_line(product.coldest_temp_f, known_temps_f, known_heats_btu_per_h),
        }
        errors.append(
            {method: np.log(heat / product.coldest_heat_btu_per_h) for method, heat in predictions_btu_per_h.items()}
        )
    print("\nError in declared maximum heat below 5 F")
    print(format_error_table(pd.DataFrame(errors).to_dict("list")))


def main() -> None:
    """Runs the brand study."""
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m studies.makers path/to/neep.xlsx")
    products = load_products(sys.argv[1])
    _print_variance_shares(products)
    _print_brand_study(products)
    _print_max_heat_and_speed(products)
    _print_cold_max_heat(products)


if __name__ == "__main__":
    main()
