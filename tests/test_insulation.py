"""Tests of the kinds of insulation."""

import math

import pytest

from birches.house import R_PER_IN, Insulation, compute_insulation_r


def test_every_kind_has_a_resistance():
    assert set(R_PER_IN) == set(Insulation)
    assert all(2 < value < 8 for value in R_PER_IN.values())


@pytest.mark.parametrize(
    ("kind", "thickness_in", "label_r"),
    [
        (Insulation.MINERAL_WOOL_BATT, 3.5, 15),
        (Insulation.MINERAL_WOOL_BATT, 5.5, 23),
        (Insulation.MINERAL_WOOL_BATT, 7.25, 30),
        (Insulation.WOOD_FIBER_BATT, 3.5, 14),
        (Insulation.WOOD_FIBER_BATT, 5.5, 22),
        (Insulation.WOOD_FIBER_LOOSE, 5.7, 19),
        (Insulation.WOOD_FIBER_LOOSE, 8.9, 30),
        (Insulation.GLASS_FIBER_BATT, 3.5, 11),
    ],
)
def test_thickness_gives_the_value_on_the_label(kind, thickness_in, label_r):
    assert compute_insulation_r(kind, thickness_in) == pytest.approx(label_r, rel=0.03)


def test_bad_thickness_is_refused():
    assert compute_insulation_r(Insulation.CELLULOSE_LOOSE, 0) == 0
    for thickness_in in (-1, math.nan):
        with pytest.raises(ValueError, match="thickness_in"):
            compute_insulation_r(Insulation.CELLULOSE_LOOSE, thickness_in)
