"""Insulation types and their R-values.

Typical usage example:

  attic = AtticConstruction(insulation_r=compute_insulation_r(Insulation.CELLULOSE_LOOSE, thickness_in=14))

The R-values assume new insulation that fills its cavity without gaps. Batts come in the depths of framing lumber: 3.5,
5.5 and 7.25 inches.
"""

import enum

from birches.common.checks import check_not_negative


class Insulation(enum.Enum):
    """Insulation types."""

    GLASS_FIBER_BATT = "glass_fiber_batt"
    MINERAL_WOOL_BATT = "mineral_wool_batt"
    WOOD_FIBER_BATT = "wood_fiber_batt"
    CELLULOSE_LOOSE = "cellulose_loose"
    CELLULOSE_DENSE = "cellulose_dense"
    WOOD_FIBER_LOOSE = "wood_fiber_loose"
    OPEN_CELL_FOAM = "open_cell_foam"
    CLOSED_CELL_FOAM = "closed_cell_foam"


# R-value per inch.
R_PER_IN = {
    # ASSUMED: R-11 at 3.5 inches and R-19 at 6.25, the common batts in older houses.
    Insulation.GLASS_FIBER_BATT: 3.2,
    # Rockwool Comfortbatt is labeled R-15 at 3.5 inches, R-23 at 5.5 and R-30 at 7.25.
    Insulation.MINERAL_WOOL_BATT: 4.2,
    # TimberHP TimberBatt: R-14 at 3.5 inches and R-22 at 5.5, evaluation report ESR-5388 of ICC-ES.
    Insulation.WOOD_FIBER_BATT: 4.0,
    # ASSUMED: typical of cellulose blown onto an attic floor, after settling.
    Insulation.CELLULOSE_LOOSE: 3.2,
    # ASSUMED: typical of cellulose dense-packed into a wall.
    Insulation.CELLULOSE_DENSE: 3.5,
    # TimberHP TimberFill on an attic floor: R-19 at a settled 5.7 inches and R-30 at 8.9, from its data sheet.
    Insulation.WOOD_FIBER_LOOSE: 3.4,
    # ASSUMED: typical of spray foam of each kind.
    Insulation.OPEN_CELL_FOAM: 3.7,
    Insulation.CLOSED_CELL_FOAM: 6.5,
}


def compute_insulation_r(kind: Insulation, thickness_in: float) -> float:
    """Computes the R-value of insulation from its type and thickness.

    Args:
        kind (Insulation): Insulation type.
        thickness_in (float): Thickness in inches.

    Returns:
        float: R-value.

    Raises:
        ValueError: thickness_in is below zero.

    Example:
        >>> compute_insulation_r(Insulation.WOOD_FIBER_BATT, 5.5)
        22.0
    """
    check_not_negative(thickness_in=thickness_in)
    return R_PER_IN[kind] * thickness_in
