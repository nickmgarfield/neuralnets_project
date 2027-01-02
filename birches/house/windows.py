"""Window types and their thermal properties.

  SinglePane     One pane of glass, with an optional storm window.
  DoublePane     A sealed double-pane unit, clear or low-e.
  TriplePane     A sealed triple-pane unit, low-e.
  RatedWindow    Any window, described by the numbers on its NFRC label.
  ExteriorStorm  A storm window outside a SinglePane.
  InteriorStorm  A storm window inside a SinglePane.

Every window type answers the same three questions: how much heat it conducts (u_factor), how much sun it lets in
(solar_heat_gain) and how much air it leaks (compute_air_leakage).

Typical usage example:

  old = SinglePane()
  upgraded = SinglePane(storm=ExteriorStorm(low_e=True))
  saved = old.u_factor - upgraded.u_factor

U-factors are for the whole window including its frame, in Btu/h per ft2 F.
"""

import abc
import dataclasses

from birches.common.checks import check_not_negative, check_positive, check_share
from birches.house.air_leakage import BLOWER_DOOR_PRESSURE_PA, LEAK_FLOW_EXPONENT, compute_blower_door_flow

# The air leakage of each window type comes from field tests of 151 windows in Vermont (James, Shapiro, Flanders and
# Hemenway, Testing the Energy Performance of Wood Windows in Cold Climates, 1996,
# https://www.nps.gov/subjects/ncptt/upload/1996-08.pdf). The study gives the effective leakage area of a 36 x 60 inch
# double-hung window, which has 19 feet of crack around and between its sashes.
_TESTED_CRACK_FT = 19.0
# Table 4: 47 old single-pane windows without a working storm window.
_SINGLE_PANE_LEAKAGE_IN2 = 2.19
# Table 11: 14 double-pane replacement units that fit inside the old frame.
_SEALED_UNIT_LEAKAGE_IN2 = 0.13
# Table 6: average reduction when the exterior storm windows of 24 windows were closed.
_EXTERIOR_STORM_REDUCTION = 0.46
# Table 13: average reduction from interior storm windows on 7 windows. Every one of them stopped at least 95%.
_INTERIOR_STORM_REDUCTION = 0.97

# The air leakage on an NFRC label is measured at 1.57 lb/ft2 of wind pressure.
_LABEL_PRESSURE_PA = 75.0
# ASSUMED: a label with a U-factor below this belongs to a window with low-e glass.
_LOW_E_BELOW_U_FACTOR = 0.42


class Window(abc.ABC):
    """The properties that every window type has."""

    @property
    @abc.abstractmethod
    def u_factor(self) -> float:
        """Heat conducted through the whole window, in Btu/h per ft2 F."""

    @property
    @abc.abstractmethod
    def solar_heat_gain(self) -> float:
        """Solar heat gain coefficient (SHGC): the fraction of the sunlight's heat that gets through, from 0 to 1."""

    @abc.abstractmethod
    def compute_air_leakage(self, width_ft: float, height_ft: float) -> float:
        """Computes how much air leaks through the closed window during a blower door test.

        Args:
            width_ft (float): Width of the window.
            height_ft (float): Height of the window.

        Returns:
            float: Airflow at 50 Pa, in cfm.
        """


def _compute_double_hung_leakage(tested_leakage_in2: float, width_ft: float, height_ft: float) -> float:
    """Scales the leakage area of the tested window to another size, and converts it to cfm at 50 Pa."""
    check_positive(width_ft=width_ft, height_ft=height_ft)
    # Air leaks around the edge of the sashes and across the middle, where the two meet.
    crack_ft = 2 * (width_ft + height_ft) + width_ft
    return compute_blower_door_flow(tested_leakage_in2 * crack_ft / _TESTED_CRACK_FT)


@dataclasses.dataclass(frozen=True)
class ExteriorStorm:
    """A storm window mounted outside the main window.

    Attributes:
        low_e: Whether the storm window has a low-e coating, which reflects heat back into the house.
    """

    low_e: bool = False


@dataclasses.dataclass(frozen=True)
class InteriorStorm:
    """A storm window mounted on the room side of the main window.

    It seals better than an exterior storm window: in field tests it stopped about 97% of the air leaking through the
    sashes, against 46% for exterior ones.
    """


@dataclasses.dataclass(frozen=True)
class SinglePane(Window):
    """An old wood window with one pane of glass.

    Attributes:
        storm: Storm window, if there is one.

    Example:
        >>> SinglePane().u_factor, SinglePane(storm=ExteriorStorm()).u_factor
        (0.78, 0.55)
        >>> round(SinglePane().compute_air_leakage(width_ft=3, height_ft=5))
        40
    """

    storm: ExteriorStorm | InteriorStorm | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.storm, ExteriorStorm | InteriorStorm | None):
            raise ValueError(f"storm must be an ExteriorStorm, an InteriorStorm or None, but is {self.storm!r}.")

    @property
    def u_factor(self) -> float:
        """Heat conducted through the whole window, in Btu/h per ft2 F."""
        # Measured outdoors in winter on wood windows at Lawrence Berkeley National Laboratory, without the heat lost to
        # air leakage (https://doi.org/10.2172/829983).
        if self.storm is None:
            return 0.78
        # ASSUMED: an interior storm window insulates as well as an exterior one. Both add a pane and an air space.
        return 0.50 if self._has_low_e_storm else 0.55

    @property
    def solar_heat_gain(self) -> float:
        """Solar heat gain coefficient, from 0 to 1."""
        # Typical wood windows, from the example houses of OCHRE.
        if self.storm is None:
            return 0.64
        return 0.46 if self._has_low_e_storm else 0.56

    @property
    def _has_low_e_storm(self) -> bool:
        return isinstance(self.storm, ExteriorStorm) and self.storm.low_e

    def compute_air_leakage(self, width_ft: float, height_ft: float) -> float:
        """Computes how much air leaks through the closed window during a blower door test.

        Args:
            width_ft (float): Width of the window.
            height_ft (float): Height of the window.

        Returns:
            float: Airflow at 50 Pa, in cfm. This is the average for old double-hung windows, and a window in good
            repair leaks less.
        """
        reduction = 0.0
        if self.storm is not None:
            is_exterior = isinstance(self.storm, ExteriorStorm)
            reduction = _EXTERIOR_STORM_REDUCTION if is_exterior else _INTERIOR_STORM_REDUCTION
        return _compute_double_hung_leakage((1 - reduction) * _SINGLE_PANE_LEAKAGE_IN2, width_ft, height_ft)


@dataclasses.dataclass(frozen=True)
class DoublePane(Window):
    """A window with two panes sealed into one unit.

    Attributes:
        low_e: Whether the glass has a low-e coating, which reflects heat back into the house.

    Example:
        >>> DoublePane(low_e=True).u_factor
        0.41
    """

    low_e: bool = False

    @property
    def u_factor(self) -> float:
        """Heat conducted through the whole window, in Btu/h per ft2 F."""
        # Low-e: measured with the single-pane windows at Lawrence Berkeley (https://doi.org/10.2172/829983). Clear:
        # measured in a test house (https://nvlpubs.nist.gov/nistpubs/Legacy/BSS/nbsbuildingscience57.pdf).
        return 0.41 if self.low_e else 0.47

    @property
    def solar_heat_gain(self) -> float:
        """Solar heat gain coefficient, from 0 to 1."""
        # Typical wood windows, from the example houses of OCHRE.
        return 0.42 if self.low_e else 0.56

    def compute_air_leakage(self, width_ft: float, height_ft: float) -> float:
        """Computes how much air leaks through the closed window during a blower door test.

        Args:
            width_ft (float): Width of the window.
            height_ft (float): Height of the window.

        Returns:
            float: Airflow at 50 Pa, in cfm.
        """
        return _compute_double_hung_leakage(_SEALED_UNIT_LEAKAGE_IN2, width_ft, height_ft)


@dataclasses.dataclass(frozen=True)
class TriplePane(Window):
    """A window with three panes and a low-e coating, sealed into one unit.

    Triple-pane windows vary a lot. If yours has an NFRC label, use RatedWindow instead.
    """

    @property
    def u_factor(self) -> float:
        """Heat conducted through the whole window, in Btu/h per ft2 F."""
        # ResStock's air-filled, low-gain triple-pane window (https://docs.nlr.gov/docs/fy26osti/96405.pdf).
        return 0.29

    @property
    def solar_heat_gain(self) -> float:
        """Solar heat gain coefficient, from 0 to 1."""
        # The same ResStock window.
        return 0.26

    def compute_air_leakage(self, width_ft: float, height_ft: float) -> float:
        """Computes how much air leaks through the closed window during a blower door test.

        Args:
            width_ft (float): Width of the window.
            height_ft (float): Height of the window.

        Returns:
            float: Airflow at 50 Pa, in cfm.
        """
        # ASSUMED: a triple-pane unit seals as well as the double-pane units that were tested.
        return _compute_double_hung_leakage(_SEALED_UNIT_LEAKAGE_IN2, width_ft, height_ft)


@dataclasses.dataclass(frozen=True)
class RatedWindow(Window):
    """A window described by the numbers on its NFRC label. This is the best choice for any recent window.

    Attributes:
        rated_u_factor: U-factor on the label, in Btu/h per ft2 F.
        rated_solar_heat_gain: Solar heat gain coefficient on the label. If you leave it out, the window gets the value
            of a typical double-pane window, clear or low-e depending on its U-factor.
        rated_air_leakage_cfm_per_ft2: Air leakage on the label. Many labels omit it, and it is only needed by
            compute_air_leakage().

    Example:
        >>> window = RatedWindow(0.28, rated_solar_heat_gain=0.30, rated_air_leakage_cfm_per_ft2=0.1)
        >>> round(window.compute_air_leakage(width_ft=3, height_ft=5), 1)
        1.2
    """

    rated_u_factor: float
    rated_solar_heat_gain: float | None = None
    rated_air_leakage_cfm_per_ft2: float | None = None

    def __post_init__(self) -> None:
        check_positive(rated_u_factor=self.rated_u_factor)
        check_share(rated_solar_heat_gain=self.rated_solar_heat_gain)
        check_not_negative(rated_air_leakage_cfm_per_ft2=self.rated_air_leakage_cfm_per_ft2)

    @property
    def u_factor(self) -> float:
        """Heat conducted through the whole window, in Btu/h per ft2 F."""
        return self.rated_u_factor

    @property
    def solar_heat_gain(self) -> float:
        """Solar heat gain coefficient, from 0 to 1."""
        if self.rated_solar_heat_gain is not None:
            return self.rated_solar_heat_gain
        return DoublePane(low_e=self.rated_u_factor < _LOW_E_BELOW_U_FACTOR).solar_heat_gain

    def compute_air_leakage(self, width_ft: float, height_ft: float) -> float:
        """Computes how much air leaks through the closed window during a blower door test.

        Args:
            width_ft (float): Width of the window.
            height_ft (float): Height of the window.

        Returns:
            float: Airflow at 50 Pa, in cfm.

        Raises:
            ValueError: The window has no rated_air_leakage_cfm_per_ft2.
        """
        check_positive(width_ft=width_ft, height_ft=height_ft)
        if self.rated_air_leakage_cfm_per_ft2 is None:
            raise ValueError("The air leakage of a RatedWindow needs rated_air_leakage_cfm_per_ft2.")
        pressure_factor = (BLOWER_DOOR_PRESSURE_PA / _LABEL_PRESSURE_PA) ** LEAK_FLOW_EXPONENT
        return self.rated_air_leakage_cfm_per_ft2 * width_ft * height_ft * pressure_factor


# What the glazing of an Opening or a Zone may be.
Glazing = SinglePane | DoublePane | TriplePane | RatedWindow
