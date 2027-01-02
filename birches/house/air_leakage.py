"""Converts effective leakage area to blower door airflow.

Studies often report air leakage as an effective leakage area: the size of a single hole that leaks as much air at 4 Pa
as all the cracks together. A blower door test reports the airflow at 50 Pa instead.
"""

import math

from birches.common.units import CFM_PER_M3_PER_S, M_PER_FT

BLOWER_DOOR_PRESSURE_PA = 50.0
LEAKAGE_AREA_PRESSURE_PA = 4.0
# Airflow through cracks grows with pressure to this power. 0.65 is the usual value for houses (LBNL-5967E,
# https://doi.org/10.2172/1163524).
LEAK_FLOW_EXPONENT = 0.65
_AIR_DENSITY_KG_PER_M3 = 1.2
_M2_PER_IN2 = (M_PER_FT / 12) ** 2


def compute_blower_door_flow(leakage_area_in2: float) -> float:
    """Computes the airflow at 50 Pa through cracks with a given effective leakage area.

    Args:
        leakage_area_in2 (float): Effective leakage area at 4 Pa, in square inches.

    Returns:
        float: Airflow at 50 Pa, in cfm.

    Example:
        >>> round(compute_blower_door_flow(10))
        182
    """
    speed_m_per_s = math.sqrt(2 * LEAKAGE_AREA_PRESSURE_PA / _AIR_DENSITY_KG_PER_M3)
    flow_m3_per_s = leakage_area_in2 * _M2_PER_IN2 * speed_m_per_s
    return CFM_PER_M3_PER_S * flow_m3_per_s * (BLOWER_DOOR_PRESSURE_PA / LEAKAGE_AREA_PRESSURE_PA) ** LEAK_FLOW_EXPONENT
