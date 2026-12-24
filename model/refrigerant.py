"""R-410A properties as small polynomials, so running the model doesn't need CoolProp.

The coefficients in data/r410a.json were fitted to CoolProp [4 in heat_pump.py] over
evaporating temperatures of -55 to 25 C and condensing temperatures of 10 to 68 C, with 5 K
of superheat and 5 K of subcooling. Regenerate with `python -m model.refrigerant`; that
step does need CoolProp. The tests compare the polynomials with CoolProp.
"""
import json
from pathlib import Path

import numpy as np

PATH = Path(__file__).parent / "data" / "r410a.json"
SUPERHEAT_K = SUBCOOLING_K = 5.0
T_EVAP_RANGE_C, T_COND_RANGE_C = (-55.0, 25.0), (10.0, 68.0)
_C = {k: np.array(v) for k, v in json.loads(PATH.read_text()).items()} if PATH.exists() else {}


def pressure(t_c):
    """Saturation pressure, Pa."""
    return np.exp(np.polyval(_C["ln_p"], t_c))


def suction_density(t_evap_c):
    """Vapour entering the compressor, kg/m3. Sets how much each revolution can move."""
    return np.exp(np.polyval(_C["ln_rho_suction"], t_evap_c))


def suction_enthalpy(t_evap_c):
    """Vapour entering the compressor, J/kg."""
    return np.polyval(_C["h_suction"], t_evap_c)


def liquid_enthalpy(t_cond_c):
    """Liquid leaving the condenser, J/kg. Unchanged across the expansion valve."""
    return np.polyval(_C["h_liquid"], t_cond_c)


def isentropic_work(t_evap_c, t_cond_c):
    """Ideal compression work, J/kg."""
    return np.maximum(_terms(t_evap_c, t_cond_c) @ _C["work"], 0)


def _terms(t_evap_c, t_cond_c):
    a, b = np.asarray(t_evap_c) / 50, np.asarray(t_cond_c) / 50
    return np.stack([a ** i * b ** j for i in range(5) for j in range(5 - i)], -1)


def coolprop_table():
    """Exact values on a grid: evaporating, condensing, pressures, suction h, liquid h, ideal work,
    suction density."""
    from CoolProp.CoolProp import PropsSI
    f = "R410A"
    te, tc = np.linspace(*T_EVAP_RANGE_C, 41), np.linspace(*T_COND_RANGE_C, 30)
    p1 = PropsSI("P", "T", te + 273.15, "Q", 1, f)
    p2 = PropsSI("P", "T", tc + 273.15, "Q", 0, f)
    h1 = PropsSI("H", "P", p1, "T", te + 273.15 + SUPERHEAT_K, f)
    s1 = PropsSI("S", "P", p1, "T", te + 273.15 + SUPERHEAT_K, f)
    h3 = PropsSI("H", "P", p2, "T", tc + 273.15 - SUBCOOLING_K, f)
    work = np.array([PropsSI("H", "P", p2, "S", np.full_like(p2, s), f) for s in s1]) - h1[:, None]
    rho = PropsSI("D", "P", p1, "T", te + 273.15 + SUPERHEAT_K, f)
    return te, tc, p1, p2, h1, h3, work, rho


def main():
    te, tc, p1, p2, h1, h3, work, rho = coolprop_table()
    a, b = np.meshgrid(te, tc, indexing="ij")
    ok = b - a > 4
    out = {"ln_p": np.polyfit(np.r_[te, tc], np.log(np.r_[p1, p2]), 5),
           "h_suction": np.polyfit(te, h1, 4), "ln_rho_suction": np.polyfit(te, np.log(rho), 4),
           "h_liquid": np.polyfit(tc, h3, 5),
           "work": np.linalg.lstsq(_terms(a[ok], b[ok]), work[ok], rcond=None)[0]}
    PATH.write_text(json.dumps({k: list(v) for k, v in out.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
