"""Heating performance of a variable-speed, cold-climate, ductless air-source heat pump.

    from model import HeatPump
    hp = HeatPump(max_heat_kw=6.0)
    hp.capacity(-15)                 # most heat it can deliver at -15 C, kW
    hp.cop(-15)                      # COP flat out
    hp.cop(-15, load_kw=2.0)         # COP throttled to 2 kW
    hp.operate(load_kw=5.5, t_out_c=[-25, 0, 8])

Temperatures are Celsius, heat and power are kW, and everything accepts arrays. There
are no prices, buildings or controls in here.

How it works
------------
Outdoor temperature sets the lift, but load matters nearly as much: the coils are a
fixed size, so throttling back shrinks the approach temperatures and the real lift. Load
is x = Q / max_heat_kw.

  1. Coils. Saturation temperatures sit an approach away from the air, proportional to
     the heat each coil moves:
         T_cond = T_in  + D x
         T_evap = T_out - D (x - w_c)          evaporator duty = heat out - compressor work
  2. Compressor. A fixed fraction of Carnot, less losses that grow with speed squared.
     x / x_max(T_out) stands in for speed, because at any outdoor temperature maximum
     capacity is maximum speed:
         eta = ETA_0 (1 - K_SPEED (x / x_max)^2)
         w_c = x (T_cond - T_evap) / (eta T_cond)
  3. Fans and electronics. A constant draw P_0. This is why COP falls again at low load.

(1) and (2) are linear in w_c, so there is a closed form and nothing to iterate.

Why a constant ETA_0 is reasonable: in a CoolProp [4] R-410A cycle with isentropic
efficiency held at 0.65, COP / Carnot is 0.58 at 8 C outdoors and 0.57 at -25 C. The
Carnot term already carries the temperature dependence.

Where the numbers come from
---------------------------
D, ETA_0, K_SPEED and P_0 are fitted to 93 measured points from four units in a cold
chamber [1]. `python -m model.calibrate_heat_pump` repeats the fit and then scores the
model on two different units from an independent lab [2].

[1] Marsik, Stevens, Garber-Slaght, Dennehy, Strunk, Mitchell (2023). Empirical Study of
    the Effect of Thermal Loading on the Heating Efficiency of Variable-Speed Air Source
    Heat Pumps. Sustainability 15(3), 1880. https://doi.org/10.3390/su15031880
[2] Winkler (2011). Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA
    Mini-Split Heat Pumps. NREL/TP-5500-52175. https://doi.org/10.2172/1219231
[3] Williamson, Aldrich (2015). Field Performance of Inverter-Driven Heat Pumps in Cold
    Climates. NREL-hosted Building America report.
    https://docs.nlr.gov/docs/fy15osti/63913.pdf
[4] Bell, Wronski, Quoilin, Lemort (2014). Pure and Pseudo-pure Fluid Thermophysical
    Property Evaluation and the Open-Source Thermophysical Property Library CoolProp.
    Ind. Eng. Chem. Res. 53(6), 2498-2508. https://doi.org/10.1021/ie4033999

Limits
------
* Expect it to read high for a given unit. With a high fan it over-predicts the two
  units in [2] by 9% (12RLS) and 29% (the older FE12NA; cop_scale of about 0.8 fixes it).
* Fan speed is not an input. On low fan the FE12NA managed half the predicted COP. Seven
  field-monitored units averaged 1.1 to 2.3 over a winter [3], and the authors point to
  low airflow, poor siting and setback recovery.
* Trust t_in_c for direction only. The fit data was all near 21 C indoors. Against five
  pairs of tests in [2] with a room 5 to 9 C cooler, the model gives +20% COP on average
  and the lab measured +6%.
* Humidity is not an input, so defrost is a seasonal average rather than hour by hour.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

KELVIN = 273.15

# Fitted to [1]. Per unit of x, i.e. at an output equal to max_heat_kw.
APPROACH_K = 8.57     # D: coil approach. Lumps both coils; the data can't separate them.
ETA_0 = 0.5254        # fraction of Carnot at low speed
K_SPEED = 0.3370      # share of that lost at full speed
P_0 = 0.0225          # fans and electronics, as a fraction of max_heat_kw

# Maximum output relative to the unit's peak, averaged over four units. Read by eye from
# [1] Figure 5, about +/-0.01. Lower air density at the suction port cuts mass flow, so
# capacity falls just as the house needs more.
CAPACITY_T_C = np.array([-25, -20, -15, -10, -5, 0, 5, 10], float)
CAPACITY_X = np.array([0.44, 0.675, 0.72, 0.77, 0.86, 0.94, 0.97, 0.985])

# Lab defrost penalties run from 1.3% to 5%, and 11.5% at -23 C ([2] Table 3). The field
# average is used: mean of (COP with defrost / COP without) over seven sites ([3] Table 8).
DEFROST_FACTOR = 0.973
# Neither unit in [2] would start a defrost above 35 F, even in humid air.
DEFROST_BELOW_C = 1.7

# Below minimum speed the unit cycles: COP = COP_min (1 - CD (1 - load / min_load)), the
# usual AHRI 210/240 form. Low-speed starts measured 0.27 and 0.45 ([2] Table 4), against
# 0.25 commonly assumed for single-speed units; the midpoint is used.
CD_CYCLING = 0.36


class Operation(NamedTuple):
    heat_kw: np.ndarray     # delivered, never more than capacity
    power_kw: np.ndarray    # electricity in
    cop: np.ndarray         # heat / power; NaN when off
    unmet_kw: np.ndarray    # load beyond capacity, for backup heat to cover


@dataclass(frozen=True)
class HeatPump:
    """One outdoor unit.

    max_heat_kw    Peak output, reached around 5 to 10 C. Use the "maximum" capacity at
                   47 F from the submittal, not the smaller "rated" one.
    min_load       Lowest continuous output as a fraction of max_heat_kw. Typical spec
                   sheets give 3,000 of 21,000 to 24,000 BTU/h, or 0.13 to 0.14.
    cop_scale      Multiplier for a better or worse unit than the four in [1], whose
                   rated COPs were 4.0 to 4.6. Scaling this way is what [1] suggests
                   but did not test.
    t_min_c        Unit shuts off below this. Published limits in [1]: -15 to -26 C.
    defrost        False gives steady-state COP, for comparing against lab data.
    """

    max_heat_kw: float
    min_load: float = 0.13
    cop_scale: float = 1.0
    t_min_c: float = -25.0
    defrost: bool = True

    def __post_init__(self):
        if self.max_heat_kw <= 0 or self.cop_scale <= 0:
            raise ValueError("max_heat_kw and cop_scale must be positive")
        if not 0 < self.min_load <= CAPACITY_X.min():
            raise ValueError(f"min_load must be above 0 and at most {CAPACITY_X.min()}")

    def capacity(self, t_out_c):
        """Maximum steady heat output, kW. Zero below the cutoff temperature."""
        t = np.asarray(t_out_c, float)
        x = np.interp(t, CAPACITY_T_C, CAPACITY_X)    # flat beyond either end
        return np.where(t >= self.t_min_c, x, 0.0) * self.max_heat_kw

    def cop(self, t_out_c, load_kw=None, t_in_c=21.0):
        """COP at a given load, or at maximum output if no load is given.

        Loads above capacity are evaluated at capacity; operate() reports the shortfall.
        """
        load = np.inf if load_kw is None else load_kw
        return self.operate(load, t_out_c, t_in_c).cop

    def operate(self, load_kw, t_out_c, t_in_c=21.0) -> Operation:
        """Run against a heating load and report heat, power, COP and any shortfall."""
        load, t_out, t_in = np.broadcast_arrays(
            np.asarray(load_kw, float), np.asarray(t_out_c, float), np.asarray(t_in_c, float))
        if np.any(load < 0):
            raise ValueError("load_kw must be zero or positive; this model only heats")
        cap = self.capacity(t_out)
        heat = np.minimum(load, cap)
        on = heat > 0

        # Between minimum and maximum the compressor modulates. Below minimum it runs at
        # minimum for part of the time, so evaluate there and apply the cycling penalty.
        x = np.maximum(heat / self.max_heat_kw, self.min_load)
        x_max = np.where(cap > 0, cap / self.max_heat_kw, 1.0)    # 1.0 only avoids 0/0 when off
        cop = x / _specific_power(x, x_max, t_out, t_in)
        run_fraction = np.minimum(1.0, heat / (self.min_load * self.max_heat_kw))
        cop = cop * (1 - CD_CYCLING * (1 - run_fraction)) * self.cop_scale
        if self.defrost:
            cop = cop * np.where(t_out < DEFROST_BELOW_C, DEFROST_FACTOR, 1.0)

        cop = np.where(on, cop, np.nan)
        power = np.divide(heat, cop, out=np.zeros_like(heat), where=on)
        return Operation(heat, power, cop, load - heat)


def _specific_power(x, x_max, t_out_c, t_in_c):
    """Electrical input / max_heat_kw at steady state. See the module docstring.

    Put both coil temperatures into w_c = x (T_cond - T_evap) / (eta T_cond), collect w_c:
        w_c (1 + a D) = a (T_in - T_out + 2 D x),   a = x / (eta T_cond)
    The 2 D x is the penalty for finite coils: lift the compressor sees but the air doesn't.
    """
    t_cond = t_in_c + KELVIN + APPROACH_K * x
    eta = ETA_0 * (1 - K_SPEED * (x / x_max) ** 2)
    a = x / (eta * t_cond)
    w_c = a * (t_in_c - t_out_c + 2 * APPROACH_K * x) / (1 + a * APPROACH_K)
    return w_c + P_0
