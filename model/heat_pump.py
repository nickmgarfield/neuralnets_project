"""Heating performance of a variable-speed air-source heat pump.

    from model import HeatPump
    hp = HeatPump(max_heat_kw=6.0)
    hp.capacity(-15)                 # most heat it can deliver at -15 C, kW
    hp.cop(-15)                      # COP flat out
    hp.cop(-15, load_kw=2.0)         # COP throttled to 2 kW
    hp.operate(load_kw=5.5, t_out_c=[-25, 0, 8])
    hp.calibrated(t_out_c=[8.3, -8.3, 8.3], heat_kw=[5.8, 4.0, 1.5], cop=[3.6, 2.6, 4.9])

Temperatures are Celsius, heat and power are kW, and everything accepts arrays. There
are no prices, buildings or controls in here.

Read docs/heat-pump-model.md for the data, the validation and what not to trust. In short:
calibrated to a unit's own lab tests, the median error on tests held back is 4%. With
the generic constants, for a unit it knows nothing about, expect about 9%, with one test in
three off by more than 13%.

How it works
------------
A steady vapour-compression cycle, solved for the electricity needed to deliver heat Q.
Sizes scale with Q_r, the unit's maximum output at 8.3 C (47 F).

  1. Indoor coil, effectiveness-NTU, refrigerant side isothermal. Less airflow means a
     hotter condenser:
         UA = indoor_ua Q_r sqrt(airflow fraction),   eff = 1 - exp(-UA / C_air)
         T_cond = T_in + Q / (eff C_air)
  2. Outdoor coil. Outdoor airflow is rarely reported, so one conductance covers coil, fan
     and refrigerant side:
         T_evap = T_out - (Q - W_c) / (outdoor_ua Q_r)
  3. Refrigerant flow, from an energy balance on the indoor coil (R-410A, see
     refrigerant.py):
         m = (Q - W_c) / (h_suction - h_liquid)
  4. Compressor. Ideal work, times a loss that grows with pressure ratio r:
         W_c = m w_ideal(T_evap, T_cond) work_factor (1 + pressure_loss (r / 6)^3)
  5. Fans, inverter and electronics: a constant, standby_power Q_r.

W_c appears on both sides, so (1) to (4) are iterated until it settles.

Step 4 is what makes the cold end work. In tests that report compressor speed, refrigerant
flow per revolution falls away once r passes about 4 or 5. That fits gas trapped in the
compressor re-expanding, or leaking back, and being compressed again. The cube is empirical:
powers from 2 to 5 fit about equally well.

Sources
-------
[1] Munk, Gehl (2022). Cold Climate Heat Pump Evaluation. ORNL/TM-2021/2029.
    https://doi.org/10.2172/1905425
[2] Shoukas et al. (2022). NREL/TP-5500-80802, variable-speed ducted heat pump in a cold
    climate. https://www.nrel.gov/docs/fy22osti/80802.pdf
[3] Winkler (2011). Laboratory Test Report for Fujitsu 12RLS and Mitsubishi FE12NA
    Mini-Split Heat Pumps. NREL/TP-5500-52175. https://doi.org/10.2172/1219231
[4] Bell et al. (2014). CoolProp. Ind. Eng. Chem. Res. 53(6), 2498-2508.
    https://doi.org/10.1021/ie4033999
[5] ORNL/TM-2024/3515, cold-climate heat pump challenge test of a Rheem unit.
    https://www.osti.gov/servlets/purl/2441057
[6] Marsik et al. (2023). Effect of Thermal Loading on the Heating Efficiency of
    Variable-Speed Air Source Heat Pumps. Sustainability 15(3), 1880.
    https://doi.org/10.3390/su15031880
[7] Williamson, Aldrich (2015). Field Performance of Inverter-Driven Heat Pumps in Cold
    Climates. https://docs.nlr.gov/docs/fy15osti/63913.pdf
"""
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from . import refrigerant as ref


class Constants(NamedTuple):
    """What makes one unit different from another. All are per unit of size."""
    indoor_ua: float        # indoor coil conductance at full airflow / Q_r, 1/K
    outdoor_ua: float       # outdoor coil conductance / Q_r, 1/K
    work_factor: float      # electricity / ideal work at low pressure ratio
    standby_power: float    # fans, inverter, electronics / Q_r
    pressure_loss: float    # extra compressor work at a pressure ratio of 6


# Median and log-scale spread across 13 lab-tested units [1, 2, 3, 5]. SPREAD is the prior
# that lets calibrated() work from a handful of points. `python -m model.calibrate` refits.
GENERIC = Constants(0.1406, 0.1215, 1.778, 0.01329, 0.7751)
SPREAD = np.array([0.08, 0.42, 0.16, 0.63, 0.72])

# Median full airflow of the 13 units, m3/h per kW of Q_r.
AIRFLOW_M3H_PER_KW = 165.0
AIR_W_K_PER_M3H = 0.3353        # density x specific heat of standard air / 3600

# Used when airflow isn't given. On automatic, fans ran near 65% of full airflow up to
# about 40% load and near 100% above 70% (medians across the lab tests).
AUTO_FAN_LOAD, AUTO_FAN_AIRFLOW = [0.4, 0.7], [0.65, 1.0]

# Default maximum output relative to 8.3 C: average of four units, read by eye from [6]
# Figure 5. Units differ a lot. At about -20 C the ones in [1] managed 27% to 97%, so pass
# capacity_t_c and capacity_x from the submittal if you have it.
CAPACITY_T_C = (-25, -20, -15, -10, -5, 0, 5, 8.3)
CAPACITY_X = (0.45, 0.69, 0.735, 0.785, 0.88, 0.96, 0.99, 1.0)

# COP multiplier for frost and defrost. Near freezing: median of 22 tests at 34 to 35 F in
# damp air [1], measured against this model without frost. Colder air holds less water; the
# -10 C value is the seven-site field average in [7]. The line between them is a judgment.
FROST_T_C, FROST_FACTOR = (-10, 1, 4), (0.973, 0.925, 1.0)

# Below minimum speed the unit cycles: COP = COP_min (1 - CD (1 - load / min_load)), the
# AHRI 210/240 form. Midpoint of the two low-speed starts in [3] Table 4 (0.27, 0.45).
CD_CYCLING = 0.36

# Calibration: lab repeats differ by 2 to 3%, plus model error. Student-t so that one odd
# test can't drag the fit.
FIT_SIGMA, FIT_DOF = 0.04, 9


class Operation(NamedTuple):
    heat_kw: np.ndarray     # delivered, never more than capacity
    power_kw: np.ndarray    # electricity in
    cop: np.ndarray         # heat / power; NaN when off
    unmet_kw: np.ndarray    # load beyond capacity, for backup heat to cover


@dataclass(frozen=True)
class HeatPump:
    """One outdoor unit.

    max_heat_kw      Maximum output at 8.3 C (47 F). The "maximum" capacity on the
                     submittal, not the smaller "rated" one.
    min_load         Lowest continuous output as a fraction of max_heat_kw.
    constants        Unit constants. Usually set by calibrated().
    airflow_m3h      Full indoor airflow. Defaults to a typical value for the size.
    capacity_t_c     Outdoor temperatures and matching maximum output as a fraction of
    capacity_x       max_heat_kw. Flat beyond either end.
    t_min_c          Unit shuts off below this.
    defrost          False gives frost-free COP, for comparing against lab data.
    """

    max_heat_kw: float
    min_load: float = 0.13
    constants: Constants = GENERIC
    airflow_m3h: float | None = None
    capacity_t_c: tuple = field(default=CAPACITY_T_C, repr=False)
    capacity_x: tuple = field(default=CAPACITY_X, repr=False)
    t_min_c: float = -25.0
    defrost: bool = True

    def __post_init__(self):
        if self.max_heat_kw <= 0:
            raise ValueError("max_heat_kw must be positive")
        if self.airflow_m3h is not None and self.airflow_m3h <= 0:
            raise ValueError("airflow_m3h must be positive")
        if len(self.capacity_t_c) != len(self.capacity_x) or np.any(np.diff(self.capacity_t_c) <= 0):
            raise ValueError("capacity_t_c must increase and match capacity_x in length")
        if not 0 < self.min_load <= min(self.capacity_x):
            raise ValueError(f"min_load must be above 0 and at most {min(self.capacity_x)}")

    def capacity(self, t_out_c):
        """Maximum steady heat output, kW. Zero below the cutoff temperature."""
        t = np.asarray(t_out_c, float)
        x = np.interp(t, self.capacity_t_c, self.capacity_x)
        return np.where(t >= self.t_min_c, x, 0.0) * self.max_heat_kw

    def cop(self, t_out_c, load_kw=None, t_in_c=21.0, airflow=None):
        """COP at a given load, or at maximum output if no load is given.

        Loads above capacity are evaluated at capacity; operate() reports the shortfall.
        """
        load = np.inf if load_kw is None else load_kw
        return self.operate(load, t_out_c, t_in_c, airflow).cop

    def operate(self, load_kw, t_out_c, t_in_c=21.0, airflow=None) -> Operation:
        """Run against a heating load and report heat, power, COP and any shortfall.

        airflow is a fraction of full indoor airflow; by default the fan follows the load.
        """
        load, t_out, t_in = np.broadcast_arrays(
            np.asarray(load_kw, float), np.asarray(t_out_c, float), np.asarray(t_in_c, float))
        if np.any(load < 0):
            raise ValueError("load_kw must be zero or positive; this model only heats")
        heat = np.minimum(load, self.capacity(t_out))
        on = heat > 0

        # Between minimum and maximum the compressor modulates. Below minimum it runs at
        # minimum for part of the time, so evaluate there and apply the cycling penalty.
        x = np.maximum(heat / self.max_heat_kw, self.min_load)
        cop = self.steady_cop(x * self.max_heat_kw, t_out, t_in, airflow)
        run_fraction = np.minimum(1.0, heat / (self.min_load * self.max_heat_kw))
        cop = cop * (1 - CD_CYCLING * (1 - run_fraction))
        if self.defrost:
            cop = cop * np.interp(t_out, FROST_T_C, FROST_FACTOR)

        cop = np.where(on, cop, np.nan)
        power = np.divide(heat, cop, out=np.zeros_like(heat), where=on)
        return Operation(heat, power, cop, load - heat)

    def steady_cop(self, heat_kw, t_out_c, t_in_c=21.0, airflow=None):
        """COP while running steadily with a clean coil, with no capacity or cycling limits."""
        x = np.asarray(heat_kw, float) / self.max_heat_kw
        frac = np.interp(x, AUTO_FAN_LOAD, AUTO_FAN_AIRFLOW) if airflow is None else np.asarray(airflow, float)
        per_kw = AIRFLOW_M3H_PER_KW if self.airflow_m3h is None else self.airflow_m3h / self.max_heat_kw
        c_air = AIR_W_K_PER_M3H / 1000 * per_kw * frac       # per unit of Q_r, 1/K
        return x / _power(self.constants, x, np.asarray(t_out_c, float), t_in_c, frac, c_air)

    def calibrated(self, t_out_c, heat_kw, cop, t_in_c=21.0, airflow=None,
                   prior=GENERIC, spread=SPREAD):
        """A copy of this unit fitted to steady, frost-free tests or submittal points.

        Each constant starts from the 13-unit median and moves only as far as the data
        justify, so three points are enough to be useful. Mix loads and temperatures.
        """
        t_out, heat, target, t_in = np.broadcast_arrays(
            np.atleast_1d(np.asarray(t_out_c, float)), heat_kw, cop, t_in_c)
        if np.any(heat <= 0) or np.any(target <= 0):
            raise ValueError("heat_kw and cop must be positive")
        mu = np.log(prior)

        def loss(theta):
            unit = replace(self, constants=Constants(*np.exp(theta)))
            z = np.log(unit.steady_cop(heat, t_out, t_in, airflow) / target) / FIT_SIGMA
            z = np.sign(z) * np.sqrt(FIT_DOF * np.log1p(z ** 2 / FIT_DOF))
            return np.r_[z, (theta - mu) / spread]

        fit = least_squares(loss, mu, x_scale=np.maximum(spread, 0.05), max_nfev=25,
                            ftol=1e-5, xtol=1e-4)
        return replace(self, constants=Constants(*(float(v) for v in np.exp(fit.x))))


def _power(k, x, t_out_c, t_in_c, airflow, c_air):
    """Electricity / Q_r at steady state. See the module docstring for the equations."""
    eff = 1 - np.exp(-k.indoor_ua * np.sqrt(airflow) / c_air)
    t_cond_air = t_in_c + x / (eff * c_air)
    w_c = x / 3.5
    for _ in range(60):
        # The floor and clips only matter while iterating, or far outside the fitted range.
        from_outdoors = np.maximum(x - w_c, 0.2 * x)
        t_evap = np.clip(t_out_c - from_outdoors / k.outdoor_ua, ref.T_EVAP_RANGE_C[0], ref.T_EVAP_RANGE_C[1])
        t_cond = np.clip(np.maximum(t_cond_air, t_evap + 3), *ref.T_COND_RANGE_C)
        flow = from_outdoors / (ref.suction_enthalpy(t_evap) - ref.liquid_enthalpy(t_cond))
        r = ref.pressure(t_cond) / ref.pressure(t_evap)
        new = (flow * ref.isentropic_work(t_evap, t_cond)
               * k.work_factor * (1 + k.pressure_loss * (r / 6) ** 3))
        step = 0.5 * (new - w_c)
        w_c = w_c + step
        if np.all(np.abs(step) <= 1e-5 * w_c):
            break
    return w_c + k.standby_power
