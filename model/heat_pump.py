"""Heating performance of a variable-speed air-source heat pump.

    from model import HeatPump
    hp = HeatPump(max_heat_kw=6.0)
    hp.capacity(-15)                 # most heat it can deliver at -15 C, kW
    hp.at_speed(0.5, -15)            # heat and power at half compressor speed
    hp.cop(-15)                      # COP flat out
    hp.cop(-15, load_kw=2.0)         # COP throttled to 2 kW
    hp.operate(load_kw=5.5, t_out_c=[-25, 0, 8])
    hp.calibrated(t_out_c=[8.3, -8.3, 8.3], heat_kw=[5.8, 4.0, 1.5], cop=[3.6, 2.6, 4.9])
    hp.with_capacity(t_out_c=[8.3, -8.3, -15], heat_kw=[6.0, 5.1, 4.4])      # from a data sheet

Temperatures are Celsius, heat and power are kW, and everything accepts arrays. There
are no prices, buildings or controls in here.

Read docs/heat-pump-model.md for the data, the validation and what not to trust. In short:
calibrated to a unit's own lab tests, the median error on tests held back is 4% for COP and
3% for heat output at a given compressor speed. With the generic constants, for a unit it
knows nothing about, expect about 8% on COP, and treat maximum heat as a rough guess until
you give it the unit's data sheet.

How it works
------------
A steady vapour-compression cycle. Give it the heat Q and it finds the electricity and the
compressor speed; give it a speed and it finds the heat and the electricity.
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

  6. Speed. Each revolution traps a fixed volume, less a loss with the same shape as (4):
         speed ~ m / density(T_evap) (1 + flow_loss (r / 6)^3)
     Speed is relative to rated_speed, which delivers Q_r at 8.3 C.

W_c appears on both sides, so (2) to (4) are solved with a bracketing root-finder. Going from speed to
heat is a bisection on Q, because the speed needed always rises with Q.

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
    flow_loss: float        # extra speed needed at a pressure ratio of 6


# Median and log-scale spread across 13 lab-tested units [1, 2, 3, 5]. SPREAD is the prior
# that lets calibrated() work from a handful of points. `python -m model.calibrate` refits.
GENERIC = Constants(0.1333, 0.2086, 2.034, 0.0121, 0.7599, 0.4836)
SPREAD = np.array([0.12, 0.59, 0.19, 0.55, 0.63, 0.91])

# Median full airflow of the 13 units, m3/h per kW of Q_r.
AIRFLOW_M3H_PER_KW = 165.0
AIR_W_K_PER_M3H = 0.3353        # density x specific heat of standard air / 3600

# Used when airflow isn't given. On automatic, fans ran near 65% of full airflow up to
# about 40% load and near 100% above 70% (medians across the lab tests).
AUTO_FAN_LOAD, AUTO_FAN_AIRFLOW = [0.4, 0.7], [0.65, 1.0]

# Fastest the compressor runs, relative to rated_speed. Median of 251 outdoor units, worked
# out from declared maximum heat (`python -m model.makers`). Controls speed up in the cold to
# make up for thin suction gas, by very different amounts: at 5 F the middle 80% of units
# run at 0.85 to 1.67 and deliver 47% to 87% of their 47 F heat. Use with_capacity().
MAX_SPEED_T_C = (-15.0, -8.33, 8.3)
MAX_SPEED = (1.25, 1.17, 1.0)

# COP and heat multipliers for frost and defrost. Near freezing: rounded from 22 tests at 34
# to 35 F in damp air [1], measured against this model without frost. The median is 0.97 and
# the typical unit about 0.95, but units run from 0.87 to 1.14. Colder air holds less water;
# the -10 C value is the seven-site field COP average in [7], also used for heat. The line
# between them is a judgment.
FROST_T_C, FROST_FACTOR = (-10, 1, 4), (0.973, 0.95, 1.0)
FROST_HEAT_FACTOR = (0.973, 0.96, 1.0)

# Below minimum speed the unit cycles: COP = COP_min (1 - CD (1 - load / min_load)), the
# AHRI 210/240 form. Midpoint of the two low-speed starts in [3] Table 4 (0.27, 0.45).
CD_CYCLING = 0.36

# Calibration: lab repeats differ by 2 to 3%, plus model error. Student-t so that one odd
# test can't drag the fit.
FIT_SIGMA, FIT_SIGMA_SPEED, FIT_DOF = 0.04, 0.05, 9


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
    rated_speed      Compressor speed that delivers max_heat_kw at 8.3 C, in whatever unit
                     you use for speed. The default makes every speed relative.
    max_speed_t_c    Outdoor temperatures and the fastest the controls run the compressor,
    max_speed        relative to rated_speed. Constant beyond either end. Set these with
                     with_capacity(), from the heat outputs on a data sheet.
    t_min_c          Unit shuts off below this.
    defrost          False gives frost-free COP, for comparing against lab data.
    """

    max_heat_kw: float
    min_load: float = 0.13
    constants: Constants = GENERIC
    airflow_m3h: float | None = None
    rated_speed: float = 1.0
    max_speed_t_c: tuple = field(default=MAX_SPEED_T_C, repr=False)
    max_speed: tuple = field(default=MAX_SPEED, repr=False)
    t_min_c: float = -25.0
    defrost: bool = True

    def __post_init__(self):
        if self.max_heat_kw <= 0:
            raise ValueError("max_heat_kw must be positive")
        if self.airflow_m3h is not None and self.airflow_m3h <= 0:
            raise ValueError("airflow_m3h must be positive")
        if self.rated_speed <= 0 or min(self.max_speed) <= 0:
            raise ValueError("speeds must be positive")
        if len(self.max_speed_t_c) != len(self.max_speed) or np.any(np.diff(self.max_speed_t_c) <= 0):
            raise ValueError("max_speed_t_c must increase and match max_speed in length")
        if not 0 < self.min_load <= 1:
            raise ValueError("min_load must be above 0 and at most 1")

    def capacity(self, t_out_c, t_in_c=21.0):
        """Maximum heat output, kW, after frost losses. Zero below the cutoff temperature."""
        t = np.asarray(t_out_c, float)
        speed = np.interp(t, self.max_speed_t_c, self.max_speed) * self.rated_speed
        heat = self.at_speed(speed, t, t_in_c).heat_kw
        if self.defrost:
            heat = heat * np.interp(t, FROST_T_C, FROST_HEAT_FACTOR)
        return np.where(t >= self.t_min_c, heat, 0.0)

    def at_speed(self, speed, t_out_c, t_in_c=21.0, airflow=None) -> Operation:
        """Steady, frost-free heat and power at a given compressor speed."""
        speed, t_out, t_in = np.broadcast_arrays(
            np.asarray(speed, float), np.asarray(t_out_c, float), np.asarray(t_in_c, float))
        if np.any(speed <= 0):
            raise ValueError("speed must be positive")
        target = speed / self.rated_speed * self._full_flow()
        lo, hi = np.zeros_like(target), np.full_like(target, 3.0)      # heat / Q_r
        for _ in range(22):
            mid = (lo + hi) / 2
            low = self._cycle(mid, t_out, t_in, airflow)[1] < target
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        x = (lo + hi) / 2
        power = self._cycle(x, t_out, t_in, airflow)[0]
        return Operation(x * self.max_heat_kw, power * self.max_heat_kw, x / power, np.zeros_like(x))

    def speed_for(self, heat_kw, t_out_c, t_in_c=21.0, airflow=None):
        """Compressor speed needed for a steady, frost-free heat output."""
        x = np.asarray(heat_kw, float) / self.max_heat_kw
        return self._cycle(x, t_out_c, t_in_c, airflow)[1] / self._full_flow() * self.rated_speed

    def with_capacity(self, t_out_c, heat_kw, t_in_c=21.0):
        """A copy whose maximum output passes through data sheet points.

        The points are turned into compressor speeds, and it is speed that gets interpolated.
        Beyond the coldest point speed is held and the physics sets the heat.
        """
        t, heat = np.atleast_1d(np.asarray(t_out_c, float)), np.atleast_1d(np.asarray(heat_kw, float))
        order = np.argsort(t)
        speed = self.speed_for(heat[order], t[order], t_in_c) / self.rated_speed
        return replace(self, max_speed_t_c=tuple(map(float, t[order])), max_speed=tuple(map(float, speed)))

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
        cap = self.capacity(t_out, t_in)
        heat = np.minimum(load, cap)
        on = heat > 0

        # Between minimum and maximum the compressor modulates. Below minimum it runs at
        # minimum for part of the time, so evaluate there and apply the cycling penalty.
        x_min = np.where(cap > 0, np.minimum(self.min_load, cap / self.max_heat_kw), self.min_load)
        x = np.maximum(heat / self.max_heat_kw, x_min)
        cop = self.steady_cop(x * self.max_heat_kw, t_out, t_in, airflow)
        run_fraction = np.minimum(1.0, heat / (x_min * self.max_heat_kw))
        cop = cop * (1 - CD_CYCLING * (1 - run_fraction))
        if self.defrost:
            cop = cop * np.interp(t_out, FROST_T_C, FROST_FACTOR)

        cop = np.where(on, cop, np.nan)
        power = np.divide(heat, cop, out=np.zeros_like(heat), where=on)
        return Operation(heat, power, cop, load - heat)

    def steady_cop(self, heat_kw, t_out_c, t_in_c=21.0, airflow=None):
        """COP while running steadily with a clean coil, with no capacity or cycling limits."""
        x = np.asarray(heat_kw, float) / self.max_heat_kw
        return x / self._cycle(x, t_out_c, t_in_c, airflow)[0]

    def _cycle(self, x, t_out_c, t_in_c, airflow):
        frac = np.interp(x, AUTO_FAN_LOAD, AUTO_FAN_AIRFLOW) if airflow is None else np.asarray(airflow, float)
        per_kw = AIRFLOW_M3H_PER_KW if self.airflow_m3h is None else self.airflow_m3h / self.max_heat_kw
        c_air = AIR_W_K_PER_M3H / 1000 * per_kw * frac       # per unit of Q_r, 1/K
        return _solve(self.constants, x, np.asarray(t_out_c, float), t_in_c, frac, c_air)

    def _full_flow(self):
        return self._cycle(np.array(1.0), 8.3, 21.0, 1.0)[1]

    def calibrated(self, t_out_c, heat_kw, cop, t_in_c=21.0, airflow=None, speed=None,
                   prior=GENERIC, spread=SPREAD):
        """A copy of this unit fitted to steady, frost-free tests or data sheet points.

        Each constant starts from the median lab-tested unit and moves only as far as the
        data justify, so three points are enough to be useful. Mix loads and temperatures.
        Compressor speed is optional (NaN where unknown) and in any unit; with it, rated_speed
        and flow_loss are fitted too, and the coil temperatures are better pinned down.
        """
        t_out, heat, target, t_in = np.broadcast_arrays(
            np.atleast_1d(np.asarray(t_out_c, float)), heat_kw, cop, t_in_c)
        if np.any(heat <= 0) or np.any(target <= 0):
            raise ValueError("heat_kw and cop must be positive")
        mu, spread = np.log(prior), np.asarray(spread)
        speed = np.full(heat.shape, np.nan) if speed is None else np.broadcast_to(np.asarray(speed, float), heat.shape)
        known = np.isfinite(speed)

        def errors(theta):
            unit = replace(self, constants=Constants(*np.exp(theta)))
            power, flow = unit._cycle(heat / self.max_heat_kw, t_out, t_in, airflow)
            ratio = np.log(flow[known] / unit._full_flow() / speed[known])
            # The best rated_speed for these constants is just the average offset.
            offset = np.median(ratio) if known.any() else 0.0
            return np.log(heat / self.max_heat_kw / power / target), ratio - offset, offset

        def loss(theta):
            cop_error, speed_error, _ = errors(theta)
            z = np.r_[cop_error / FIT_SIGMA, speed_error / FIT_SIGMA_SPEED]
            z = np.sign(z) * np.sqrt(FIT_DOF * np.log1p(z ** 2 / FIT_DOF))
            return np.r_[z, (theta - mu) / spread]

        fit = least_squares(loss, mu, x_scale=np.maximum(spread, 0.05), max_nfev=25,
                            ftol=1e-5, xtol=1e-4)
        rated = float(np.exp(-errors(fit.x)[2])) if known.any() else self.rated_speed
        return replace(self, constants=Constants(*(float(v) for v in np.exp(fit.x))), rated_speed=rated)


def _solve(k, x, t_out_c, t_in_c, airflow, c_air):
    """Electricity / Q_r and swept volume (arbitrary units) at steady state. Equations above."""
    eff = 1 - np.exp(-k.indoor_ua * np.sqrt(airflow) / c_air)
    t_cond_air = t_in_c + x / (eff * c_air)

    def compressor(w_c):
        # The floor and clips only matter far outside the fitted range.
        from_outdoors = np.maximum(x - w_c, 0.2 * x)
        t_evap = np.clip(t_out_c - from_outdoors / k.outdoor_ua, *ref.T_EVAP_RANGE_C)
        t_cond = np.clip(np.maximum(t_cond_air, t_evap + 3), *ref.T_COND_RANGE_C)
        flow = from_outdoors / (ref.suction_enthalpy(t_evap) - ref.liquid_enthalpy(t_cond))
        cubed = (ref.pressure(t_cond) / ref.pressure(t_evap) / 6) ** 3
        work = flow * ref.isentropic_work(t_evap, t_cond) * k.work_factor * (1 + k.pressure_loss * cubed)
        return work, flow / ref.suction_density(t_evap) * (1 + k.flow_loss * cubed)

    # More work means less heat drawn from outdoors, a warmer evaporator and less work needed.
    # So work needed minus work assumed falls steadily and has one root, between zero and the
    # work needed at zero. Regula falsi (Illinois variant) can't lose it. Plain iteration can:
    # it oscillates when the outdoor coil is small and the weather is cold.
    lo = np.zeros(np.broadcast(x, t_out_c, t_cond_air).shape)
    g_lo = compressor(lo)[0]
    hi = g_lo.copy()
    g_hi = compressor(hi)[0] - hi
    side = np.zeros_like(lo)
    w_c = hi
    for _ in range(60):
        w_c = np.where(g_lo > g_hi, (lo * g_hi - hi * g_lo) / np.where(g_lo > g_hi, g_hi - g_lo, 1), hi)
        work, swept = compressor(w_c)
        g = work - w_c
        if np.all(np.abs(g) <= 1e-6 * hi):
            break
        above = g > 0
        g_hi = np.where(above, np.where(side == 1, g_hi / 2, g_hi), g)
        g_lo = np.where(above, g, np.where(side == -1, g_lo / 2, g_lo))
        lo, hi = np.where(above, w_c, lo), np.where(above, hi, w_c)
        side = np.where(above, 1, -1)
    return w_c + k.standby_power, swept
