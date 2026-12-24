import numpy as np
import pandas as pd
import pytest

from model import HeatPump
from model import heat_pump as m
from model import refrigerant as ref
from model.calibrate import DATA, load_lab, population
from model.validate import marsik, score_unit

HP = HeatPump(6.0)


def test_constants_match_a_fresh_fit():
    prior, spread, _ = population(load_lab())
    assert prior == pytest.approx(m.GENERIC, rel=0.02)
    assert spread == pytest.approx(m.SPREAD, abs=0.03)


def test_published_validation_numbers_still_hold():
    """Rescore one unit from scratch, and check the headline claim against the saved scores."""
    saved = pd.read_csv(DATA / "validation.csv")
    fresh = score_unit("ORNL-6")
    assert np.allclose(fresh["held_out"], saved[saved["unit"] == "ORNL-6"]["held_out"], atol=0.003)
    assert saved["held_out"].abs().median() < 0.05
    assert np.sqrt((saved["held_out"] ** 2).mean()) < 0.10


def test_blind_check_on_marsik():
    e = marsik()
    assert abs(e.mean()) < 0.04 and np.sqrt((e ** 2).mean()) < 0.14


def test_lab_data_is_self_consistent():
    d = load_lab(steady_only=False)
    assert d["unit"].nunique() == 13 and len(d) == 255
    assert d["cop"].between(0.7, 10).all() and d["airflow"].between(0.2, 1.2).all()


def test_refrigerant_fits_match_coolprop():
    pytest.importorskip("CoolProp")
    te, tc, p1, p2, h1, h3, work = ref.coolprop_table()
    a, b = np.meshgrid(te, tc, indexing="ij")
    ok = b - a > 4
    assert ref.pressure(te) == pytest.approx(p1, rel=0.005)
    assert ref.pressure(tc) == pytest.approx(p2, rel=0.005)
    assert ref.suction_enthalpy(te) - ref.liquid_enthalpy(30) == pytest.approx(h1 - ref.liquid_enthalpy(30), rel=0.002)
    assert ref.liquid_enthalpy(tc) == pytest.approx(h3, rel=0.002)
    assert ref.isentropic_work(a[ok], b[ok]) == pytest.approx(work[ok], rel=0.005)


def test_solver_satisfies_the_cycle_equations():
    k, x, to, ti, c = m.GENERIC, 0.5, -10.0, 21.0, 0.05
    w = m._power(k, x, to, ti, 1.0, c) - k.standby_power
    t_cond = ti + x / ((1 - np.exp(-k.indoor_ua / c)) * c)
    t_evap = to - (x - w) / k.outdoor_ua
    flow = (x - w) / (ref.suction_enthalpy(t_evap) - ref.liquid_enthalpy(t_cond))
    r = ref.pressure(t_cond) / ref.pressure(t_evap)
    assert w == pytest.approx(flow * ref.isentropic_work(t_evap, t_cond) * k.work_factor
                              * (1 + k.pressure_loss * (r / 6) ** 3), rel=1e-4)


def test_trends_and_second_law():
    t = np.linspace(-25, 15, 81)
    steady = HeatPump(6.0, defrost=False)
    for load in (0.8, 2.0, None):
        c = steady.cop(t, load)
        assert np.all(c < 294.15 / (21 - t))          # never beats Carnot
        if load:
            assert np.all(np.diff(c) > 0)
    assert HP.cop(-5, 2.0, t_in_c=18) > HP.cop(-5, 2.0, t_in_c=23)
    assert HP.cop(-5, 3.0, airflow=1.0) > HP.cop(-5, 3.0, airflow=0.5)
    assert HP.cop(0, 3.0) > HP.cop(0)                 # part load helps


def test_calibration_recovers_a_known_unit_and_leaves_no_data_alone():
    truth = HeatPump(6.0, constants=m.Constants(0.14, 0.08, 2.0, 0.02, 1.2), defrost=False)
    t, q = np.array([8.3, 8.3, -8.3, -8.3, -20]), np.array([6.0, 1.8, 4.0, 2.0, 3.0])
    new = HP.calibrated(t, q, truth.steady_cop(q, t))
    before, after = (abs(np.log(h.steady_cop(2.5, -12) / truth.steady_cop(2.5, -12))) for h in (HP, new))
    assert after < 0.03 < before


def test_operate_accounting():
    r = HP.operate([0, 0.3, 3, 9], 0.0)
    assert r.power_kw[0] == 0 and np.isnan(r.cop[0])
    assert np.allclose(r.heat_kw + r.unmet_kw, [0, 0.3, 3, 9])
    assert np.allclose(r.heat_kw[1:] / r.power_kw[1:], r.cop[1:])
    assert r.cop[1] < HP.cop(0, HP.min_load * 6)      # cycling costs something
    assert HP.operate(3, -30).unmet_kw == 3           # off below the cutoff


def test_bad_inputs():
    for bad in (dict(max_heat_kw=0), dict(max_heat_kw=6, min_load=0.9), dict(max_heat_kw=6, airflow_m3h=0),
                dict(max_heat_kw=6, capacity_t_c=(0, 10), capacity_x=(1,))):
        with pytest.raises(ValueError):
            HeatPump(**bad)
    with pytest.raises(ValueError):
        HP.operate(-1, 0)
    with pytest.raises(ValueError):
        HP.calibrated([0], [1], [0])
