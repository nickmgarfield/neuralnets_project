import numpy as np
import pandas as pd
import pytest

from model import HeatPump
from model import heat_pump as m
from model import refrigerant as ref
from model.calibrate import DATA, load_lab, population
from model.validate import cold, marsik, score_unit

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
    assert np.allclose(fresh["heat"], saved[saved["unit"] == "ORNL-6"]["heat"], atol=0.003)
    assert saved["heat"].abs().mean() < 0.05


def test_cold_output_beats_simple_extrapolation():
    c = pd.concat([cold("ORNL-5"), cold("ORNL-7b")])
    assert c["model"].abs().max() < 0.06 < c["straight line"].abs().min()


def test_blind_check_on_marsik():
    e = marsik()
    assert abs(e.mean()) < 0.06 and np.sqrt((e ** 2).mean()) < 0.15


def test_lab_data_is_self_consistent():
    d = load_lab(steady_only=False)
    assert d["unit"].nunique() == 13 and len(d) == 255
    assert d["cop"].between(0.7, 10).all() and d["airflow"].between(0.2, 1.2).all()


def test_refrigerant_fits_match_coolprop():
    pytest.importorskip("CoolProp")
    te, tc, p1, p2, h1, h3, work, rho = ref.coolprop_table()
    a, b = np.meshgrid(te, tc, indexing="ij")
    ok = b - a > 4
    assert ref.suction_density(te) == pytest.approx(rho, rel=0.005)
    assert ref.pressure(te) == pytest.approx(p1, rel=0.005)
    assert ref.pressure(tc) == pytest.approx(p2, rel=0.005)
    assert ref.suction_enthalpy(te) - ref.liquid_enthalpy(30) == pytest.approx(h1 - ref.liquid_enthalpy(30), rel=0.002)
    assert ref.liquid_enthalpy(tc) == pytest.approx(h3, rel=0.002)
    assert ref.isentropic_work(a[ok], b[ok]) == pytest.approx(work[ok], rel=0.005)


def test_solver_satisfies_the_cycle_equations():
    k, x, to, ti, c = m.GENERIC, 0.5, -10.0, 21.0, 0.05
    w = m._solve(k, x, to, ti, 1.0, c)[0] - k.standby_power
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
    truth = HeatPump(6.0, constants=m.Constants(0.14, 0.12, 2.0, 0.02, 1.6, 0.8), defrost=False)
    t, q = np.array([8.3, 8.3, -8.3, -8.3, -20]), np.array([6.0, 1.8, 4.0, 2.0, 3.0])
    new = HP.calibrated(t, q, truth.steady_cop(q, t))
    before, after = (abs(np.log(h.steady_cop(2.5, -12) / truth.steady_cop(2.5, -12))) for h in (HP, new))
    assert after < 0.03 < before


def test_solver_settles_everywhere():
    """Including a small outdoor coil in deep cold, where simple iteration oscillates."""
    rng = np.random.default_rng(0)
    x, t = rng.uniform(0.05, 1.5, 2000), rng.uniform(-35, 16, 2000)
    for _ in range(20):
        k = m.Constants(*np.exp(np.log(m.GENERIC) + 2 * m.SPREAD * rng.normal(size=6)))
        power, swept = m._solve(k, x, t, 21.0, 1.0, 0.055)
        order = np.argsort(x)
        fixed_t = m._solve(k, x[order], -20.0, 21.0, 1.0, 0.055)
        assert np.all(np.isfinite(power)) and np.all(power > k.standby_power) and np.all(swept > 0)
        assert np.all(np.diff(fixed_t[1]) > -1e-9)      # speed rises with heat, so at_speed is unique


def test_speed_and_heat_are_inverses():
    t = np.array([-20.0, -8.0, 8.3])
    r = HP.at_speed([0.4, 0.9, 1.0], t)
    assert HP.speed_for(r.heat_kw, t) == pytest.approx([0.4, 0.9, 1.0], rel=1e-3)
    assert r.power_kw == pytest.approx(r.heat_kw / HP.steady_cop(r.heat_kw, t), rel=1e-6)
    assert HP.capacity(8.3) == pytest.approx(6.0, rel=1e-3)


def test_data_sheet_capacity_is_honoured():
    hp = HeatPump(6.0, defrost=False).with_capacity([8.3, -15, -8.3], [6.0, 4.4, 5.1])
    assert hp.capacity([-15, -8.3, 8.3]) == pytest.approx([4.4, 5.1, 6.0], rel=2e-3)
    assert hp.capacity(-20) < 4.4
    assert hp.capacity(-15, t_in_c=16) > hp.capacity(-15, t_in_c=24)


def test_operate_accounting():
    r = HP.operate([0, 0.3, 3, 9], 0.0)
    assert r.power_kw[0] == 0 and np.isnan(r.cop[0])
    assert np.allclose(r.heat_kw + r.unmet_kw, [0, 0.3, 3, 9])
    assert np.allclose(r.heat_kw[1:] / r.power_kw[1:], r.cop[1:])
    assert r.cop[1] < HP.cop(0, HP.min_load * 6)      # cycling costs something
    assert HP.operate(3, -30).unmet_kw == 3           # off below the cutoff


def test_bad_inputs():
    for bad in (dict(max_heat_kw=0), dict(max_heat_kw=6, min_load=1.5), dict(max_heat_kw=6, airflow_m3h=0),
                dict(max_heat_kw=6, max_speed_t_c=(0, 10), max_speed=(1,))):
        with pytest.raises(ValueError):
            HeatPump(**bad)
    with pytest.raises(ValueError):
        HP.operate(-1, 0)
    with pytest.raises(ValueError):
        HP.calibrated([0], [1], [0])
