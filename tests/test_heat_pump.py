import numpy as np
import pytest

from model import HeatPump
from model import heat_pump as m
from model.calibrate_heat_pump import NAMES, fit, load_marsik, load_winkler

HP = HeatPump(6.0)


def test_constants_match_a_fresh_fit():
    p, err = fit(load_marsik())
    assert p == pytest.approx([getattr(m, n) for n in NAMES], rel=0.01)
    assert np.sqrt(np.mean(err ** 2)) < 0.09


def test_independent_lab_unit_within_15_percent_at_high_fan():
    w = load_winkler()
    r = w[(w["unit"] == "12RLS") & (w["fan"] == "H")]["ratio"]
    assert 0.85 < r.mean() < 1.15


def test_closed_form_satisfies_the_cycle_equations():
    x, x_max, to, ti = 0.5, 0.8, -10.0, 21.0
    w_c = m._specific_power(x, x_max, to, ti) - m.P_0
    t_cond = ti + 273.15 + m.APPROACH_K * x
    t_evap = to + 273.15 - m.APPROACH_K * (x - w_c)
    eta = m.ETA_0 * (1 - m.K_SPEED * (x / x_max) ** 2)
    assert w_c == pytest.approx(x * (t_cond - t_evap) / (eta * t_cond))


def test_trends_and_second_law():
    t = np.linspace(-25, 15, 81)
    steady = HeatPump(6.0, defrost=False)
    for load in (0.8, 2.0, None):
        c = steady.cop(t, load)
        assert np.all(np.diff(c) > 0) or load is None and np.all(np.diff(c) > -0.01)
        assert np.all(c < 294.15 / (21 - t))          # never beats Carnot
    assert HP.cop(-5, t_in_c=18) > HP.cop(-5, t_in_c=23)
    assert HP.cop(0, 3.0) > HP.cop(0) and HP.cop(0, 3.0) > HP.cop(0, 0.8)    # peak at part load


def test_operate_accounting():
    r = HP.operate([0, 0.3, 3, 9], 0.0)
    assert r.power_kw[0] == 0 and np.isnan(r.cop[0])
    assert np.allclose(r.heat_kw + r.unmet_kw, [0, 0.3, 3, 9])
    assert np.allclose(r.heat_kw[1:] / r.power_kw[1:], r.cop[1:])
    assert r.cop[1] < HP.cop(0, HP.min_load * 6)      # cycling costs something
    assert HP.operate(3, -30).unmet_kw == 3           # off below the cutoff


def test_bad_inputs():
    for bad in (dict(max_heat_kw=0), dict(max_heat_kw=6, min_load=0.9)):
        with pytest.raises(ValueError):
            HeatPump(**bad)
    with pytest.raises(ValueError):
        HP.operate(-1, 0)
