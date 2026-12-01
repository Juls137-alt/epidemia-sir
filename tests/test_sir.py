"""Automated validation of the SIR core (run: pytest -q)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from model.parameters import SIRParameters, ParameterError, research_parameters
from model.sir_model import solve_scipy, solve_euler, solve_rk4, euler_manual_table, sir_rhs
from model.analysis import (summarize, analytic_peak, analytic_final_size, euler_convergence,
                            days_above, generate_interpretation)


@pytest.fixture(scope="module")
def base():
    p = research_parameters(False); return p, solve_scipy(p)

@pytest.fixture(scope="module")
def interv():
    p = research_parameters(True); return p, solve_scipy(p)


def test_initial_conditions():
    p = research_parameters()
    assert (p.S0, p.I0, p.R_init) == (99_990, 10, 0)
    assert p.S0 + p.I0 + p.R_init == p.N
    assert p.gamma == pytest.approx(0.1) and p.beta0 == pytest.approx(0.25) and p.R0 == pytest.approx(2.5)

def test_conservation_all_methods(base, interv):
    for p, df in (base, interv):
        assert np.allclose(df["S"] + df["I"] + df["R"], p.N, atol=1e-6)
    p = base[0]
    for df in (solve_euler(p, 1.0), solve_rk4(p, 0.1)):
        assert np.allclose(df["N_total"], p.N, atol=1e-6)

def test_derivatives_sum_to_zero():
    d = sir_rhs(0, [60000, 5000, 35000], 100000, 0.3, 0.1)
    assert sum(d) == pytest.approx(0, abs=1e-12)

def test_no_negative_compartments(base, interv):
    for _, df in (base, interv):
        assert df[["S", "I", "R"]].min().min() > -1e-6

@pytest.mark.parametrize("kw", [dict(beta0=0), dict(gamma=-1), dict(I0=-1), dict(I0=200_000),
                                dict(R_init=-5), dict(N=0), dict(p=1.0), dict(T=0)])
def test_invalid_inputs_rejected(kw):
    with pytest.raises(ParameterError):
        SIRParameters(**kw).validate()

def test_intervention_uses_piecewise_beta(interv):
    p, df = interv
    assert p.beta_at(29.9) == pytest.approx(0.25) and p.beta_at(30) == pytest.approx(0.125)
    assert (df.loc[df.t < 30, "beta"] == 0.25).all() and (df.loc[df.t >= 30, "beta"] == 0.125).all()
    # Re halves at tc while S is continuous
    a = df.loc[np.isclose(df.t, 29.9), "Re"].item(); b = df.loc[np.isclose(df.t, 30.0), "Re"].item()
    assert b == pytest.approx(a * 0.5, rel=0.01)

def test_research_results_scenario_1(base):
    p, df = base; s = summarize(df, p)
    assert s["I_max"] == pytest.approx(23_352.3, abs=0.2) and s["t_peak"] == pytest.approx(64.1, abs=0.15)
    assert s["S_end"] == pytest.approx(10_734.06, abs=0.1) and s["R_end"] == pytest.approx(89_265.94, abs=0.1)
    assert s["Re_at_peak"] == pytest.approx(1.0, abs=0.01)
    assert days_above(df, 10_000) == pytest.approx(37, abs=1)

def test_research_results_scenario_2(interv):
    p, df = interv; s = summarize(df, p)
    assert s["I_max"] == pytest.approx(2_742.96, abs=0.1) and s["t_peak"] == pytest.approx(115.7, abs=0.15)
    assert s["S_end"] == pytest.approx(60_916.6, abs=0.1) and s["R_end"] == pytest.approx(39_058.7, abs=0.1)
    assert s["I_end"] == pytest.approx(24.7, abs=0.1)
    row = df.loc[np.isclose(df.t, 30)].iloc[0]
    assert row["I"] == pytest.approx(878.83, abs=0.01) and row["S"] == pytest.approx(98_534.73, abs=0.01)

def test_analytic_peak_and_final_size(base, interv):
    p, df = base
    assert analytic_peak(p.S0, p.I0, p.N, p.beta0, p.gamma) == pytest.approx(summarize(df, p)["I_max"], abs=0.2)
    assert analytic_final_size(p.S0, p.I0, p.N, p.beta0, p.gamma) == pytest.approx(df["S"].iloc[-1], abs=0.01)
    q, d2 = interv; r = d2.loc[np.isclose(d2.t, 30)].iloc[0]
    assert analytic_peak(r.S, r.I, p.N, q.beta1, p.gamma) == pytest.approx(summarize(d2, q)["I_max"], abs=0.1)

def test_peak_at_Re_equal_one(base):
    p, df = base
    i = df["I"].idxmax(); assert df["S"][i] == pytest.approx(p.gamma * p.N / p.beta0, rel=2e-3)

def test_euler_manual_iterations():
    t = euler_manual_table(research_parameters(), 2)
    assert t.loc[0, "I_n+1"] == pytest.approx(11.49975) and t.loc[0, "S_n+1"] == pytest.approx(99_987.50025)
    assert t.loc[1, "I_n+1"] == pytest.approx(13.224353, abs=1e-5) and t.loc[1, "R_n+1"] == pytest.approx(2.149975, abs=1e-5)
    assert np.allclose(t["suma"], 100_000)

def test_rk4_matches_scipy(base):
    p, ref = base; r = solve_rk4(p, 0.1)
    assert r["I"].max() == pytest.approx(ref["I"].max(), abs=0.1)
    assert r["S"].iloc[-1] == pytest.approx(ref["S"].iloc[-1], abs=0.01)

def test_euler_error_decreases_with_h_order_one():
    p = research_parameters(); tab = euler_convergence(p, steps=(1.0, 0.5, 0.25, 0.1))
    e = tab["error relativo (%)"].values
    assert np.all(np.diff(e) < 0)
    assert e[0] == pytest.approx(25.8, abs=0.1) and e[3] == pytest.approx(3.2, abs=0.1)
    assert e[0] / e[1] == pytest.approx(2, abs=0.3)          # halving h ~ halves the error

def test_limit_cases():
    p = SIRParameters(beta0=0.05, gamma=0.1)          # R0 < 1: I decreases monotonically
    df = solve_scipy(p); assert (np.diff(df["I"]) <= 1e-9).all()
    p = SIRParameters(I0=0, R_init=0)                  # no infected -> nothing happens
    df = solve_scipy(p); assert df["S"].iloc[-1] == pytest.approx(p.N)

def test_interpretation_rules():
    pb, pi = research_parameters(False), research_parameters(True)
    b = summarize(solve_scipy(pb), pb); i = summarize(solve_scipy(pi), pi)
    txt = " ".join(generate_interpretation(b, i, pi))
    assert "disminuyó el máximo" in txt and "no fue suficiente" in txt
