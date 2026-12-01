"""SIR equations and numerical solvers (Euler, RK4, SciPy).

    dS/dt = -beta(t) S I / N
    dI/dt =  beta(t) S I / N - gamma I
    dR/dt =  gamma I
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .parameters import SIRParameters


def sir_rhs(t: float, y, N: float, beta: float, gamma: float):
    """Right-hand side f(S, I, R) for a constant beta."""
    S, I, _R = y
    infection = beta * S * I / N
    return [-infection, infection - gamma * I, gamma * I]


def _segments(p: SIRParameters):
    """Split [0, T] into pieces where beta is constant -> [(t_a, t_b, beta)]."""
    if p.intervention and 0.0 < p.tc < p.T:
        return [(0.0, p.tc, p.beta0), (p.tc, p.T, p.beta1)]
    if p.intervention and p.tc <= 0.0:
        return [(0.0, p.T, p.beta1)]
    return [(0.0, p.T, p.beta0)]


def _to_frame(t, y, p: SIRParameters) -> pd.DataFrame:
    df = pd.DataFrame({"t": t, "S": y[0], "I": y[1], "R": y[2]})
    df["N_total"] = df[["S", "I", "R"]].sum(axis=1)
    df["beta"] = [p.beta_at(x) for x in df["t"]]
    df["Re"] = df["beta"] / p.gamma * df["S"] / p.N
    return df


def solve_scipy(p: SIRParameters, dt: float = 0.1,
                rtol: float = 1e-10, atol: float = 1e-8) -> pd.DataFrame:
    """Reference solution: RK45 (Dormand-Prince), integrated piece by piece so the
    discontinuity of beta(t) at t = tc falls exactly on a segment boundary.
    Output every ``dt`` days (0.1 by default so peaks are located to ~0.1 day)."""
    p.validate()
    t_eval = np.round(np.arange(0, p.T + dt / 2, dt), 10)
    t_eval = t_eval[t_eval <= p.T]
    if t_eval[-1] < p.T:
        t_eval = np.append(t_eval, p.T)
    # make sure tc is a node so the kink is represented
    if p.intervention and 0 < p.tc < p.T and not np.any(np.isclose(t_eval, p.tc)):
        t_eval = np.sort(np.append(t_eval, p.tc))
    y0 = [p.S0, p.I0, p.R_init]
    ts, ys = [], []
    for a, b, beta in _segments(p):
        pts = t_eval[(t_eval >= a - 1e-12) & (t_eval <= b + 1e-12)]
        sol = solve_ivp(sir_rhs, (a, b), y0, args=(p.N, beta, p.gamma),
                        method="RK45", t_eval=pts, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"solve_ivp failed: {sol.message}")
        start = 1 if ts else 0           # avoid duplicating the boundary node
        ts.append(sol.t[start:]); ys.append(sol.y[:, start:])
        y0 = sol.y[:, -1]
    return _to_frame(np.concatenate(ts), np.hstack(ys), p)


def _step_rhs(y, p: SIRParameters, t: float):
    return np.array(sir_rhs(t, y, p.N, p.beta_at(t), p.gamma))


def solve_euler(p: SIRParameters, h: float = 1.0) -> pd.DataFrame:
    """Explicit Euler: y_{n+1} = y_n + h f(y_n).  beta(t_n) is used at each step."""
    p.validate()
    n = int(round(p.T / h))
    y = np.zeros((n + 1, 3)); y[0] = [p.S0, p.I0, p.R_init]
    t = np.arange(n + 1) * h
    for k in range(n):
        y[k + 1] = y[k] + h * _step_rhs(y[k], p, t[k])
    return _to_frame(t, y.T, p)


def solve_rk4(p: SIRParameters, h: float = 0.1) -> pd.DataFrame:
    """Classical fourth-order Runge-Kutta, restarted at t = tc when beta changes."""
    p.validate()
    grid = []
    for a, b, beta in _segments(p):
        n = max(1, int(round((b - a) / h)))
        grid.append((a, b, n, beta))
    ts, ys = [], []
    y = np.array([p.S0, p.I0, p.R_init], dtype=float)
    for a, b, n, beta in grid:
        hh = (b - a) / n
        f = lambda v: np.array(sir_rhs(0.0, v, p.N, beta, p.gamma))
        if not ts:
            ts.append(a); ys.append(y.copy())
        for k in range(n):
            k1 = f(y); k2 = f(y + hh / 2 * k1); k3 = f(y + hh / 2 * k2); k4 = f(y + hh * k3)
            y = y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            ts.append(a + (k + 1) * hh); ys.append(y.copy())
    return _to_frame(np.array(ts), np.array(ys).T, p)


def euler_manual_table(p: SIRParameters, steps: int = 2, h: float = 1.0) -> pd.DataFrame:
    """Rows of the hand-computed Euler iterations (derivatives included)."""
    y = np.array([p.S0, p.I0, p.R_init], dtype=float)
    rows = []
    for n in range(steps):
        t = n * h
        f = _step_rhs(y, p, t)
        new = y + h * f
        rows.append({"n": n, "t": t, "S_n": y[0], "I_n": y[1], "R_n": y[2],
                     "f1": f[0], "f2": f[1], "f3": f[2],
                     "S_n+1": new[0], "I_n+1": new[1], "R_n+1": new[2],
                     "suma": new.sum()})
        y = new
    return pd.DataFrame(rows)


def daily(df: pd.DataFrame) -> pd.DataFrame:
    """Rows at integer days only (for tables and CSV)."""
    return df[np.isclose(df["t"] % 1, 0) | np.isclose(df["t"] % 1, 1)].reset_index(drop=True)
