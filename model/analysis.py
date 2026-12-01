"""Statistics, analytic checks and rule-based interpretation of results."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .parameters import SIRParameters
from .sir_model import solve_euler, solve_scipy


def summarize(df: pd.DataFrame, p: SIRParameters) -> dict:
    """Key statistics. 'ever_infected' = R + I at the end (cumulative), which must not be
    confused with the *simultaneous* infected I(t) (active cases)."""
    i_max_idx = int(df["I"].idxmax())
    last = df.iloc[-1]
    return {
        "I_max": float(df["I"].iloc[i_max_idx]),
        "t_peak": float(df["t"].iloc[i_max_idx]),
        "peak_pct": float(df["I"].iloc[i_max_idx] / p.N * 100),
        "S_end": float(last["S"]), "I_end": float(last["I"]), "R_end": float(last["R"]),
        "ever_infected_end": float(last["R"] + last["I"] - p.R_init),
        "ever_infected_pct": float((last["R"] + last["I"] - p.R_init) / p.N * 100),
        "Re_start": float(df["Re"].iloc[0]), "Re_end": float(last["Re"]),
        "Re_at_peak": float(df["Re"].iloc[i_max_idx]),
        "R0": p.R0, "R0_after": (p.beta1 / p.gamma) if p.intervention else p.R0,
        "max_conservation_error": float((df["N_total"] - p.N).abs().max()),
        "min_compartment": float(df[["S", "I", "R"]].min().min()),
    }


def days_above(df: pd.DataFrame, threshold: float) -> float:
    """Approximate number of days with I(t) > threshold (uniform output grid)."""
    dt = float(np.median(np.diff(df["t"]))) if len(df) > 1 else 1.0
    return float((df["I"] > threshold).sum() * dt)


def analytic_peak(S0: float, I0: float, N: float, beta: float, gamma: float) -> float:
    """I_max from the first integral for constant beta:
    I_max = I0 + S0 - (N/R0)[1 + ln(R0 S0 / N)]   (valid if R0 S0/N > 1)."""
    R0 = beta / gamma
    if R0 * S0 / N <= 1:
        return float(I0)
    return float(I0 + S0 - (N / R0) * (1 + np.log(R0 * S0 / N)))


def analytic_final_size(S0: float, I0: float, N: float, beta: float, gamma: float,
                        R_init: float = 0.0) -> float:
    """S(inf) solving ln(S0/S) = R0 (N - S - R_init - ... ) / N, i.e. the root of
    ln(S0/S) = (R0/N)(S0 + I0 - S) in (0, S0) (constant beta, I(inf) = 0)."""
    R0 = beta / gamma
    g = lambda S: np.log(S0 / S) - (R0 / N) * (S0 + I0 - S)
    if R0 * S0 / N <= 1:
        return float(S0)
    return float(brentq(g, 1e-9 * N, N / R0, xtol=1e-10))


def euler_convergence(p: SIRParameters, steps=(1.0, 0.5, 0.25, 0.1, 0.05), day: float = 30.0) -> pd.DataFrame:
    """Relative error of Euler for I(day) versus the SciPy reference, for several h."""
    ref = float(np.interp(day, *[solve_scipy(p)[c].values for c in ("t", "I")]))
    rows = []
    for h in steps:
        e = solve_euler(p, h)
        val = float(np.interp(day, e["t"], e["I"]))
        rows.append({"h": h, f"I({day:g}) Euler": val, "error relativo (%)": abs(val - ref) / ref * 100})
    return pd.DataFrame(rows)


def sensitivity_beta1(p: SIRParameters, reductions=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7)) -> pd.DataFrame:
    rows = []
    for r in reductions:
        q = SIRParameters(**{**p.__dict__, "intervention": r > 0, "p": r})
        s = summarize(solve_scipy(q), q)
        rows.append({"reducción de β": f"{r:.0%}", "R₀ tras intervención": s["R0_after"],
                     "pico": s["I_max"], "día del pico": s["t_peak"],
                     "% infectado alguna vez": s["ever_infected_pct"]})
    return pd.DataFrame(rows)


def sensitivity_tc(p: SIRParameters, days=(15, 30, 45)) -> pd.DataFrame:
    rows = []
    for d in days:
        q = SIRParameters(**{**p.__dict__, "intervention": True, "tc": float(d)})
        s = summarize(solve_scipy(q), q)
        rows.append({"tc": d, "pico": s["I_max"], "día del pico": s["t_peak"],
                     "% infectado alguna vez": s["ever_infected_pct"]})
    return pd.DataFrame(rows)


def generate_interpretation(base: dict, interv: dict | None, p: SIRParameters,
                            hospital_flag_pct: float = 5.0) -> list[str]:
    """Rule-based explanations built only from computed values (no random text)."""
    out = []
    cur = interv if interv is not None else base
    if p.R0 > 1:
        out.append(f"R₀ = {p.R0:.2f} > 1: al inicio cada persona infectada genera en promedio {p.R0:.2f} "
                   "nuevas infecciones y la epidemia crece.")
    else:
        out.append(f"R₀ = {p.R0:.2f} ≤ 1: el brote no puede crecer; I(t) decrece desde el inicio.")
    if cur["Re_at_peak"] > 1.0 + 1e-6 and cur["t_peak"] >= p.T - 1:
        out.append("La epidemia aún crece al final del horizonte: Rₑ > 1 y el pico no se ha alcanzado.")
    elif cur["Re_end"] > 1:
        out.append("La epidemia presenta condiciones de crecimiento en este momento: cada persona infectada "
                   "genera, en promedio, más de una nueva infección bajo los supuestos del modelo.")
    else:
        out.append("La transmisión está disminuyendo al final del horizonte: el número esperado de nuevas "
                   "infecciones por persona infectada es inferior a uno.")
    if base["peak_pct"] >= hospital_flag_pct:
        out.append(f"El pico del escenario sin intervención concentra {base['peak_pct']:.1f} % de la población "
                   "como casos activos. Esto podría implicar riesgo de saturación sanitaria; para evaluarlo "
                   "realmente se necesitarían datos de hospitalización y disponibilidad de camas.")
    if interv is not None:
        if interv["I_max"] < base["I_max"] - 1e-9:
            red = (1 - interv["I_max"] / base["I_max"]) * 100
            delay = interv["t_peak"] - base["t_peak"]
            out.append(f"La reducción de la tasa de transmisión disminuyó el máximo de infectados simultáneos "
                       f"en {red:.1f} % ({base['I_max']:,.0f} → {interv['I_max']:,.0f}) y desplazó el pico "
                       f"{delay:+.1f} días.")
        if interv["R0_after"] >= 1:
            out.append(f"La medida disminuyó la velocidad de propagación, pero no fue suficiente para llevar el "
                       f"número reproductivo por debajo de uno (R₀ tras la intervención = {interv['R0_after']:.2f}).")
        else:
            out.append(f"Tras la intervención R₀' = {interv['R0_after']:.2f} < 1: desde ese momento I(t) decrece.")
        out.append(f"Población infectada alguna vez: {base['ever_infected_pct']:.1f} % sin intervención frente a "
                   f"{interv['ever_infected_pct']:.1f} % con intervención (el total acumulado no es lo mismo que los casos activos).")
    return out


GENERAL_RECOMMENDATIONS = [
    "Reducir contactos efectivos (distanciamiento, evitar aglomeraciones) disminuye β.",
    "El uso de mascarillas y la ventilación reducen la probabilidad de transmisión por contacto.",
    "Aislar a las personas infectadas acorta el periodo infeccioso efectivo (aumenta γ).",
    "Las vacunas y la inmunidad previa reducen el número de susceptibles (no modelado en el SIR básico).",
    "Este simulador es educativo: no es una herramienta de diagnóstico ni un sistema oficial de predicción.",
]
