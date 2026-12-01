"""Plotly figures shared by the Streamlit app and the paper-figure script.
Colour code: S blue, I red, R green; scenarios: no intervention grey-blue, intervention orange."""
from __future__ import annotations

import plotly.graph_objects as go

C_S, C_I, C_R = "#2F6DB5", "#C8434F", "#2A9D8F"
C_BASE, C_INT = "#5B6B7F", "#E08A1E"
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13)


def _layout(fig: go.Figure, title: str, ytitle: str, xtitle: str = "Tiempo t (días)", h: int = 420):
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0.02, font=dict(size=16)),
                      xaxis_title=xtitle, yaxis_title=ytitle, font=FONT, height=h,
                      legend=dict(orientation="h", y=-0.22, x=0), margin=dict(l=60, r=20, t=60, b=40),
                      hovermode="x unified")
    return fig


def fig_compartments(df, title="Evolución de S(t), I(t) y R(t)", tc=None):
    fig = go.Figure()
    for col, name, c in (("S", "Susceptibles S(t)", C_S), ("I", "Infectados I(t)", C_I), ("R", "Recuperados R(t)", C_R)):
        fig.add_scatter(x=df["t"], y=df[col], name=name, line=dict(color=c, width=2.6))
    if tc is not None:
        fig.add_vline(x=tc, line_dash="dash", line_color="#888", annotation_text=f"t_c = {tc:g}")
    return _layout(fig, title, "Personas")


def fig_compare_infected(base, interv, tc=None, title="Infectados simultáneos: con y sin intervención"):
    fig = go.Figure()
    fig.add_scatter(x=base["t"], y=base["I"], name="Sin intervención", line=dict(color=C_BASE, width=2.6))
    fig.add_scatter(x=interv["t"], y=interv["I"], name="Con intervención", line=dict(color=C_INT, width=2.6))
    for d, c in ((base, C_BASE), (interv, C_INT)):
        i = d["I"].idxmax()
        fig.add_scatter(x=[d["t"][i]], y=[d["I"][i]], mode="markers+text", showlegend=False,
                        marker=dict(size=9, color=c), text=[f"pico {d['I'][i]:,.0f}"], textposition="top right")
    if tc is not None:
        fig.add_vline(x=tc, line_dash="dash", line_color="#888", annotation_text=f"t_c = {tc:g}")
    return _layout(fig, title, "Infectados I(t) (personas)")


def fig_compare_compartments(base, interv, tc=None):
    """S and R for both scenarios (solid = no intervention, dashed = with)."""
    fig = go.Figure()
    for col, nm, c in (("S", "S", C_S), ("R", "R", C_R)):
        fig.add_scatter(x=base["t"], y=base[col], name=f"{nm} sin interv.", line=dict(color=c, width=2.4))
        fig.add_scatter(x=interv["t"], y=interv[col], name=f"{nm} con interv.", line=dict(color=c, width=2.4, dash="dash"))
    if tc is not None:
        fig.add_vline(x=tc, line_dash="dot", line_color="#888")
    return _layout(fig, "Susceptibles y recuperados por escenario", "Personas")


def fig_Re(base, interv=None, tc=None):
    fig = go.Figure()
    fig.add_scatter(x=base["t"], y=base["Re"], name="Rₑ(t) sin intervención", line=dict(color=C_BASE, width=2.6))
    if interv is not None:
        fig.add_scatter(x=interv["t"], y=interv["Re"], name="Rₑ(t) con intervención", line=dict(color=C_INT, width=2.6))
    fig.add_hline(y=1, line_dash="dash", line_color="#444", annotation_text="Rₑ = 1 (umbral)")
    if tc is not None and interv is not None:
        fig.add_vline(x=tc, line_dash="dot", line_color="#888")
    return _layout(fig, "Número reproductivo efectivo Rₑ(t) = β(t)·S(t)/(γN)", "Rₑ (adimensional)")


def fig_peak_bars(base_stats, interv_stats=None):
    fig = go.Figure()
    xs, ys, cs = ["Sin intervención"], [base_stats["I_max"]], [C_BASE]
    if interv_stats is not None:
        xs.append("Con intervención"); ys.append(interv_stats["I_max"]); cs.append(C_INT)
    fig.add_bar(x=xs, y=ys, marker_color=cs, text=[f"{v:,.0f}" for v in ys], textposition="outside")
    fig.update_yaxes(range=[0, max(ys) * 1.18])
    fig = _layout(fig, "Comparación del pico de infectados simultáneos", "Máximo de I(t) (personas)", xtitle="", h=380)
    fig.update_layout(showlegend=False, hovermode="closest")
    return fig


def fig_percent(df, N, title="Evolución porcentual de la población"):
    fig = go.Figure()
    for col, name, c in (("S", "Susceptibles", C_S), ("I", "Infectados", C_I), ("R", "Recuperados", C_R)):
        fig.add_scatter(x=df["t"], y=df[col] / N * 100, name=name, stackgroup="one", line=dict(color=c, width=0.5), fillcolor=c)
    fig.update_yaxes(range=[0, 100])
    return _layout(fig, title, "% de la población")


def fig_methods(euler1, euler01, rk4, ref):
    fig = go.Figure()
    fig.add_scatter(x=ref["t"], y=ref["I"], name="SciPy RK45 (referencia)", line=dict(color="#222", width=3))
    fig.add_scatter(x=rk4["t"], y=rk4["I"], name="RK4 (h=0.1)", line=dict(color=C_R, width=1.6, dash="dot"))
    fig.add_scatter(x=euler01["t"], y=euler01["I"], name="Euler h=0.1", line=dict(color=C_INT, width=2))
    fig.add_scatter(x=euler1["t"], y=euler1["I"], name="Euler h=1", line=dict(color=C_I, width=2))
    return _layout(fig, "I(t): Euler, RK4 y SciPy", "Infectados I(t) (personas)")


def fig_euler_error(table):
    fig = go.Figure()
    fig.add_scatter(x=table["h"], y=table["error relativo (%)"], mode="lines+markers", line=dict(color=C_I, width=2.6))
    fig.update_xaxes(type="log"); fig.update_yaxes(type="log")
    fig = _layout(fig, "Error relativo de Euler en I(30) frente al paso h", "Error relativo (%)", xtitle="Paso h (días)", h=380)
    fig.update_layout(showlegend=False, hovermode="closest")
    return fig


def fig_phase(df, p):
    """Trajectory in the (S, I) plane with the vertical line S = gamma N / beta0 (peak)."""
    fig = go.Figure()
    fig.add_scatter(x=df["S"], y=df["I"], name="Trayectoria", line=dict(color=C_I, width=2.6))
    fig.add_vline(x=p.gamma * p.N / p.beta0, line_dash="dash", line_color="#444", annotation_text="S = γN/β")
    fig = _layout(fig, "Plano de fases (S, I)", "Infectados I", xtitle="Susceptibles S")
    fig.update_layout(showlegend=False, hovermode="closest")
    return fig


def fig_sensitivity(curves: dict):
    """curves: label -> DataFrame (I(t) for several beta1 or tc)."""
    fig = go.Figure()
    for k, d in curves.items():
        fig.add_scatter(x=d["t"], y=d["I"], name=k, line=dict(width=2.4))
    return _layout(fig, "Sensibilidad de I(t)", "Infectados I(t) (personas)")
