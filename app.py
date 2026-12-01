"""Simulador epidemiológico SIR – Streamlit app.  Solves exactly the system of the paper."""
from __future__ import annotations

import pathlib

import pandas as pd
import streamlit as st

import plots
from model.analysis import (GENERAL_RECOMMENDATIONS, analytic_final_size, analytic_peak, days_above,
                            euler_convergence, generate_interpretation, sensitivity_beta1, sensitivity_tc, summarize)
from model.parameters import (ParameterError, RESEARCH_D, RESEARCH_I0, RESEARCH_N, RESEARCH_R0, RESEARCH_R_INIT,
                              RESEARCH_REDUCTION, RESEARCH_T, RESEARCH_TC, SIRParameters, research_parameters)
from model.sir_model import daily, euler_manual_table, solve_euler, solve_rk4, solve_scipy

ROOT = pathlib.Path(__file__).parent
st.set_page_config(page_title="Simulador SIR · Ecuaciones diferenciales", page_icon="📈", layout="wide")
try:
    st.markdown(f"<style>{(ROOT / 'assets' / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
except OSError:
    pass

TAGS = {"obs": ("Dato histórico observado", "tag-obs"), "est": ("Parámetro estimado", "tag-est"),
        "sim": ("Simulación matemática", "tag-sim"), "hyp": ("Resultado hipotético", "tag-hyp")}


def tag(k: str) -> str:
    t, c = TAGS[k]; return f'<span class="tag {c}">{t}</span>'


def howto(text: str):
    st.markdown(f'<div class="howto"><b>Cómo leer esta sección.</b> {text}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def run(params: tuple):
    """Cached solve. params = tuple of SIRParameters fields (hashable)."""
    p = SIRParameters(*params).validate()
    df = solve_scipy(p)
    return df, summarize(df, p)


def key(p: SIRParameters) -> tuple:
    return (p.N, p.I0, p.R_init, p.gamma, p.beta0, p.T, p.intervention, p.tc, p.p)


def stats_panel(s: dict, p: SIRParameters, df: pd.DataFrame):
    c = st.columns(4)
    c[0].metric("Pico de infectados simultáneos", f"{s['I_max']:,.0f}")
    c[1].metric("Día del pico", f"{s['t_peak']:.1f}")
    c[2].metric("% de la población en el pico", f"{s['peak_pct']:.2f} %")
    c[3].metric("Infectados alguna vez (acumulado)", f"{s['ever_infected_end']:,.0f}", f"{s['ever_infected_pct']:.1f} %", delta_color="off")
    c = st.columns(4)
    c[0].metric("Recuperados al final R(T)", f"{s['R_end']:,.0f}")
    c[1].metric("Susceptibles al final S(T)", f"{s['S_end']:,.0f}")
    c[2].metric("R₀ = β/γ", f"{s['R0']:.2f}" + (f" → {s['R0_after']:.2f}" if p.intervention else ""))
    c[3].metric("Rₑ inicial → final", f"{s['Re_start']:.2f} → {s['Re_end']:.2f}")
    st.caption("Infectados simultáneos (casos activos, I(t)) ≠ infectados alguna vez (R + I): "
               "el primero es un máximo instantáneo; el segundo, el total acumulado.")


# ---------------------------------------------------------------- sections
def sec_intro():
    st.markdown('<div class="hero"><h1>Simulador epidemiológico SIR</h1>'
                '<p>Ecuaciones diferenciales aplicadas a la propagación de epidemias · caso de estudio: COVID-19</p></div>',
                unsafe_allow_html=True)
    howto("Esta página da el contexto. Después use el menú lateral: B (matemática), C (ejemplo de la investigación) y D (su propio simulador).")
    a, b = st.columns(2)
    with a:
        st.subheader("¿Qué es una epidemia y por qué modelarla?")
        st.write("Una epidemia es un aumento de casos de una enfermedad por encima de lo esperado en una población y periodo. "
                 "Un modelo matemático traduce supuestos sobre contagio y recuperación en ecuaciones; al resolverlas se obtiene "
                 "cómo evoluciona el número de personas en cada estado y qué ocurre si cambian las condiciones.")
        st.subheader("COVID-19 y los modelos")
        st.write("El 11 de marzo de 2020 la OMS caracterizó la situación como pandemia (OMS, 2020). Con una enfermedad nueva y datos "
                 "incompletos, los modelos ayudaron a comparar escenarios de intervención y a anticipar demanda sanitaria.")
    with b:
        st.subheader("Imperial College, Report 9 (16-mar-2020)")
        st.write("Ferguson et al. (2020) evaluaron intervenciones no farmacéuticas con una **microsimulación basada en individuos**, "
                 "no con el modelo SIR clásico. Sus resultados se presentaron como salidas ilustrativas bajo supuestos, no como pronóstico.")
        st.subheader("El modelo SIR")
        st.write("Kermack y McKendrick (1927) dividen una población cerrada en **S**usceptibles, **I**nfectados y **R**ecuperados. "
                 "Aquí se usa como **modelo simplificado** para estudiar un problema equivalente, no para reproducir el estudio de Imperial.")
    st.subheader("Qué puede hacer el simulador")
    st.markdown("- Resolver el sistema SIR de la investigación y reproducir sus cifras.\n- Cambiar N, I₀, R inicial, β, γ y una intervención.\n"
                "- Comparar escenarios, ver Rₑ(t), estadísticas y una interpretación automática.\n- Descargar los resultados en CSV.")
    st.warning("**Alcances y límites.** Herramienta educativa con población homogénea, sin incubación, edades, reinfección ni demografía. "
               "Los resultados son simulaciones con parámetros hipotéticos, **no** predicciones ni diagnóstico médico.")
    st.subheader("Contexto histórico verificable")
    st.markdown(tag("obs"), unsafe_allow_html=True)
    ref = pd.read_csv(ROOT / "data" / "covid_reference.csv")
    st.dataframe(ref.rename(columns={"date": "fecha", "event": "hecho", "type": "tipo", "source": "fuente"}),
                 hide_index=True, use_container_width=True,
                 column_config={"fuente": st.column_config.LinkColumn("fuente")})
    with st.expander("Opcional: cargar el CSV oficial de la OMS y graficar casos confirmados reales"):
        st.caption("Descargue «WHO-COVID-19-global-data.csv» desde data.who.int y cárguelo aquí. Los datos cargados se muestran "
                   "separados de las simulaciones: los casos confirmados no son equivalentes a los infectados activos I(t) del modelo "
                   "(subregistro, retrasos de notificación, pruebas disponibles).")
        up = st.file_uploader("CSV de la OMS", type="csv")
        if up is not None:
            try:
                d = pd.read_csv(up, parse_dates=["Date_reported"])
                country = st.selectbox("País", sorted(d["Country"].dropna().unique()))
                d = d[d["Country"] == country]
                fig = plots.go.Figure(); fig.add_scatter(x=d["Date_reported"], y=d["New_cases"], name="Casos confirmados nuevos")
                st.markdown(tag("obs"), unsafe_allow_html=True)
                st.plotly_chart(plots._layout(fig, f"Casos confirmados nuevos – {country} (OMS, archivo cargado)", "Casos", "Fecha"), use_container_width=True)
            except Exception as e:  # malformed file
                st.error(f"No se pudo leer el archivo (se esperan las columnas Date_reported, Country, New_cases): {e}")


def sec_math():
    st.title("B · Fundamento matemático")
    howto("Cada ecuación se explica por el flujo de personas entre compartimentos. Seleccione una pestaña para ver una variable o el resultado clave.")
    st.latex(r"\frac{dS}{dt}=-\beta\frac{SI}{N},\qquad \frac{dI}{dt}=\beta\frac{SI}{N}-\gamma I,\qquad \frac{dR}{dt}=\gamma I")
    st.caption("Con β(t) constante por tramos en el escenario con intervención. N = S + I + R es constante.")
    t1, t2, t3, t4, t5 = st.tabs(["Variables", "Parámetros", "Deducción", "R₀ y Rₑ", "Pico"])
    with t1:
        st.table(pd.DataFrame({"Símbolo": ["S(t)", "I(t)", "R(t)", "N"], "Significado": [
            "Susceptibles: pueden contagiarse", "Infectados: transmiten la enfermedad",
            "Recuperados o retirados de la transmisión", "Población total (constante)"],
            "Unidad": ["personas"] * 4, "Tipo": ["función de t"] * 3 + ["parámetro"]}))
    with t2:
        st.table(pd.DataFrame({"Símbolo": ["β", "γ", "D = 1/γ", "R₀", "Rₑ(t)"], "Significado": [
            "Contactos efectivos por infectado y por día", "Tasa efectiva de salida del estado infeccioso",
            "Duración media del periodo infeccioso (efectivo, no clínico)", "Número reproductivo básico", "Número reproductivo efectivo"],
            "Unidad": ["día⁻¹", "día⁻¹", "días", "adimensional", "adimensional"]}))
    with t3:
        st.markdown("""
**Contagio.** Un infectado tiene c contactos/día; la fracción S/N es con susceptibles y p la probabilidad de transmisión. Con β = c·p,
los nuevos contagios por día son (β·I)(S/N) = βSI/N: el producto SI aparece porque cada par susceptible–infectado es un contacto posible; se divide entre N para que β conserve el significado de contactos por día.

**Recuperación.** Con probabilidad γΔt de salir en Δt, la salida total es γIΔt y el tiempo medio en I es ∫tγe^{-γt}dt = 1/γ.

**Balance por compartimento.** ΔS = −βSIΔt/N; ΔI = βSIΔt/N − γIΔt; ΔR = γIΔt. Dividiendo entre Δt y haciendo Δt→0 se obtienen las tres EDO.
La suma de derivadas es cero ⇒ S + I + R = N.""")
    with t4:
        st.latex(r"R_0=\frac{\beta}{\gamma},\qquad R_e(t)=R_0\frac{S(t)}{N}")
        st.markdown("- **R₀ > 1:** cada infectado genera más de un caso y la epidemia crece (I ≈ I₀e^{(β−γ)t} al inicio).\n"
                    "- **R₀ < 1:** el brote se extingue.\n- **R₀ = 1:** valor umbral.\n"
                    "- Rₑ(t) disminuye porque S(t) disminuye.")
        r0 = st.slider("Explore R₀", 0.2, 5.0, 2.5, 0.1)
        st.info("Crecimiento inicial: " + (f"r = γ(R₀−1) = {(r0-1)/RESEARCH_D:.3f} día⁻¹; duplicación ≈ {0.693/((r0-1)/RESEARCH_D):.1f} días." if r0 > 1
                else "I(t) decrece; no hay epidemia."))
    with t5:
        st.latex(r"\frac{dI}{dt}=I\left(\frac{\beta S}{N}-\gamma\right)=0\;\Rightarrow\; S=\frac{\gamma N}{\beta}\;\Leftrightarrow\;R_e=1")
        st.write("Antes del pico Rₑ > 1 (I crece); después Rₑ < 1 (I decrece). El pico no es el final: S sigue bajando. "
                 "La integral primera da I_max = I₀ + S₀ − (N/R₀)[1 + ln(R₀S₀/N)].")


def sec_example():
    st.title("C · Ejemplo de la investigación")
    howto("Reproduce exactamente el problema del documento: población ficticia, parámetros didácticos y un solo cambio de β en un día fijo.")
    st.markdown(tag("hyp") + tag("sim"), unsafe_allow_html=True)
    p0, p1 = research_parameters(False), research_parameters(True)
    st.table(pd.DataFrame({"Dato": ["N", "S(0), I(0), R(0)", "D → γ = 1/D", "R₀ → β₀ = R₀γ", "β₁ = β₀(1−p), p", "t_c", "T"],
                           "Valor": ["100,000", "99,990 · 10 · 0", f"{RESEARCH_D:g} días → {p0.gamma:g} día⁻¹",
                                     f"{RESEARCH_R0:g} → {p0.beta0:g} día⁻¹", f"{p1.beta1:g} día⁻¹, p = {RESEARCH_REDUCTION:.0%}",
                                     f"{RESEARCH_TC:g} días", f"{RESEARCH_T:g} días"]}))
    (b, sb), (i, si) = run(key(p0)), run(key(p1))
    t1, t2, t3 = st.tabs(["Resultados", "Tablas", "Euler y validación"])
    with t1:
        cmp_ = pd.DataFrame({"Magnitud": ["Pico de infectados", "Día del pico", "Susceptibles finales", "Recuperados finales",
                                          "Infectados alguna vez (R+I)", "Rₑ final"],
                             "Sin intervención": [f"{sb['I_max']:,.0f}", f"{sb['t_peak']:.1f}", f"{sb['S_end']:,.0f}", f"{sb['R_end']:,.0f}",
                                                  f"{sb['ever_infected_pct']:.1f} %", f"{sb['Re_end']:.3f}"],
                             "Con intervención": [f"{si['I_max']:,.0f}", f"{si['t_peak']:.1f}", f"{si['S_end']:,.0f}", f"{si['R_end']:,.0f}",
                                                  f"{si['ever_infected_pct']:.1f} %", f"{si['Re_end']:.3f}"]})
        st.table(cmp_)
        c1, c2 = st.columns(2)
        c1.plotly_chart(plots.fig_compartments(b, "Sin intervención"), use_container_width=True)
        c2.plotly_chart(plots.fig_compartments(i, "Con intervención (t_c = 30)", tc=30), use_container_width=True)
        st.plotly_chart(plots.fig_compare_infected(b, i, tc=30), use_container_width=True)
        for line in generate_interpretation(sb, si, p1):
            st.markdown(f"- {line}")
        st.caption(f"Verificación analítica: I_max teórico = {analytic_peak(p0.S0, p0.I0, p0.N, p0.beta0, p0.gamma):,.1f}; "
                   f"S(∞) teórico = {analytic_final_size(p0.S0, p0.I0, p0.N, p0.beta0, p0.gamma):,.2f}.")
    with t2:
        st.write("Evolución en días seleccionados (SciPy RK45, rtol = 10⁻¹⁰).")
        days = [0, 10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 150, 200, 365]
        for name, d in (("Sin intervención", b), ("Con intervención", i)):
            st.markdown(f"**{name}**")
            st.dataframe(daily(d).query("t in @days")[["t", "S", "I", "R", "Re"]].round(1), hide_index=True, use_container_width=True)
    with t3:
        st.write("Dos iteraciones de Euler a mano (h = 1 día):")
        st.dataframe(euler_manual_table(p0, 2).round(6), hide_index=True, use_container_width=True)
        conv = euler_convergence(p0)
        st.dataframe(conv.round(3), hide_index=True)
        st.plotly_chart(plots.fig_methods(solve_euler(p0, 1.0), solve_euler(p0, 0.1), solve_rk4(p0, 0.1), b), use_container_width=True)
        st.plotly_chart(plots.fig_euler_error(conv), use_container_width=True)
        st.caption("El error de Euler disminuye aproximadamente de forma lineal con h (método de orden 1); RK4 y SciPy coinciden con la referencia.")


def init_state():
    d = dict(N=RESEARCH_N, I0=RESEARCH_I0, Rinit=RESEARCH_R_INIT, mode="D (días)", D=RESEARCH_D, gamma=1 / RESEARCH_D,
             beta=RESEARCH_R0 / RESEARCH_D, T=int(RESEARCH_T), on=True, tc=int(RESEARCH_TC), pct=int(RESEARCH_REDUCTION * 100))
    for k, v in d.items():
        st.session_state.setdefault(f"u_{k}", v)


def reset_state():
    for k in [k for k in st.session_state if k.startswith("u_")]:
        del st.session_state[k]


def sec_custom():
    st.title("D · Simulador personalizado")
    howto("Modifique los controles de la izquierda; las gráficas y estadísticas se recalculan solas. Con la intervención activa se compara con el escenario sin ella.")
    init_state()
    ss = st.session_state
    with st.sidebar:
        st.markdown("---"); st.subheader("Parámetros")
        st.button("↺ Restaurar ejemplo de la investigación", on_click=reset_state, use_container_width=True)
        st.number_input("Población total N", 1, 10**9, key="u_N", step=1000)
        st.number_input("Infectados iniciales I₀", 0, 10**9, key="u_I0")
        st.number_input("Recuperados iniciales R(0)", 0, 10**9, key="u_Rinit")
        S0 = ss.u_N - ss.u_I0 - ss.u_Rinit
        st.caption(f"S₀ = N − I₀ − R(0) = **{S0:,}**")
        ss.u_mode = st.radio("Definir recuperación por", ["D (días)", "γ (día⁻¹)"], index=0 if ss.u_mode.startswith("D") else 1, horizontal=True)
        if ss.u_mode.startswith("D"):
            st.number_input("Duración infecciosa D (días)", 0.5, 365.0, key="u_D", step=0.5)
            gamma = 1.0 / ss.u_D
        else:
            st.number_input("Tasa de recuperación γ (día⁻¹)", 0.002, 2.0, key="u_gamma", step=0.01, format="%.4f")
            gamma = ss.u_gamma
        st.caption(f"γ = {gamma:.4f} día⁻¹ · D = {1 / gamma:.2f} días")
        st.number_input("Tasa de transmisión β (día⁻¹)", 0.001, 5.0, key="u_beta", step=0.01, format="%.4f")
        st.caption(f"R₀ = β/γ = **{ss.u_beta / gamma:.2f}**")
        st.number_input("Tiempo de simulación T (días)", 10, 3650, key="u_T", step=10)
        st.toggle("Activar intervención", key="u_on")
        if ss.u_on:
            st.slider("Día de inicio t_c", 0, int(ss.u_T), key="u_tc") if ss.u_tc <= ss.u_T else ss.__setitem__("u_tc", int(ss.u_T))
            st.slider("Reducción de transmisión p (%)", 0, 95, key="u_pct")
            st.caption(f"β₁ = β₀(1−p) = {ss.u_beta * (1 - ss.u_pct / 100):.4f} día⁻¹")
    p = SIRParameters(N=ss.u_N, I0=ss.u_I0, R_init=ss.u_Rinit, gamma=gamma, beta0=ss.u_beta, T=float(ss.u_T),
                      intervention=bool(ss.u_on), tc=float(ss.u_tc), p=ss.u_pct / 100)
    try:
        p.validate()
        base_p = p.with_intervention(False)
        base, sb = run(key(base_p))
        cur, sc = (run(key(p)) if p.intervention else (base, sb))
    except ParameterError as e:
        st.error(str(e)); return
    except Exception as e:
        st.error(f"Error numérico: {e}"); return
    st.markdown(tag("sim") + tag("hyp"), unsafe_allow_html=True)
    sec_results(p, base, sb, cur, sc)


def sec_results(p, base, sb, cur, sc):
    st.header("E · Resultados y análisis automático")
    stats_panel(sc, p, cur)
    st.subheader("Interpretación")
    for line in generate_interpretation(sb, sc if p.intervention else None, p):
        st.markdown(f"- {line}")
    with st.expander("Recomendaciones generales de prevención"):
        for r in GENERAL_RECOMMENDATIONS:
            st.markdown(f"- {r}")
    st.subheader("Gráficas")
    tc = p.tc if p.intervention else None
    t = st.tabs(["S, I, R", "Comparación", "Rₑ(t)", "Pico", "% población"])
    with t[0]:
        st.plotly_chart(plots.fig_compartments(cur, tc=tc), use_container_width=True)
    with t[1]:
        if p.intervention:
            st.plotly_chart(plots.fig_compare_infected(base, cur, tc=tc), use_container_width=True)
        else:
            st.info("Active la intervención en el panel lateral para comparar escenarios.")
    with t[2]:
        st.plotly_chart(plots.fig_Re(base, cur if p.intervention else None, tc=tc), use_container_width=True)
    with t[3]:
        st.plotly_chart(plots.fig_peak_bars(sb, sc if p.intervention else None), use_container_width=True)
    with t[4]:
        st.plotly_chart(plots.fig_percent(cur, p.N), use_container_width=True)
    st.subheader("Datos y descarga")
    out = daily(cur)[["t", "S", "I", "R", "beta", "Re"]].round(4)
    st.dataframe(out, hide_index=True, use_container_width=True, height=240)
    st.download_button("⬇ Descargar CSV (días enteros)", out.to_csv(index=False).encode("utf-8"), "simulacion_sir.csv", "text/csv")
    st.caption(f"Verificación: máx|S+I+R−N| = {sc['max_conservation_error']:.2e} · mínimo de compartimentos = {sc['min_compartment']:.2e}")
    if sc["I_max"] / p.N * 100 > 0:
        st.caption(f"Días con I(t) > 10 % de N: {days_above(cur, 0.10 * p.N):.0f}")


NAV = {"A · Introducción": sec_intro, "B · Fundamento matemático": sec_math, "C · Ejemplo de la investigación": sec_example,
       "D/E · Simulador y resultados": sec_custom}

with st.sidebar:
    st.markdown("### 📈 Simulador SIR")
    page = st.radio("Sección", list(NAV), label_visibility="collapsed")
NAV[page]()
st.markdown("<p class='note'>Simulación educativa con parámetros hipotéticos; no es una predicción epidemiológica ni una herramienta de diagnóstico. "
            "Modelo: Kermack & McKendrick (1927).</p>", unsafe_allow_html=True)
