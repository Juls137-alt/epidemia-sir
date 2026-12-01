"""Generate the figures of the paper from the same model used by the app -> figures/*.png"""
import pathlib
import plotly.io as pio
from model.parameters import research_parameters, SIRParameters
from model.sir_model import solve_scipy, solve_euler, solve_rk4
from model.analysis import summarize, euler_convergence
import plots

OUT = pathlib.Path(__file__).parent / "figures"; OUT.mkdir(exist_ok=True)
p0, p1 = research_parameters(False), research_parameters(True)
b, i = solve_scipy(p0), solve_scipy(p1)
sb, si = summarize(b, p0), summarize(i, p1)

figs = {
    "fig1_escenario_sin_intervencion": plots.fig_compartments(b, "Escenario 1 – sin intervención (β = 0.25, γ = 0.1)"),
    "fig2_escenario_con_intervencion": plots.fig_compartments(i, "Escenario 2 – β: 0.25 → 0.125 en t_c = 30", tc=30),
    "fig3_comparacion_infectados": plots.fig_compare_infected(b, i, tc=30),
    "fig4_comparacion_S_R": plots.fig_compare_compartments(b, i, tc=30),
    "fig5_Re": plots.fig_Re(b, i, tc=30),
    "fig6_picos": plots.fig_peak_bars(sb, si),
    "fig7_porcentual_con_intervencion": plots.fig_percent(i, p1.N),
    "fig8_metodos": plots.fig_methods(solve_euler(p0, 1.0), solve_euler(p0, 0.1), solve_rk4(p0, 0.1), b),
    "fig9_error_euler": plots.fig_euler_error(euler_convergence(p0, steps=(2, 1, 0.5, 0.25, 0.1, 0.05))),
    "fig10_plano_fases": plots.fig_phase(b, p0),
}
beta1s = {f"β₁ = {r:.3g}": solve_scipy(SIRParameters(intervention=True, p=1 - r / 0.25)) for r in (0.2, 0.15, 0.125)}
beta1s["sin intervención"] = b
figs["fig11_sensibilidad_beta1"] = plots.fig_sensitivity(beta1s)
tcs = {f"t_c = {d}": solve_scipy(SIRParameters(intervention=True, tc=float(d), p=0.5)) for d in (15, 30, 45)}
figs["fig12_sensibilidad_tc"] = plots.fig_sensitivity(tcs)

for name, f in figs.items():
    f.write_image(OUT / f"{name}.png", width=1100, height=f.layout.height or 420, scale=2)
    print("ok", name)
