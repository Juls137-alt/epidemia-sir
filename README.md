# Simulador epidemiológico SIR (epidemia-sir)

Aplicación educativa en Streamlit que resuelve el mismo sistema de EDO de la investigación
*«Modelación matemática de la propagación de epidemias mediante ecuaciones diferenciales: aplicación del modelo SIR al COVID-19»*.

## Fundamento matemático
```
dS/dt = -β(t) S I / N      dI/dt = β(t) S I / N - γ I      dR/dt = γ I
R₀ = β/γ     Rₑ(t) = β(t) S(t) / (γ N)     pico: S = γN/β  (Rₑ = 1)
β(t) = β₀ (t < t_c),  β₁ = β₀(1-p) (t ≥ t_c)
```
Ejemplo de la investigación: N = 100 000, S(0) = 99 990, I(0) = 10, R(0) = 0, D = 10 d (γ = 0.1 d⁻¹), R₀ = 2.5 (β₀ = 0.25 d⁻¹), t_c = 30, p = 50 %, T = 365.
Resultados: pico 23 352 (día 64.1) sin intervención; 2 743 (día 115.7) con intervención.

## Tecnologías
Python ≥ 3.11 · Streamlit · NumPy · SciPy (`solve_ivp`, RK45) · Pandas · Plotly. Euler y RK4 están implementados en `model/sir_model.py`.

## Estructura
```
app.py                 interfaz (secciones A–E)
plots.py               figuras Plotly compartidas
make_figures.py        genera figures/*.png de la investigación
model/parameters.py    parámetros, ejemplo de la investigación, validación
model/sir_model.py     ecuaciones y solvers (SciPy, Euler, RK4)
model/analysis.py      estadísticas, resultados analíticos, interpretación automática
data/covid_reference.csv  hitos históricos verificables con fuente
assets/styles.css      estilos
tests/                 pruebas del núcleo y de la interfaz
```

## Instalación y ejecución local
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
pytest -q
python make_figures.py      # opcional: regenera las figuras
```

## Secciones de la app
A Introducción y contexto · B Fundamento matemático · C Ejemplo de la investigación (Euler manual, comparación de métodos) ·
D Simulador personalizado (N, I₀, R(0), β, γ/D, T, intervención, restaurar ejemplo, CSV) · E Estadísticas, gráficas e interpretación automática basada en reglas.

## Limitaciones
Población homogénea y cerrada, sin incubación, edades, asintomáticos, reinfección ni demografía; parámetros constantes por tramos. Es una **simulación con parámetros hipotéticos, no una predicción** ni una herramienta de diagnóstico. Los casos confirmados reales no equivalen a los infectados activos I(t). Imperial College (Report 9) usó microsimulación individual, no el SIR clásico.

## Fuentes
Kermack & McKendrick (1927) https://doi.org/10.1098/rspa.1927.0118 · Ferguson et al. (2020) https://doi.org/10.25561/77482 ·
OMS (2020, 11 de marzo) · Virtanen et al. (2020) https://doi.org/10.1038/s41592-019-0686-2 · Hethcote (2000) https://doi.org/10.1137/S0036144500371907.

## Despliegue
Enlace: _pendiente — se agregará cuando la app se publique en Streamlit Community Cloud._
