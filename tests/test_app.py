"""Smoke test of the Streamlit UI (no exceptions, key numbers displayed)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")

@pytest.mark.parametrize("page", ["A · Introducción", "B · Fundamento matemático",
                                  "C · Ejemplo de la investigación", "D/E · Simulador y resultados"])
def test_pages_run(page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception

def test_example_matches_paper():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("C · Ejemplo de la investigación").run()
    text = " ".join(str(t.value) for t in at.table)
    assert "23,352" in text and "2,743" in text and "10,734" in text and "60,917" in text

def test_custom_invalid_input_shows_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("D/E · Simulador y resultados").run()
    at.sidebar.number_input(key="u_I0").set_value(200000).run()
    assert at.error and not at.exception
