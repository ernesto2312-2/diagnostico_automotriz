"""Pruebas de la aplicación Streamlit sin navegador (AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data.loader import PROJECT_ROOT
from src.interface.services.model_service import METHODS


APP_PATH = PROJECT_ROOT / "src" / "interface" / "app.py"


def new_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    return app


def click_named(app: AppTest, label: str) -> None:
    matches = [button for button in app.button if button.label == label]
    assert matches, f"No se encontró el botón {label!r}"
    matches[0].click()
    app.run()


def go_to_diagnosis(app: AppTest) -> None:
    matches = [button for button in app.sidebar.button if button.label == "Diagnóstico"]
    assert matches
    matches[0].click()
    app.run()


def result_heading(app: AppTest) -> str | None:
    for markdown in app.markdown:
        if markdown.value.startswith("### "):
            return markdown.value
    return None


def test_app_starts_on_home_page():
    app = new_app()
    assert not app.exception
    assert any("Asistente de prediagnóstico" in title.value for title in app.title)
    assert any("Comenzar un diagnóstico" in button.label for button in app.button)


def test_home_button_opens_diagnosis_with_30_symptoms():
    app = new_app()
    click_named(app, "Comenzar un diagnóstico")

    assert not app.exception
    assert len(app.checkbox) == 30
    assert len(app.radio) >= 1
    assert app.radio[0].options == list(METHODS)


@pytest.mark.parametrize("page_label,expected_title", [
    ("Evaluación", "Evaluación histórica"),
    ("Información", "Información del sistema"),
    ("Resultado", "Resultado del prediagnóstico"),
])
def test_secondary_pages_render_without_errors(page_label, expected_title):
    app = new_app()
    matches = [button for button in app.sidebar.button if button.label == page_label]
    matches[0].click()
    app.run()

    assert not app.exception
    assert any(expected_title in title.value for title in app.title)


def test_random_forest_form_validates_empty_selection():
    app = new_app()
    go_to_diagnosis(app)

    app.form_submit_button[0].set_value(True)
    app.run()

    assert not app.exception
    assert any("al menos un síntoma" in error.value for error in app.error)
    assert result_heading(app) is None


def test_random_forest_produces_one_prediagnostic_and_records_confirmation():
    app = new_app()
    go_to_diagnosis(app)

    app.checkbox[0].set_value(True)
    app.form_submit_button[0].set_value(True)
    app.run()

    assert not app.exception
    heading = result_heading(app)
    assert heading is not None
    assert any("prediagnóstico orientativo" in warning.value for warning in app.warning)
    assert any("Resultado de la revisión" in radio.label for radio in app.radio)

    opinion = next(radio for radio in app.radio if radio.label == "Resultado de la revisión")
    opinion.set_value("El mecánico confirma")
    app.run()
    click_named(app, "Registrar comprobación")

    assert not app.exception
    assert any("confirmó el prediagnóstico" in success.value for success in app.success)


def test_q_learning_asks_questions_and_emits_one_prediagnostic():
    app = new_app()
    go_to_diagnosis(app)
    app.radio[0].set_value("Q-Learning")
    app.run()

    assert not app.exception
    assert any("Presenta" in info.value for info in app.info)
    assert any(button.label == "Sí, lo presenta" for button in app.button)

    for _ in range(12):
        yes = [button for button in app.button if button.label == "Sí, lo presenta"]
        if yes:
            yes[0].click()
            app.run()
            continue
        emit = [button for button in app.button if button.label == "Ver prediagnóstico"]
        if emit:
            emit[0].click()
            app.run()
            break
        break

    assert not app.exception
    heading = result_heading(app)
    assert heading is not None
    assert any("Método utilizado" in markdown.value for markdown in app.markdown)


def test_new_diagnosis_clears_previous_result_and_keeps_method():
    app = new_app()
    go_to_diagnosis(app)
    app.checkbox[0].set_value(True)
    app.form_submit_button[0].set_value(True)
    app.run()

    assert result_heading(app) is not None
    click_named(app, "Iniciar un nuevo diagnóstico")

    assert not app.exception
    assert result_heading(app) is None
    assert len(app.checkbox) == 30


def test_selection_of_method_changes_the_flow():
    app = new_app()
    go_to_diagnosis(app)

    assert len(app.checkbox) == 30
    app.radio[0].set_value("Q-Learning")
    app.run()

    assert not app.exception
    assert len(app.checkbox) == 0
    assert any(button.label == "Sí, lo presenta" for button in app.button)


def test_evaluation_page_uses_historical_reports_without_retraining():
    app = new_app()
    matches = [button for button in app.sidebar.button if button.label == "Evaluación"]
    matches[0].click()
    app.run()

    assert not app.exception
    assert any("no se reentrena" in caption.value.lower() for caption in app.caption)
    assert len(app.dataframe) >= 1


def test_app_file_is_located_inside_the_interface_package():
    assert APP_PATH.is_file()
    assert APP_PATH.parent.name == "interface"
    assert (APP_PATH.parent / "services" / "model_service.py").is_file()
