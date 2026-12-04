"""Página de diagnóstico: selección de método y flujo correspondiente."""

from __future__ import annotations

import streamlit as st

from ..components.diagnosis_result import render_result
from ..components.question_panel import render_question_panel
from ..components.symptom_form import render_symptom_form
from ..services.model_service import (
    METHODS,
    METHOD_Q_LEARNING,
    METHOD_RANDOM_FOREST,
    get_catalogs,
    predict_with_random_forest,
    start_q_interaction,
)
from ..services.session_service import (
    RESULTS_PAGE,
    current_method,
    diagnosis_id,
    get_q_session,
    get_result,
    go_to_page,
    initialize_session,
    select_method,
    set_q_session,
    start_new_random_forest_result,
)


def render_diagnosis() -> None:
    """Dibuja el selector de modalidad y ejecuta la modalidad elegida."""

    initialize_session()
    version = diagnosis_id()
    method = current_method()

    st.title("Diagnóstico del vehículo")
    method_key = f"method_selector_{version}"
    selected_method = st.radio(
        "Seleccione la forma de análisis",
        METHODS,
        index=METHODS.index(method) if method in METHODS else 0,
        key=method_key,
        on_change=_on_method_change,
        args=(method_key,),
    )
    _render_method_description(str(selected_method))

    if selected_method == METHOD_RANDOM_FOREST:
        _render_random_forest_flow(version)
    elif selected_method == METHOD_Q_LEARNING:
        _render_q_learning_flow(version)

    if get_result() is not None:
        st.write("")
        st.button("Ir a la pantalla de resultados", on_click=go_to_page, args=(RESULTS_PAGE,))


def _on_method_change(method_key: str) -> None:
    select_method(str(st.session_state[method_key]))


def _render_method_description(method: str) -> None:
    if method == METHOD_RANDOM_FOREST:
        st.caption(
            "Analiza los síntomas proporcionados y utiliza un modelo previamente "
            "entrenado para identificar la avería más probable."
        )
    else:
        st.caption(
            "Aprende mediante recompensas y penalizaciones. Realiza preguntas "
            "progresivas sobre los síntomas para decidir qué prediagnóstico emitir."
        )


def _render_random_forest_flow(version: int) -> None:
    try:
        catalogs = get_catalogs()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"No se pudo cargar el catálogo de síntomas: {exc}")
        return
    submitted, selected = render_symptom_form(catalogs, version)
    if not submitted:
        return
    try:
        prediction = predict_with_random_forest(selected)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"No se pudo realizar el prediagnóstico: {exc}")
        return

    start_new_random_forest_result(
        prediction.diagnosis,
        METHOD_RANDOM_FOREST,
        symptoms_present=prediction.symptoms_present,
        probabilities=prediction.probabilities,
    )
    go_to_page(RESULTS_PAGE)
    st.success("Prediagnóstico preparado. Un mecánico debe comprobarlo.")
    render_result()


def _render_q_learning_flow(version: int) -> None:
    session = get_q_session()
    if session is None:
        try:
            session = start_q_interaction(seed=42 + version)
        except (ValueError, OSError, KeyError) as exc:
            st.error(f"No se pudo iniciar el asistente de preguntas: {exc}")
            return
        set_q_session(session)

    render_question_panel(session)
    if session.finished:
        go_to_page(RESULTS_PAGE)
        render_result()
