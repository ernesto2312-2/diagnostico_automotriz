"""Gestión explícita del estado de Streamlit de cada diagnóstico.

Las funciones aceptan un diccionario ``state`` para poder probarse sin
navegador. En la aplicación se usa ``st.session_state`` por defecto.

La confirmación del mecánico se guarda solo en memoria de la sesión actual:
nunca se escribe en los CSV, no se usa para reentrenar y no altera resultados
de etapas anteriores.
"""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Sequence

import streamlit as st

from .model_service import (
    METHOD_Q_LEARNING,
    METHOD_RANDOM_FOREST,
    METHODS,
    get_catalogs,
    symptom_labels,
)


class SessionKeys:
    """Claves canónicas del estado de la interfaz."""

    NAVIGATION = "navigation"
    METHOD = "diagnosis_method"
    DIAGNOSIS_ID = "diagnosis_id"
    Q_SESSION = "q_interaction_session"
    RESULT = "diagnosis_result"
    MECHANIC = "mechanic_confirmation"


PAGES: tuple[str, ...] = ("Inicio", "Diagnóstico", "Resultado", "Evaluación", "Información")
HOME_PAGE = PAGES[0]
DIAGNOSIS_PAGE = PAGES[1]
RESULTS_PAGE = PAGES[2]

DEFAULT_NAVIGATION = HOME_PAGE


class SessionServiceError(ValueError):
    """La acción solicitada no es válida para el estado actual."""


def current_state(state: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    """Estado de Streamlit, o el diccionario recibido en pruebas."""

    return state if state is not None else st.session_state


def initialize_session(state: MutableMapping[str, Any] | None = None) -> None:
    """Crea las claves iniciales sin borrar una sesión en curso."""

    resolved = current_state(state)
    defaults = {
        SessionKeys.NAVIGATION: DEFAULT_NAVIGATION,
        SessionKeys.METHOD: METHOD_RANDOM_FOREST,
        SessionKeys.DIAGNOSIS_ID: 0,
        SessionKeys.Q_SESSION: None,
        SessionKeys.RESULT: None,
        SessionKeys.MECHANIC: None,
    }
    for key, value in defaults.items():
        if key not in resolved:
            resolved[key] = value


def diagnosis_id(state: MutableMapping[str, Any] | None = None) -> int:
    resolved = current_state(state)
    initialize_session(resolved)
    return int(resolved[SessionKeys.DIAGNOSIS_ID])


def current_method(state: MutableMapping[str, Any] | None = None) -> str:
    resolved = current_state(state)
    initialize_session(resolved)
    return str(resolved[SessionKeys.METHOD])


def current_page(state: MutableMapping[str, Any] | None = None) -> str:
    resolved = current_state(state)
    initialize_session(resolved)
    return str(resolved[SessionKeys.NAVIGATION])


def go_to_page(page: str, state: MutableMapping[str, Any] | None = None) -> None:
    if page not in PAGES:
        raise SessionServiceError(f"Página desconocida: {page!r}")
    current_state(state)[SessionKeys.NAVIGATION] = page


def reset_diagnosis(state: MutableMapping[str, Any] | None = None) -> None:
    """Limpia toda la entrevista anterior, conservando el método elegido."""

    resolved = current_state(state)
    initialize_session(resolved)
    resolved[SessionKeys.DIAGNOSIS_ID] = int(resolved[SessionKeys.DIAGNOSIS_ID]) + 1
    resolved[SessionKeys.Q_SESSION] = None
    resolved[SessionKeys.RESULT] = None
    resolved[SessionKeys.MECHANIC] = None
    resolved[SessionKeys.NAVIGATION] = DIAGNOSIS_PAGE


def select_method(
    method: str, state: MutableMapping[str, Any] | None = None
) -> None:
    """Cambia de modalidad y descarta resultados de la modalidad anterior."""

    if method not in METHODS:
        raise SessionServiceError(f"Método desconocido: {method!r}")
    resolved = current_state(state)
    initialize_session(resolved)
    if str(resolved[SessionKeys.METHOD]) != method:
        reset_diagnosis(resolved)
        resolved[SessionKeys.METHOD] = method


def set_result(result: dict[str, Any], state: MutableMapping[str, Any] | None = None) -> None:
    """Guarda el único prediagnóstico de la sesión."""

    if not isinstance(result, dict) or not result.get("diagnosis"):
        raise SessionServiceError("El resultado debe contener una avería")
    if result.get("method") not in METHODS:
        raise SessionServiceError("El resultado debe indicar un método válido")
    resolved = current_state(state)
    initialize_session(resolved)
    result["diagnosis_id"] = int(resolved[SessionKeys.DIAGNOSIS_ID])
    resolved[SessionKeys.RESULT] = dict(result)
    resolved[SessionKeys.MECHANIC] = None


def get_result(state: MutableMapping[str, Any] | None = None) -> dict[str, Any] | None:
    resolved = current_state(state)
    initialize_session(resolved)
    value = resolved[SessionKeys.RESULT]
    return dict(value) if isinstance(value, dict) else None


def get_q_session(state: MutableMapping[str, Any] | None = None) -> Any:
    resolved = current_state(state)
    initialize_session(resolved)
    return resolved[SessionKeys.Q_SESSION]


def set_q_session(session: Any, state: MutableMapping[str, Any] | None = None) -> None:
    current_state(state)[SessionKeys.Q_SESSION] = session


def start_new_random_forest_result(
    diagnosis: str,
    method: str,
    *,
    symptoms_present: Sequence[str] = (),
    probabilities: Mapping[str, float] | None = None,
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye y guarda el resultado de Random Forest."""

    resolved = current_state(state)
    labels = symptom_labels()
    result = {
        "method": method,
        "diagnosis": str(diagnosis),
        "symptoms": [
            {
                "variable": variable,
                "symptom": labels.get(variable, variable),
                "present": True,
            }
            for variable in symptoms_present
        ],
        "probabilities": dict(probabilities or {}),
        "questions": 0,
    }
    set_result(result, resolved)
    return get_result(resolved) or result


def start_new_q_result(
    session: Any,
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye y guarda el resultado de la entrevista Q-Learning."""

    resolved = current_state(state)
    result = {
        "method": METHOD_Q_LEARNING,
        "diagnosis": str(session.diagnosis),
        "symptoms": session.answered_summary(get_catalogs()),
        "probabilities": {},
        "questions": int(session.questions_asked),
    }
    set_result(result, resolved)
    return get_result(resolved) or result


def record_mechanic_confirmation(
    confirmed: bool,
    final_diagnosis: str | None = None,
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Registra la comprobación del mecánico solo en la sesión actual."""

    if not isinstance(confirmed, bool):
        raise SessionServiceError("La confirmación debe ser booleana")
    diagnosis = str(final_diagnosis).strip() if final_diagnosis is not None else ""
    result = get_result(state)
    if result is None:
        raise SessionServiceError("Todavía no hay un prediagnóstico que comprobar")

    if confirmed:
        diagnosis = str(result["diagnosis"])
    elif not diagnosis:
        raise SessionServiceError(
            "Si el mecánico no confirma, indique la avería finalmente identificada"
        )

    record = {
        "confirmed": bool(confirmed),
        "final_diagnosis": diagnosis,
        "predicted_diagnosis": str(result["diagnosis"]),
    }
    current_state(state)[SessionKeys.MECHANIC] = record
    return record


def get_mechanic_confirmation(
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    resolved = current_state(state)
    initialize_session(resolved)
    value = resolved[SessionKeys.MECHANIC]
    return dict(value) if isinstance(value, dict) else None


def submit_q_answer(
    positive: bool, state: MutableMapping[str, Any] | None = None
) -> None:
    """Callback de los botones de respuesta de la interfaz."""

    resolved = current_state(state)
    session = get_q_session(resolved)
    if session is None:
        raise SessionServiceError("No hay una entrevista Q-Learning activa")
    session.submit_answer(bool(positive))


def emit_q_diagnosis(state: MutableMapping[str, Any] | None = None) -> None:
    """Callback que cierra la entrevista y guarda el prediagnóstico único."""

    resolved = current_state(state)
    session = get_q_session(resolved)
    if session is None:
        raise SessionServiceError("No hay una entrevista Q-Learning activa")
    session.emit_diagnosis()
    start_new_q_result(session, resolved)
