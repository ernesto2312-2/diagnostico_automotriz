"""Presentación del prediagnóstico único y comprobación del mecánico."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ...supervised.random_forest import get_feature_importances
from ..services.model_service import (
    METHOD_RANDOM_FOREST,
    fault_systems,
    get_catalogs,
    get_random_forest,
)
from ..services.session_service import (
    get_mechanic_confirmation,
    get_result,
    record_mechanic_confirmation,
    reset_diagnosis,
)


CONFIRM_OPTIONS = ("Pendiente", "El mecánico confirma", "Es otra avería")


def render_result(state: Any | None = None) -> None:
    """Muestra el resultado de la sesión, si ya existe."""

    result = get_result(state)
    if result is None:
        st.info("Todavía no hay un prediagnóstico. Realice primero una diagnóstico.")
        return

    try:
        catalogs = get_catalogs()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"No se pudo cargar el catálogo de averías: {exc}")
        return
    systems = fault_systems(catalogs)
    diagnosis = str(result["diagnosis"])
    symptoms = result.get("symptoms", [])
    method = str(result.get("method", ""))
    version = int(result.get("diagnosis_id", 0))

    st.subheader("Prediagnóstico")
    with st.container(border=True):
        st.markdown(f"### {diagnosis}")
        st.write(f"**Sistema según el catálogo:** {systems.get(diagnosis, 'No disponible')}")
        st.write(f"**Método utilizado:** {method}")
        present = [item for item in symptoms if item.get("present")]
        st.write(
            f"**Síntomas considerados:** {len(present)} "
            + ("(ver detalle abajo)" if present else "(no se registraron síntomas presentes)")
        )
        st.warning(
            "Este resultado es un prediagnóstico orientativo basado en datos sintéticos. "
            "No confirma una reparación y debe ser comprobado por un mecánico."
        )

    with st.expander("Detalle de la información considerada", expanded=False):
        for item in symptoms:
            answer = "presente" if item.get("present") else "ausente"
            st.write(f"- {item.get('symptom', item.get('variable'))}: **{answer}**")
        if method == METHOD_RANDOM_FOREST:
            st.caption(
                "El modelo también calculó una distribución de votos por avería. "
                "No es una probabilidad clínica ni una garantía."
            )
            probabilities = result.get("probabilities", {})
            ordered = sorted(probabilities.items(), key=lambda pair: -float(pair[1]))[:5]
            for name, value in ordered:
                st.write(f"- {name}: {float(value):.1%} de los votos del modelo")

            st.caption(
                "Importancias del modelo (no son explicaciones causales). "
                "Las métricas históricas están en la sección Evaluación."
            )
            try:
                rf = get_random_forest()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.error(f"No se pudo cargar el modelo para mostrar importancias: {exc}")
                rf = None
            if rf is not None:
                importances = get_feature_importances(
                    rf.model, rf.feature_names
                ).head(10)
                chart_data = {
                    str(row.feature): float(row.importance)
                    for row in importances.itertuples(index=False)
                }
                st.bar_chart(chart_data)
        else:
            st.write(f"Preguntas respondidas: {int(result.get('questions', 0))}")

    _render_mechanic_confirmation(diagnosis, version, state)

    st.button(
        "Iniciar un nuevo diagnóstico",
        on_click=reset_diagnosis,
        args=(state,) if state is not None else (),
        key=f"new_diagnosis_{version}",
    )


def _render_mechanic_confirmation(diagnosis: str, version: int, state: Any | None) -> None:
    st.subheader("Comprobación del mecánico")
    st.caption(
        "Registre aquí si el mecánico coincide con el prediagnóstico. "
        "Este registro solo se conserva en la sesión actual y no entrena los modelos."
    )

    opinion_key = f"mechanic_opinion_{version}"
    final_key = f"mechanic_final_{version}"
    other_text_key = f"mechanic_other_text_{version}"

    opinion = st.radio(
        "Resultado de la revisión",
        CONFIRM_OPTIONS,
        key=opinion_key,
        horizontal=False,
    )

    final_diagnosis: str | None = None
    if opinion == "Es otra avería":
        try:
            catalogs = get_catalogs()
            class_names = catalogs.class_names
        except (OSError, ValueError, KeyError, TypeError):
            class_names = ()
        options = ("Seleccione la avería final",) + tuple(class_names)
        chosen = st.selectbox("Avería identificada por el mecánico", options, key=final_key)
        if chosen == options[0]:
            chosen = st.text_input("Otra avería (indíquela con sus palabras)", key=other_text_key)
        final_diagnosis = str(chosen).strip() if chosen and chosen != options[0] else None

    st.button(
        "Registrar comprobación",
        on_click=_on_register_confirmation,
        args=(opinion_key, final_key, state),
        key=f"register_mechanic_{version}",
    )

    record = get_mechanic_confirmation(state)
    if record is None:
        st.write("Comprobación: **pendiente**")
    elif record["confirmed"]:
        st.success("El mecánico confirmó el prediagnóstico.")
    else:
        st.info(f"El mecánico identificó otra avería: **{record['final_diagnosis']}**")


def _on_register_confirmation(
    opinion_key: str, final_key: str, state: Any | None
) -> None:
    from ..services.session_service import current_state

    resolved = state if state is not None else current_state()
    version = int(get_result(resolved).get("diagnosis_id", 0)) if get_result(resolved) else 0
    opinion = str(resolved.get(opinion_key, CONFIRM_OPTIONS[0]))
    final = resolved.get(final_key)
    if opinion == "El mecánico confirma":
        record_mechanic_confirmation(True, None, resolved)
    elif opinion == "Es otra avería":
        other_key = f"mechanic_other_text_{version}"
        final_text = str(final).strip() if final else ""
        if final_text in ("", "Seleccione la avería final"):
            final_text = str(resolved.get(other_key, "")).strip()
        if not final_text or final_text == "Seleccione la avería final":
            st.warning("Indique la avería identificada por el mecánico antes de registrar.")
            return
        record_mechanic_confirmation(False, final_text, resolved)
    else:
        st.warning("Seleccione una de las dos opciones de comprobación.")
