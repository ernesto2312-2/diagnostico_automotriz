"""Panel de preguntas interactivas de la modalidad Q-Learning."""

from __future__ import annotations

import streamlit as st

from ..services.q_session import QInteractionSession
from ..services.session_service import emit_q_diagnosis, submit_q_answer


def render_question_panel(session: QInteractionSession) -> None:
    """Presenta la pregunta pendiente y registra la respuesta del cliente."""

    st.subheader("Preguntas sobre el vehículo")
    st.caption(
        "El asistente irá preguntando. Sus respuestas son reales: no se usan "
        "etiquetas de ningún dataset para decidir."
    )

    asked = session.questions_asked
    limit = session.max_questions
    st.progress(session.progress, text=f"Preguntas respondidas: {asked} de {limit}")

    if session.finished:
        st.success("La entrevista ha terminado. Ya puede consultar el prediagnóstico.")
        return

    if session.pending_question_index is not None:
        index = session.pending_question_index
        st.info(session.environment.question_text(index))
        left, right = st.columns(2)
        with left:
            st.button(
                "Sí, lo presenta",
                on_click=submit_q_answer,
                args=(True,),
                key=f"q_yes_{asked}_{index}",
                use_container_width=True,
            )
        with right:
            st.button(
                "No, no lo presenta",
                on_click=submit_q_answer,
                args=(False,),
                key=f"q_no_{asked}_{index}",
                use_container_width=True,
            )
    elif session.pending_diagnosis_index is not None:
        st.success("El asistente dispone de suficiente información para orientarle.")
        st.button(
            "Ver prediagnóstico",
            on_click=emit_q_diagnosis,
            key=f"q_emit_{asked}",
            type="primary",
        )
    else:
        st.error("No hay una acción pendiente. Reinicie la entrevista.")

    _render_history(session)


def _render_history(session: QInteractionSession) -> None:
    with st.expander("Respuestas registradas", expanded=False):
        if not session.history:
            st.write("Todavía no hay respuestas.")
            return
        for entry in session.history:
            if entry.get("tipo") == "pregunta":
                answer = "Sí" if entry["respuesta"] else "No"
                st.write(f"- {entry['pregunta']} → **{answer}**")
            else:
                st.write(f"- Prediagnóstico: **{entry['diagnosis']}**")
