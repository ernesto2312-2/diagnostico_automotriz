"""Pantalla principal de la aplicación."""

from __future__ import annotations

import streamlit as st

from ..services.session_service import DIAGNOSIS_PAGE, go_to_page


def render_home() -> None:
    """Presentación del proyecto, advertencias y acceso al diagnóstico."""

    st.title("Asistente de prediagnóstico automotriz")
    st.subheader("Sistema inteligente de diagnóstico automotriz — prototipo académico")

    st.write(
        "Esta aplicación ayuda a orientar una revisión inicial: describe los "
        "síntomas del vehículo, elige una de las dos formas de análisis y obtén "
        "**un único prediagnóstico** para que un mecánico lo compruebe."
    )

    st.warning(
        "Los datos y los resultados son sintéticos. El prediagnóstico no es un "
        "diagnóstico profesional, no sustituye la inspección del vehículo y no "
        "debe interpretarse como una reparación confirmada."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Opción A — Análisis de síntomas")
        st.write(
            "Se indican los síntomas observados y el sistema identifica la "
            "avería más probable a partir de un modelo entrenado."
        )
    with right:
        st.markdown("#### Opción B — Preguntas progresivas")
        st.write(
            "El sistema pregunta de forma gradual y decide qué orientación "
            "ofrecer con la información recibida."
        )

    st.write("")
    st.button(
        "Comenzar un diagnóstico",
        on_click=go_to_page,
        args=(DIAGNOSIS_PAGE,),
        type="primary",
    )
