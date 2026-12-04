"""Información comprensible sobre métodos, datos y limitaciones."""

from __future__ import annotations

import streamlit as st


def render_information() -> None:
    st.title("Información del sistema")

    st.subheader("Qué hace esta aplicación")
    st.write(
        "Ofrece una orientación inicial sobre una posible avería a partir de "
        "síntomas. No sustituye la revisión de un mecánico ni determina una reparación."
    )

    st.subheader("Dos formas de análisis")
    st.write(
        "**Análisis de síntomas (Random Forest):** un modelo entrenado con casos "
        "anteriores compara los síntomas indicados y propone la avería más probable."
    )
    st.write(
        "**Preguntas progresivas (Q-Learning):** un agente aprendió con "
        "recompensas y penalizaciones a preguntar y a decidir cuándo tiene "
        "suficiente información para orientar. Durante el uso no aprende ni cambia."
    )

    st.subheader("Procedencia de los datos")
    st.write(
        "El dataset es **sintético**: 1.500 registros generados con reglas, 30 "
        "síntomas binarios y 15 averías. Los nombres y textos de síntomas "
        "provienen del catálogo del proyecto, con traducciones usadas solo como "
        "etiquetas de interfaz. No son estadísticas de talleres reales."
    )

    st.subheader("Limitaciones")
    st.markdown(
        """
        - Los resultados no son diagnósticos profesionales ni evidencia de rendimiento real.
        - Los síntomas ancla del dataset son muy diferenciados: las cifras obtenidas
          en experimentos pueden ser optimistas.
        - La modalidad de preguntas usa información incompleta y su tabla es dispersa;
          en casos no vistos su fiabilidad es menor.
        - La comprobación del mecánico se guarda solo en la sesión actual y no se usa
          para reentrenar los modelos.
        """
    )
