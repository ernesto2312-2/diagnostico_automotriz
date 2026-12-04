"""Pantalla de resultados y comprobación del mecánico."""

from __future__ import annotations

import streamlit as st

from ..components.diagnosis_result import render_result
from ..services.session_service import initialize_session


def render_results() -> None:
    st.title("Resultado del prediagnóstico")
    initialize_session()
    render_result()
