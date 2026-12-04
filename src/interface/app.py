"""Aplicación Streamlit del sistema de prediagnóstico automotriz.

Ejecución desde la raíz del proyecto:

    .venv\\Scripts\\python.exe -m streamlit run src/interface/app.py

La lógica de aprendizaje vive en ``src.supervised`` y ``src.reinforcement``;
esta carpeta solo contiene presentación e integración.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar el archivo directamente con ``streamlit run`` sin instalaciones
# adicionales ni variables de entorno: la raíz del proyecto entra al sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.interface.pages.diagnosis import render_diagnosis  # noqa: E402
from src.interface.pages.evaluation import render_evaluation  # noqa: E402
from src.interface.pages.home import render_home  # noqa: E402
from src.interface.pages.information import render_information  # noqa: E402
from src.interface.pages.results import render_results  # noqa: E402
from src.interface.services.session_service import (  # noqa: E402
    PAGES,
    current_page,
    go_to_page,
    initialize_session,
)


PAGE_RENDERERS = {
    "Inicio": render_home,
    "Diagnóstico": render_diagnosis,
    "Resultado": render_results,
    "Evaluación": render_evaluation,
    "Información": render_information,
}


def render_sidebar() -> None:
    st.sidebar.title("Navegación")
    st.sidebar.caption(f"Sección actual: **{current_page()}**")
    for page in PAGES:
        st.sidebar.button(page, on_click=go_to_page, args=(page,), key=f"nav_{page}")
    st.sidebar.divider()
    st.sidebar.caption(
        "Prototipo académico. Datos sintéticos. "
        "El prediagnóstico debe ser comprobado por un mecánico."
    )


def main() -> None:
    st.set_page_config(
        page_title="Prediagnóstico automotriz",
        page_icon="🔧",
        layout="wide",
    )
    initialize_session()
    render_sidebar()
    page = current_page()
    PAGE_RENDERERS.get(page, render_home)()


if __name__ == "__main__":
    main()
