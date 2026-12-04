"""Formulario de los 30 síntomas para la modalidad Random Forest."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..services.model_service import CatalogData, symptoms_by_system


def render_symptom_form(catalogs: CatalogData, form_version: int) -> tuple[bool, list[str]]:
    """Muestra el catálogo completo y devuelve los síntomas marcados.

    Los síntomas marcados se tratan como presentes; los no marcados, como
    ausentes. No se pide información que no esté en el catálogo.
    """

    groups = symptoms_by_system(catalogs)
    st.subheader("Síntomas observados")
    st.caption(
        "Marque los síntomas que presenta el vehículo. Los que deje sin marcar "
        "se consideran ausentes."
    )

    selected: list[str] = []
    with st.form(key=f"rf_symptom_form_{form_version}"):
        for system, items in groups.items():
            with st.expander(system, expanded=False):
                for variable, label in items:
                    checked = st.checkbox(
                        label,
                        key=f"rf_symptom_{form_version}_{variable}",
                        help=f"Variable del catálogo: {variable}",
                    )
                    if checked:
                        selected.append(variable)

        st.caption(f"Síntomas marcados: {len(selected)} de 30")
        submitted = st.form_submit_button("Obtener prediagnóstico")

    if submitted and not selected:
        st.error("Seleccione al menos un síntoma antes de continuar.")
        return False, selected
    return bool(submitted), selected


def render_selected_summary(selected: list[str], catalogs: CatalogData) -> None:
    """Resumen compacto de la selección antes de mostrar el resultado."""

    if not selected:
        return
    st.info(
        "Síntomas introducidos: "
        + ", ".join(_label_for(variable, catalogs) for variable in selected)
    )


def _label_for(variable: str, catalogs: CatalogData) -> str:
    for row in catalogs.symptoms.itertuples(index=False):
        if str(row.variable) == variable:
            return str(row.symptom_es)
    return variable


def clear_symptom_widgets(state: Any, form_version: int) -> None:
    """Elimina claves de widgets de un formulario anterior, si existen."""

    prefix = f"rf_symptom_{form_version}_"
    for key in list(state.keys()):
        if str(key).startswith(prefix):
            del state[key]
