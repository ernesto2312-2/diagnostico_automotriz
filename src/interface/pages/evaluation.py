"""Muestra los resultados históricos de la comparación sin recalcularlos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from ...data.loader import ProjectPaths


def _load_summary() -> dict[str, Any]:
    path: Path = ProjectPaths().reports_dir / "comparison" / "metrics_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el resumen: {path}")
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("El resumen de métricas no es un objeto JSON")
    return document


def _primary_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    primary = summary.get("primary_comparison")
    if not isinstance(primary, dict):
        return rows
    for key in ("random_forest", "q_learning"):
        block = primary.get(key)
        if isinstance(block, dict):
            rows.append(_flatten_metrics(str(key), block))
    return rows


def _flatten_metrics(label: str, block: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"modelo": label}
    for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        if metric in block:
            row[metric] = float(block[metric])
    return row


def render_evaluation() -> None:
    st.title("Evaluación histórica")
    st.caption(
        "Resultados consolidados en la ETAPA 5. No se reentrena ni se modifican "
        "los modelos ni los datos al mostrar esta página."
    )

    try:
        summary = _load_summary()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"No se pudo mostrar la evaluación: {exc}")
        return

    rows = _primary_rows(summary)
    if rows:
        st.subheader("Protocolo común: los mismos casos de prueba")
        st.dataframe(rows, use_container_width=True, hide_index=True)

    comparison_dir = ProjectPaths().reports_dir / "comparison"
    for caption, filename in (
        ("Comparación de métricas", "metrics_comparison.png"),
        ("Matriz de confusión — Random Forest", "confusion_random_forest.png"),
        ("Matriz de confusión — Q-Learning", "confusion_q_learning.png"),
        ("Variabilidad entre escenarios de Q-Learning", "q_learning_scenario_accuracy.png"),
    ):
        image_path = comparison_dir / filename
        if image_path.is_file():
            st.subheader(caption)
            st.image(str(image_path), use_container_width=True)

    st.info(
        "Random Forest recibe los 30 síntomas a la vez; Q-Learning decide con "
        "información parcial. No se comparan solo por Accuracy."
    )
