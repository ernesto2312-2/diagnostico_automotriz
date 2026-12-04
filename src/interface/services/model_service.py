"""Integración de la interfaz con modelos, catálogos y artefactos guardados.

Este módulo no contiene lógica de aprendizaje y no reentrena nada. Solo:

- carga los artefactos ya guardados en ``models/``;
- verifica que sus nombres de síntomas y clases coincidan con los catálogos;
- convierte la entrada del formulario al vector binario canónico;
- delega la predicción en ``src.supervised.random_forest``;
- crea sesiones de preguntas usando el agente de ``src.reinforcement``.

No lee el dataset: la interfaz nunca necesita las etiquetas verdaderas.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Mapping

import pandas as pd

from ...data.catalogs import CatalogData, assert_feature_columns_safe
from ...data.loader import ProjectPaths, load_catalogs
from ...data.validator import validate_feature_matrix
from ...reinforcement.evaluation import build_question_texts
from ...reinforcement.q_learning import QLearningAgent, load_agent
from ...supervised.random_forest import (
    LoadedRandomForest,
    get_class_probabilities,
    load_model,
    predict,
)
from .q_session import QInteractionSession, create_q_interaction_session


METHOD_RANDOM_FOREST = "Random Forest"
METHOD_Q_LEARNING = "Q-Learning"
METHODS: tuple[str, ...] = (METHOD_RANDOM_FOREST, METHOD_Q_LEARNING)

RANDOM_FOREST_ARTIFACT = "random_forest.joblib"
Q_LEARNING_ARTIFACT = "agent.json"


class InterfaceServiceError(ValueError):
    """Los artefactos o las entradas de la interfaz no cumplen el contrato."""


@dataclass(frozen=True)
class RandomForestPrediction:
    """Prediagnóstico único y distribución de votos del bosque."""

    diagnosis: str
    probabilities: Mapping[str, float]
    symptoms_present: tuple[str, ...]

    @property
    def top_probability(self) -> float:
        return float(max(self.probabilities.values(), default=0.0))


@dataclass(frozen=True)
class LoadedQAgent:
    """Agente cargado junto con los metadatos que definen su entorno."""

    agent: QLearningAgent
    metadata: Mapping[str, object]


@lru_cache(maxsize=1)
def get_catalogs() -> CatalogData:
    """Carga y valida los catálogos una sola vez por proceso."""

    return load_catalogs()


@lru_cache(maxsize=1)
def get_random_forest() -> LoadedRandomForest:
    """Carga el Random Forest guardado; nunca lo entrena."""

    path = ProjectPaths().models_dir / "random_forest" / RANDOM_FOREST_ARTIFACT
    artifact = load_model(path)
    catalogs = get_catalogs()
    if tuple(artifact.feature_names) != catalogs.feature_columns:
        raise InterfaceServiceError(
            "El modelo guardado no usa el orden oficial de los 30 síntomas"
        )
    if tuple(artifact.class_names) != catalogs.class_names:
        raise InterfaceServiceError(
            "El orden de las clases del modelo guardado no coincide con el catálogo"
        )
    return artifact


@lru_cache(maxsize=1)
def get_q_agent() -> LoadedQAgent:
    """Carga la tabla Q guardada; nunca la actualiza."""

    path = ProjectPaths().models_dir / "q_learning" / Q_LEARNING_ARTIFACT
    agent, metadata = load_agent(path)
    catalogs = get_catalogs()
    if agent.feature_names is None or tuple(agent.feature_names) != catalogs.feature_columns:
        raise InterfaceServiceError(
            "El agente guardado no usa el orden oficial de los 30 síntomas"
        )
    if agent.class_names is None or tuple(agent.class_names) != catalogs.class_names:
        raise InterfaceServiceError(
            "El orden de las clases del agente guardado no coincide con el catálogo"
        )
    return LoadedQAgent(agent=agent, metadata=metadata)


def symptom_labels(catalogs: CatalogData | None = None) -> dict[str, str]:
    """Textos comprensibles de los 30 síntomas, en orden canónico."""

    resolved = catalogs or get_catalogs()
    mapping = {
        str(row.variable): str(row.symptom_es)
        for row in resolved.symptoms.itertuples(index=False)
    }
    return {feature: mapping[feature] for feature in resolved.feature_columns}


def symptoms_by_system(
    catalogs: CatalogData | None = None,
) -> dict[str, list[tuple[str, str]]]:
    """Agrupa los síntomas por el sistema declarado en el catálogo."""

    resolved = catalogs or get_catalogs()
    labels = symptom_labels(resolved)
    groups: dict[str, list[tuple[str, str]]] = {}
    for row in resolved.symptoms.itertuples(index=False):
        system = str(row.system)
        groups.setdefault(system, []).append((str(row.variable), labels[str(row.variable)]))
    return groups


def fault_systems(catalogs: CatalogData | None = None) -> dict[str, str]:
    """Sistema de cada avería según el catálogo (sin inventar descripciones)."""

    resolved = catalogs or get_catalogs()
    return {
        str(row.diagnosis): str(row.system)
        for row in resolved.faults.itertuples(index=False)
    }


def build_feature_frame(
    selected_variables: Iterable[str],
    catalogs: CatalogData | None = None,
) -> pd.DataFrame:
    """Convierte los síntomas marcados al vector binario de 30 posiciones.

    El orden y los nombres son los del contrato del proyecto. Se rechazan
    metadatos, variables desconocidas y valores que no sean 0/1.
    """

    resolved = catalogs or get_catalogs()
    expected = resolved.feature_columns
    assert_feature_columns_safe(expected)

    selected = [str(item) for item in selected_variables]
    unknown = sorted(set(selected) - set(expected))
    if unknown:
        raise InterfaceServiceError(f"Síntomas no reconocidos: {unknown}")
    if len(selected) != len(set(selected)):
        raise InterfaceServiceError("Hay síntomas repetidos en la selección")

    selected_set = set(selected)
    values = [1 if feature in selected_set else 0 for feature in expected]
    frame = pd.DataFrame([values], columns=list(expected), dtype=int)
    report = validate_feature_matrix(frame, expected)
    report.raise_if_errors("síntomas introducidos")
    return frame


def predict_with_random_forest(
    selected_variables: Iterable[str],
) -> RandomForestPrediction:
    """Ejecuta una sola predicción con el modelo guardado."""

    catalogs = get_catalogs()
    artifact = get_random_forest()
    frame = build_feature_frame(selected_variables, catalogs)

    raw_prediction = predict(artifact.model, frame)
    if len(raw_prediction) != 1:
        raise InterfaceServiceError("El modelo devolvió más de una predicción")
    diagnosis = str(raw_prediction[0])
    if diagnosis not in catalogs.class_names:
        raise InterfaceServiceError(f"El modelo predijo una avería desconocida: {diagnosis!r}")

    scores = get_class_probabilities(artifact.model, frame).iloc[0]
    probabilities = {
        name: float(scores.get(name, 0.0)) if name in scores.index else 0.0
        for name in catalogs.class_names
    }
    return RandomForestPrediction(
        diagnosis=diagnosis,
        probabilities=probabilities,
        symptoms_present=tuple(
            feature for feature in catalogs.feature_columns if int(frame.iloc[0][feature]) == 1
        ),
    )


def start_q_interaction(seed: int = 42) -> QInteractionSession:
    """Crea una entrevista nueva con el agente guardado, sin exploración."""

    catalogs = get_catalogs()
    loaded = get_q_agent()
    questions = build_question_texts(catalogs.symptoms, catalogs.feature_columns)
    return create_q_interaction_session(
        loaded.agent,
        loaded.metadata,
        catalogs,
        symptom_questions=questions,
        seed=seed,
    )
