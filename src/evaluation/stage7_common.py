"""Utilidades compartidas de la ETAPA 7: evaluación sin reentrenamiento.

Este módulo centraliza tres responsabilidades:

1. Cargar los artefactos guardados en las etapas anteriores **solo en lectura**.
2. Verificar que el protocolo de inferencia respeta el contrato documentado
   (30 síntomas, 15 clases, metadatos excluidos, semillas y recompensas fijas).
3. Aislar todas las salidas nuevas en ``reports/stage7/`` y ``docs/``.

No crea modelos, no ajusta hiperparámetros y no escribe sobre los artefactos
originales. Las funciones de métricas y de análisis de patrones se reutilizan
de los módulos ya existentes para no duplicar lógica.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import f1_score

from ..data.catalogs import CatalogData, assert_feature_columns_safe
from ..data.loader import ProjectPaths, load_bundle
from ..data.preprocessing import SupervisedData, prepare_supervised_data
from ..data.validator import sha256_file
from ..reinforcement.environment import EnvironmentConfig, RewardConfig, build_question_texts
from ..reinforcement.q_learning import QLearningAgent, load_agent
from .random_forest_experiment import find_unseen_test_patterns

STAGE7_DIRNAME = "stage7"
DOCS_DIRNAME = "docs"

# Valores documentados en ETAPA 4/6. Si el agente guardado cambiara, la
# evaluación se detiene en lugar de presentar resultados con otro protocolo.
EXPECTED_QUESTION_COST = -0.2
EXPECTED_MAX_QUESTIONS = 10
EXPECTED_CORRECT_REWARD = 10.0
EXPECTED_INCORRECT_REWARD = -10.0

PROTECTED_RELATIVE_PATHS: tuple[str, ...] = (
    "dataset_diagnostico_1500.csv",
    "catalogo_averias.csv",
    "catalogo_sintomas.csv",
    "generar_dataset.py",
    "data/raw/dataset_diagnostico_1500.csv",
    "data/raw/catalogo_averias.csv",
    "data/raw/catalogo_sintomas.csv",
    "data/metadata/manifest_integridad.json",
    "models/random_forest/random_forest.joblib",
    "models/random_forest/metadata.json",
    "models/q_learning/agent.json",
    "models/q_learning/metadata.json",
    "models/q_learning/hyperparameters.json",
    "reports/random_forest_metrics.json",
    "reports/q_learning_metrics.json",
    "reports/comparison/metrics_summary.json",
    "src/evaluation/random_forest_experiment.py",
    "src/evaluation/comparison.py",
    "src/supervised/random_forest.py",
    "src/reinforcement/environment.py",
    "src/reinforcement/evaluation.py",
    "src/reinforcement/interactive.py",
    "src/reinforcement/q_learning.py",
)


class Stage7Error(ValueError):
    """El protocolo o los artefactos de la ETAPA 7 no son válidos."""


@dataclass(frozen=True)
class Stage7Inputs:
    """Artefactos ya cargados y validados, compartidos por los experimentos."""

    paths: ProjectPaths
    dataset: Any
    catalogs: CatalogData
    prepared: SupervisedData
    question_texts: tuple[str, ...]
    agent: QLearningAgent
    env_config: EnvironmentConfig
    test_seeds: tuple[int, ...]
    unseen_mask: np.ndarray
    hashes_before: dict[str, str]


def stage7_dir(paths: ProjectPaths) -> Path:
    """Directorio exclusivo de resultados nuevos."""

    return paths.reports_dir / STAGE7_DIRNAME


def docs_dir(paths: ProjectPaths) -> Path:
    """Directorio de documentación nueva."""

    return paths.root / DOCS_DIRNAME


def relative_path(path: Path, root: Path) -> str:
    """Ruta relativa al raíz del proyecto, para los manifiestos de salida."""

    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def stage7_artifact_hashes(paths: ProjectPaths) -> dict[str, str]:
    """SHA-256 de los artefactos que esta etapa no debe modificar."""

    hashes: dict[str, str] = {}
    for relative in PROTECTED_RELATIVE_PATHS:
        candidate = paths.root / relative
        if candidate.is_file():
            hashes[relative] = sha256_file(candidate)
    return hashes


def assert_artifacts_unchanged(
    before: Mapping[str, str], after: Mapping[str, str]
) -> dict[str, Any]:
    """Compara hashes antes y después; devuelve un resumen verificable."""

    changed = sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))
    if changed:
        raise Stage7Error(f"Los artefactos protegidos cambiaron durante la evaluación: {changed}")
    return {
        "checked_files": len(before),
        "changed_files": 0,
        "result": "sin cambios",
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage7Error(f"No se pudo leer {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise Stage7Error(f"Se esperaba un objeto JSON en {path}")
    return document


def _load_environment_config(hyperparameters: Mapping[str, Any]) -> EnvironmentConfig:
    block = hyperparameters.get("environment")
    if not isinstance(block, Mapping):
        raise Stage7Error("Falta la configuración del entorno guardada")
    reward_block = block.get("rewards")
    if not isinstance(reward_block, Mapping):
        raise Stage7Error("Falta la configuración de recompensas guardada")
    try:
        rewards = RewardConfig(
            question_cost=float(reward_block["question_cost"]),
            correct_diagnosis=float(reward_block["correct_diagnosis"]),
            incorrect_diagnosis=float(reward_block["incorrect_diagnosis"]),
            max_questions=int(reward_block["max_questions"]),
        )
        config = EnvironmentConfig(
            rewards=rewards,
            initial_reveal_fraction=float(block["initial_reveal_fraction"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise Stage7Error(f"Configuración del entorno incompleta o inválida: {exc}") from exc

    expected = (
        ("question_cost", rewards.question_cost, EXPECTED_QUESTION_COST),
        ("correct_diagnosis", rewards.correct_diagnosis, EXPECTED_CORRECT_REWARD),
        ("incorrect_diagnosis", rewards.incorrect_diagnosis, EXPECTED_INCORRECT_REWARD),
        ("max_questions", rewards.max_questions, EXPECTED_MAX_QUESTIONS),
    )
    for name, actual, wanted in expected:
        if not np.isclose(float(actual), float(wanted)):
            raise Stage7Error(
                f"El protocolo guardado cambió {name}: {actual} (se esperaba {wanted})"
            )
    return config


def _load_test_seeds(hyperparameters: Mapping[str, Any]) -> tuple[int, ...]:
    seeds = hyperparameters.get("test_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise Stage7Error("Faltan las semillas de test guardadas")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise Stage7Error("Las semillas guardadas deben ser enteras")
    if len(set(seeds)) != len(seeds):
        raise Stage7Error("Las semillas guardadas están repetidas")
    return tuple(int(seed) for seed in seeds)


def load_stage7_inputs(paths: ProjectPaths | None = None) -> Stage7Inputs:
    """Carga dataset, particiones y agentes guardados sin escribirlos."""

    resolved = paths or ProjectPaths()
    hashes_before = stage7_artifact_hashes(resolved)
    bundle = load_bundle(resolved)
    prepared = prepare_supervised_data(bundle.dataset, bundle.catalogs)
    assert_feature_columns_safe(prepared.feature_names)

    hyperparameters = _read_json(
        resolved.models_dir / "q_learning" / "hyperparameters.json"
    )
    agent, _ = load_agent(resolved.models_dir / "q_learning" / "agent.json")
    if tuple(agent.feature_names or ()) != tuple(prepared.feature_names):
        raise Stage7Error("El agente guardado no usa el orden oficial de 30 síntomas")
    if tuple(agent.class_names or ()) != tuple(prepared.class_names):
        raise Stage7Error("El agente guardado no usa las 15 clases oficiales")

    env_config = _load_environment_config(hyperparameters)
    test_seeds = _load_test_seeds(hyperparameters)
    question_texts = build_question_texts(bundle.catalogs.symptoms, prepared.feature_names)
    unseen_mask = find_unseen_test_patterns(prepared.X_train, prepared.X_test)

    return Stage7Inputs(
        paths=resolved,
        dataset=bundle.dataset,
        catalogs=bundle.catalogs,
        prepared=prepared,
        question_texts=question_texts,
        agent=agent,
        env_config=env_config,
        test_seeds=test_seeds,
        unseen_mask=unseen_mask,
        hashes_before=hashes_before,
    )


def weighted_f1(
    y_true: Any,
    y_pred: Any,
    *,
    labels: tuple[str, ...],
) -> float:
    """F1 weighted solicitado además del promedio macro."""

    return float(
        f1_score(
            np.asarray(y_true).astype(str),
            np.asarray(y_pred).astype(str),
            labels=list(labels),
            average="weighted",
            zero_division=0,
        )
    )


def integrity_section(inputs: Stage7Inputs) -> dict[str, Any]:
    """Verifica que la ejecución no haya tocado datos ni modelos originales."""

    return assert_artifacts_unchanged(
        inputs.hashes_before, stage7_artifact_hashes(inputs.paths)
    )
