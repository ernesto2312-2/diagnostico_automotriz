"""Evaluación, visualizaciones y experimento completo de Q-Learning.

La evaluación usa ε = 0, no actualiza la tabla Q y respeta las particiones
oficiales. Validation solo comprueba la política; test se evalúa una única vez,
después de fijar la configuración, con 10 escenarios iniciales reproducibles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.catalogs import ID_COLUMN
from ..data.loader import ProjectPaths, load_bundle
from ..data.preprocessing import SupervisedData, prepare_supervised_data
from ..evaluation.metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_metrics_comparison,
    save_json,
)
from ..evaluation.random_forest_experiment import find_unseen_test_patterns
from .environment import (
    ACTION_COUNT,
    DIAGNOSIS_ACTION_COUNT,
    SYMPTOM_ACTION_COUNT,
    DiagnosticEnvironment,
    EnvironmentConfig,
    build_question_texts,
)
from .q_learning import QLearningAgent, QLearningConfig, load_agent, save_agent
from .training import TrainingConfig, TrainingHistory, train_agent


VALIDATION_SEEDS: tuple[int, ...] = tuple(range(3))
TEST_SEEDS: tuple[int, ...] = tuple(range(10))


class EvaluationError(ValueError):
    """La evaluación no cumple el contrato del experimento."""


@dataclass(frozen=True)
class EpisodeResult:
    """Resultado de un episodio; se construye después de que el entorno termine."""

    case_index: int
    case_id: str
    scenario: int
    scenario_seed: int
    true_class_index: int
    predicted_class_index: int
    correct: bool
    questions: int
    reward: float
    reached_question_limit: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "case_index": int(self.case_index),
            "case_id": self.case_id,
            "scenario": int(self.scenario),
            "scenario_seed": int(self.scenario_seed),
            "true_class_index": int(self.true_class_index),
            "predicted_class_index": int(self.predicted_class_index),
            "correct": bool(self.correct),
            "questions": int(self.questions),
            "reward": float(self.reward),
            "reached_question_limit": bool(self.reached_question_limit),
        }


def evaluate_agent(
    agent: QLearningAgent,
    environment: DiagnosticEnvironment,
    *,
    seeds: Sequence[int],
) -> list[EpisodeResult]:
    """Evalúa greedy sobre todas las filas del entorno, sin aprender."""

    if not seeds:
        raise EvaluationError("Se requiere al menos una semilla de escenario")
    unique_seeds: list[int] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise EvaluationError("Las semillas deben ser enteras")
        if int(seed) not in unique_seeds:
            unique_seeds.append(int(seed))
    if len(unique_seeds) != len(seeds):
        raise EvaluationError("Las semillas de escenario no pueden repetirse")

    results: list[EpisodeResult] = []
    max_steps = environment.config.rewards.max_questions + 1
    for scenario, seed in enumerate(unique_seeds):
        scenario_rng = np.random.default_rng(seed)
        for case_index in range(environment.n_cases):
            observation = environment.reset(case_index, scenario_rng)
            for _ in range(max_steps):
                allowed = environment.allowed_actions(observation)
                action, _ = agent.select_action(
                    observation, allowed, training=False, rng=scenario_rng
                )
                step = environment.step(action)
                if step.done:
                    break
                observation = step.observation
            else:
                raise EvaluationError("El episodio de evaluación no terminó")

            outcome = environment.outcome
            results.append(
                EpisodeResult(
                    case_index=outcome.case_index,
                    case_id=outcome.case_id,
                    scenario=scenario,
                    scenario_seed=seed,
                    true_class_index=outcome.true_class_index,
                    predicted_class_index=outcome.predicted_class_index,
                    correct=outcome.correct,
                    questions=outcome.questions_asked,
                    reward=outcome.total_reward,
                    reached_question_limit=outcome.reached_question_limit,
                )
            )
    return results


def summarize_results(
    results: Sequence[EpisodeResult],
    class_names: Sequence[str],
) -> dict[str, object]:
    """Calcula métricas obligatorias y estadísticas de interacción."""

    if not results:
        raise EvaluationError("No hay episodios para resumir")
    true_names = [class_names[result.true_class_index] for result in results]
    predicted_names = [class_names[result.predicted_class_index] for result in results]
    metrics: ClassificationMetrics = compute_classification_metrics(
        true_names, predicted_names, labels=class_names
    )
    questions = np.asarray([result.questions for result in results], dtype=int)
    rewards = np.asarray([result.reward for result in results], dtype=float)
    histogram = {
        str(count): int(frequency) for count, frequency in zip(*np.unique(questions, return_counts=True))
    }
    return {
        **metrics.as_dict(),
        "episodes": int(len(results)),
        "mean_questions": float(questions.mean()),
        "median_questions": float(np.median(questions)),
        "correct_diagnoses": int(sum(result.correct for result in results)),
        "correct_diagnosis_rate": float(np.mean([result.correct for result in results])),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=0)),
        "question_limit_rate": float(np.mean([result.reached_question_limit for result in results])),
        "questions_histogram": histogram,
    }


def performance_by_questions(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    """Rendimiento agregado según el número de preguntas realizadas."""

    if not results:
        raise EvaluationError("No hay episodios para analizar")
    frame = pd.DataFrame([result.as_dict() for result in results])
    grouped = frame.groupby("questions", sort=True).agg(
        episodes=("correct", "size"),
        accuracy=("correct", "mean"),
        mean_reward=("reward", "mean"),
        question_limit_rate=("reached_question_limit", "mean"),
    )
    grouped["share"] = grouped["episodes"] / len(frame)
    return grouped.reset_index()


def split_results_by_pattern(
    results: Sequence[EpisodeResult],
    unseen_mask: np.ndarray,
    n_scenarios: int,
) -> tuple[list[EpisodeResult], list[EpisodeResult]]:
    """Separa los episodios según patrón de test visto/no visto en train."""

    mask = np.asarray(unseen_mask, dtype=bool)
    expected = n_scenarios * len(mask)
    if len(results) != expected:
        raise EvaluationError(
            f"Se esperaban {expected} episodios y hay {len(results)}"
        )
    repeated = np.tile(mask, n_scenarios)
    seen = [result for result, unseen in zip(results, repeated) if not unseen]
    unseen = [result for result, unseen in zip(results, repeated) if unseen]
    return seen, unseen


def results_to_frame(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    return pd.DataFrame([result.as_dict() for result in results])


def _metric_summary(source: Mapping[str, object]) -> dict[str, float | int]:
    keys = (
        "n_samples",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "mean_questions",
        "mean_reward",
        "correct_diagnosis_rate",
        "question_limit_rate",
        "episodes",
    )
    return {key: source[key] for key in keys if key in source}  # type: ignore[return-value]


def plot_training_history(
    history: TrainingHistory,
    reports_dir: Path,
    *,
    window_size: int = 500,
) -> list[Path]:
    """Gráficos de recompensa, epsilon y preguntas durante el entrenamiento."""

    reports_dir.mkdir(parents=True, exist_ok=True)
    windows = history.windows(window_size)
    if windows.empty:
        raise EvaluationError("No hay historial de entrenamiento para graficar")
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(windows["episode_end"], windows["mean_reward"], color="#4C72B0")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(f"Recompensa media (ventana de {window_size})")
    ax.set_title("Q-Learning: evolución de la recompensa")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    reward_path = reports_dir / "q_learning_training_reward.png"
    fig.savefig(reward_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(reward_path)

    frame = history.to_frame()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(frame["episode"], frame["epsilon"], color="#55A868", linewidth=0.8)
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Epsilon")
    ax.set_title("Q-Learning: decaimiento de epsilon")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    epsilon_path = reports_dir / "q_learning_training_epsilon.png"
    fig.savefig(epsilon_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(epsilon_path)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(windows["episode_end"], windows["mean_questions"], color="#C44E52")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(f"Preguntas medias (ventana de {window_size})")
    ax.set_title("Q-Learning: evolución de las preguntas")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    questions_path = reports_dir / "q_learning_training_questions.png"
    fig.savefig(questions_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(questions_path)
    return paths


def plot_validation_test(
    validation_summary: Mapping[str, object],
    test_summary: Mapping[str, object],
    reports_dir: Path,
) -> list[Path]:
    """Compara clasificación y coste de interacción en validation y test."""

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = plot_metrics_comparison(
        {
            "Validation": _metric_summary(validation_summary),
            "Test": _metric_summary(test_summary),
        },
        reports_dir / "q_learning_validation_test.png",
        title="Q-Learning: validation frente a test",
    )

    names = ("Validation", "Test")
    values = {
        "Preguntas medias": [
            float(validation_summary["mean_questions"]),
            float(test_summary["mean_questions"]),
        ],
        "Recompensa media": [
            float(validation_summary["mean_reward"]),
            float(test_summary["mean_reward"]),
        ],
        "Tasa límite de preguntas": [
            float(validation_summary["question_limit_rate"]),
            float(test_summary["question_limit_rate"]),
        ],
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (label, series) in zip(axes, values.items()):
        ax.bar(names, series, color=["#4C72B0", "#C44E52"])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
        for index, value in enumerate(series):
            ax.text(index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Q-Learning: comportamiento de la interacción")
    fig.tight_layout()
    operations_path = reports_dir / "q_learning_validation_test_operations.png"
    fig.savefig(operations_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [metrics_path, operations_path]


def plot_comparison_with_random_forest(
    rf_summary: Mapping[str, float],
    ql_summary: Mapping[str, object],
    reports_dir: Path,
) -> Path:
    """Compara métricas con Random Forest sin reducir la comparación a Accuracy."""

    return plot_metrics_comparison(
        {"Random Forest": dict(rf_summary), "Q-Learning": _metric_summary(ql_summary)},
        reports_dir / "q_learning_comparison_random_forest.png",
        title="Comparación de clasificación (mismas particiones)",
    )


def plot_questions_behavior(frame: pd.DataFrame, reports_dir: Path) -> Path:
    """Accuracy y frecuencia por número de preguntas."""

    if frame.empty:
        raise EvaluationError("No hay datos de preguntas para graficar")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(frame["questions"].astype(str), frame["share"], color="#8172B2")
    ax.set_xlabel("Número de preguntas")
    ax.set_ylabel("Proporción de episodios")
    ax.set_title("Distribución de preguntas en test")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    destination = reports_dir / "q_learning_questions_behavior.png"
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def _class_indices(labels: pd.Series, class_names: Sequence[str]) -> np.ndarray:
    mapping = {str(name): index for index, name in enumerate(class_names)}
    try:
        return np.asarray([mapping[str(value)] for value in labels], dtype=int)
    except KeyError as exc:
        raise EvaluationError(f"Etiqueta desconocida en el dataset: {exc}") from exc


def _build_environment(
    X: pd.DataFrame,
    y: pd.Series,
    dataset: pd.DataFrame,
    prepared: SupervisedData,
    question_texts: Sequence[str],
    config: EnvironmentConfig,
) -> DiagnosticEnvironment:
    case_ids = tuple(dataset.loc[X.index, ID_COLUMN].astype(str).tolist())
    return DiagnosticEnvironment(
        X.to_numpy(dtype=int),
        _class_indices(y, prepared.class_names),
        class_names=prepared.class_names,
        feature_names=prepared.feature_names,
        case_ids=case_ids,
        symptom_questions=question_texts,
        config=config,
    )


def _load_random_forest_summary(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise EvaluationError(
            f"No se encontraron resultados de ETAPA 3 para comparar: {path}"
        )
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        summary = document["test"]
        return {
            key: float(summary[key])
            for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise EvaluationError(f"No se pudo leer la comparación de Random Forest: {exc}") from exc


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def run_reinforcement_experiment(
    *,
    paths: ProjectPaths | None = None,
    training_config: TrainingConfig | None = None,
    q_config: QLearningConfig | None = None,
    environment_config: EnvironmentConfig | None = None,
    validation_seeds: Sequence[int] = VALIDATION_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    save: bool = True,
) -> dict[str, object]:
    """Ejecuta ETAPA 4 completa y devuelve el documento de resultados."""

    resolved_paths = paths or ProjectPaths()
    training_config = training_config or TrainingConfig()
    q_config = q_config or QLearningConfig()
    environment_config = environment_config or EnvironmentConfig()

    bundle = load_bundle(resolved_paths)
    prepared = prepare_supervised_data(bundle.dataset, bundle.catalogs)
    question_texts = build_question_texts(bundle.catalogs.symptoms, prepared.feature_names)

    train_env = _build_environment(
        prepared.X_train, prepared.y_train, bundle.dataset, prepared, question_texts, environment_config
    )
    validation_env = _build_environment(
        prepared.X_validation,
        prepared.y_validation,
        bundle.dataset,
        prepared,
        question_texts,
        environment_config,
    )
    test_env = _build_environment(
        prepared.X_test, prepared.y_test, bundle.dataset, prepared, question_texts, environment_config
    )

    # Fuga de información: los conjuntos deben tener identificadores disjuntos.
    id_sets = [set(env.case_ids) for env in (train_env, validation_env, test_env)]
    if any(id_sets[i] & id_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise EvaluationError("Las particiones comparten identificadores")

    agent = QLearningAgent(
        q_config,
        feature_names=prepared.feature_names,
        class_names=prepared.class_names,
    )
    history = train_agent(agent, train_env, training_config)

    # Validation se usa solo para comprobar que la política aprendida es útil.
    validation_results = evaluate_agent(agent, validation_env, seeds=validation_seeds)
    validation_summary = summarize_results(validation_results, prepared.class_names)

    # Configuración fijada: a partir de aquí test se evalúa una sola vez.
    test_results = evaluate_agent(agent, test_env, seeds=test_seeds)
    test_summary = summarize_results(test_results, prepared.class_names)

    unseen_mask = find_unseen_test_patterns(prepared.X_train, prepared.X_test)
    seen_results, unseen_results = split_results_by_pattern(
        test_results, unseen_mask, len(test_seeds)
    )
    seen_summary = (
        summarize_results(seen_results, prepared.class_names) if seen_results else None
    )
    unseen_summary = (
        summarize_results(unseen_results, prepared.class_names) if unseen_results else None
    )
    by_questions = performance_by_questions(test_results)

    rf_summary = _load_random_forest_summary(resolved_paths.reports_dir / "random_forest_metrics.json")
    comparison_note = (
        "Random Forest clasifica directamente los 30 síntomas; Q-Learning aprende una "
        "política secuencial de preguntas y no recibe la etiqueta real hasta la recompensa "
        "final. No se concluye superioridad usando solo Accuracy: se considera también "
        "el número medio de preguntas y la recompensa."
    )

    documents: dict[str, object] = {
        "dataset": {
            "rows": int(len(bundle.dataset)),
            "features": len(prepared.feature_names),
            "classes": len(prepared.class_names),
            "train": len(prepared.X_train),
            "validation": len(prepared.X_validation),
            "test": len(prepared.X_test),
            "data_origin": "synthetic",
        },
        "configuration": {
            "q_learning": q_config.as_dict(),
            "environment": environment_config.as_dict(),
            "training": training_config.as_dict(),
            "evaluation_seeds": {
                "validation": list(validation_seeds),
                "test": list(test_seeds),
            },
            "evaluation_policy": "greedy (epsilon=0), sin actualizaciones Q",
        },
        "training": history.summary(training_config.window_size),
        "validation": validation_summary,
        "test": test_summary,
        "pattern_analysis": {
            "definition": "Patrones de test cuyos 30 síntomas no aparecen en train.",
            "unseen_count": int(unseen_mask.sum()),
            "seen_count": int(len(unseen_mask) - unseen_mask.sum()),
            "seen": seen_summary,
            "unseen": unseen_summary,
        },
        "questions_behavior": by_questions.to_dict(orient="records"),
        "comparison": {
            "random_forest_test": rf_summary,
            "q_learning_test": _metric_summary(test_summary),
            "note": comparison_note,
        },
        "notes": [
            "Agente académico entrenado solo con datos sintéticos.",
            "La etiqueta real solo la usa el entorno para calcular la recompensa final.",
            "Las preguntas son sobre síntomas observables; no exigen pruebas mecánicas.",
            "Validation no se usó para modificar hiperparámetros en esta ejecución.",
            "Test no participó en entrenamiento ni ajuste; se evaluó tras fijar la configuración.",
        ],
    }

    if not save:
        return documents

    reports_dir = resolved_paths.reports_dir
    model_dir = resolved_paths.models_dir / "q_learning"
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = reports_dir / "q_learning_metrics.json"
    history_path = reports_dir / "q_learning_training_history.csv"
    predictions_path = reports_dir / "q_learning_test_predictions.csv"
    validation_predictions_path = reports_dir / "q_learning_validation_predictions.csv"
    questions_path = reports_dir / "q_learning_questions_behavior.csv"
    agent_path = model_dir / "agent.json"
    metadata_path = model_dir / "metadata.json"
    hyperparameters_path = model_dir / "hyperparameters.json"

    save_json(documents, metrics_path)
    history.windows(training_config.window_size).to_csv(history_path, index=False)
    questions_frame = by_questions.copy()
    questions_frame.insert(0, "split", "test")
    questions_frame.to_csv(questions_path, index=False)

    predictions = results_to_frame(test_results)
    predictions["pattern_seen_in_train"] = ~np.tile(unseen_mask, len(test_seeds))
    predictions.to_csv(predictions_path, index=False)
    results_to_frame(validation_results).to_csv(validation_predictions_path, index=False)

    plot_paths = plot_training_history(
        history, reports_dir, window_size=training_config.window_size
    )
    plot_paths.extend(plot_validation_test(validation_summary, test_summary, reports_dir))
    plot_paths.append(plot_comparison_with_random_forest(rf_summary, test_summary, reports_dir))
    plot_paths.append(plot_questions_behavior(by_questions, reports_dir))
    confusion_path = plot_confusion_matrix(
        test_summary["confusion_matrix"],
        prepared.class_names,
        reports_dir / "q_learning_confusion_test.png",
        title="Q-Learning: matriz de confusión en test",
    )
    plot_paths.append(confusion_path)

    metadata: dict[str, object] = {
        "schema_version": 1,
        "stage": 4,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project": "Sistema inteligente de diagnóstico automotriz",
        "feature_names": list(prepared.feature_names),
        "class_names": list(prepared.class_names),
        "seed": int(q_config.seed),
        "episodes": int(training_config.episodes),
        "hyperparameters": q_config.as_dict(),
        "reward_configuration": environment_config.rewards.as_dict(),
        "environment_configuration": environment_config.as_dict(),
        "training_configuration": training_config.as_dict(),
        "training_summary": history.summary(training_config.window_size),
        "validation_summary": _metric_summary(validation_summary),
        "test_summary": _metric_summary(test_summary),
        "action_space": {
            "questions": SYMPTOM_ACTION_COUNT,
            "diagnoses": DIAGNOSIS_ACTION_COUNT,
            "total": ACTION_COUNT,
        },
        "dataset": documents["dataset"],
        "notes": documents["notes"],
        "artifacts": {
            "agent": _relative(agent_path, resolved_paths.root),
            "metadata": _relative(metadata_path, resolved_paths.root),
            "metrics": _relative(metrics_path, resolved_paths.root),
            "training_history": _relative(history_path, resolved_paths.root),
            "plots": [_relative(path, resolved_paths.root) for path in plot_paths],
        },
    }

    save_agent(agent, agent_path, metadata=metadata)
    save_json(metadata, metadata_path)
    save_json(
        {
            "q_learning": q_config.as_dict(),
            "environment": environment_config.as_dict(),
            "training": training_config.as_dict(),
            "validation_seeds": list(validation_seeds),
            "test_seeds": list(test_seeds),
        },
        hyperparameters_path,
    )

    return documents
