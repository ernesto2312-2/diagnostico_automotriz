"""Consolidación de la evaluación comparativa de Random Forest y Q-Learning.

ETAPA 5. Este módulo **no entrena ni ajusta modelos**: solo reutiliza las
predicciones ya guardadas en las etapas 3 y 4, verifica que ambas corresponden a
los mismos 225 casos de ``test`` y aplica un protocolo común:

- Random Forest: sus 225 predicciones existentes.
- Q-Learning: únicamente el escenario inicial 0 (semilla 0) de cada caso.

Los nueve escenarios restantes se analizan por separado como estudio de
robustez; nunca se usan para elegir retrospectivamente un escenario "mejor".

Todos los archivos nuevos se escriben en ``reports/comparison/``. Los CSV
originales, las particiones y los modelos guardados se leen en modo solo lectura.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.catalogs import ID_COLUMN, TARGET_COLUMN
from ..data.loader import ProjectPaths, load_bundle, read_csv
from ..data.preprocessing import SupervisedData, prepare_supervised_data
from ..evaluation.metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_metrics_comparison,
    save_json,
)
from ..reinforcement.environment import (
    EnvironmentConfig,
    RewardConfig,
    build_question_texts,
)
from ..reinforcement.evaluation import (
    _build_environment,
    evaluate_agent,
    results_to_frame,
)
from ..reinforcement.q_learning import load_agent


COMPARISON_DIRNAME = "comparison"
RF_PREDICTIONS_FILENAME = "random_forest_test_predictions.csv"
QL_PREDICTIONS_FILENAME = "q_learning_test_predictions.csv"
QL_HYPERPARAMETERS_FILENAME = "hyperparameters.json"
QL_AGENT_FILENAME = "agent.json"

# Fijado antes de examinar resultados: es el primer escenario del experimento
# de la ETAPA 4, no una selección realizada sobre el conjunto de test.
PRIMARY_SCENARIO = 0

RF_REQUIRED_COLUMNS = ("case_id", "diagnosis_true", "diagnosis_pred", "correct")
QL_REQUIRED_COLUMNS = (
    "case_index",
    "case_id",
    "scenario",
    "scenario_seed",
    "true_class_index",
    "predicted_class_index",
    "correct",
    "questions",
    "reward",
    "reached_question_limit",
)
REPRODUCED_COLUMNS = (
    "case_index",
    "case_id",
    "scenario",
    "scenario_seed",
    "true_class_index",
    "predicted_class_index",
    "correct",
    "questions",
    "reward",
    "reached_question_limit",
)
METADATA_COLUMNS = ("case_id", "split", "data_origin", TARGET_COLUMN)


class ComparisonError(ValueError):
    """El protocolo común no puede aplicarse con los artefactos disponibles."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComparisonError(message)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"No se pudo leer {path}: {exc}") from exc
    _require(isinstance(document, dict), f"Se esperaba un objeto JSON en {path}")
    return dict(document)


def load_comparison_inputs(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Carga, sin escribir, los artefactos necesarios para la ETAPA 5."""

    resolved = paths or ProjectPaths()
    bundle = load_bundle(resolved)
    prepared = prepare_supervised_data(bundle.dataset, bundle.catalogs)

    rf_path = resolved.reports_dir / RF_PREDICTIONS_FILENAME
    ql_path = resolved.reports_dir / QL_PREDICTIONS_FILENAME
    hyper_path = resolved.models_dir / "q_learning" / QL_HYPERPARAMETERS_FILENAME
    for path in (rf_path, ql_path, hyper_path):
        _require(path.is_file(), f"No se encontró el artefacto de etapas anteriores: {path}")

    rf_predictions = read_csv(rf_path)
    ql_predictions = read_csv(ql_path)
    hyperparameters = _read_json(hyper_path)

    seeds = hyperparameters.get("test_seeds")
    _require(isinstance(seeds, list) and len(seeds) > 0, "Faltan las semillas de test guardadas")
    _require(
        all(not isinstance(seed, bool) and isinstance(seed, int) for seed in seeds),
        "Las semillas de test guardadas deben ser enteras",
    )
    _require(len(set(seeds)) == len(seeds), "Las semillas de test guardadas están repetidas")

    return {
        "paths": resolved,
        "dataset": bundle.dataset,
        "catalogs": bundle.catalogs,
        "prepared": prepared,
        "rf_predictions": rf_predictions,
        "ql_predictions": ql_predictions,
        "hyperparameters": hyperparameters,
        "test_seeds": tuple(int(seed) for seed in seeds),
    }


def verify_case_correspondence(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Comprueba que ambos modelos evaluaron exactamente los mismos casos de test."""

    prepared: SupervisedData = inputs["prepared"]
    dataset: pd.DataFrame = inputs["dataset"]
    rf: pd.DataFrame = inputs["rf_predictions"]
    ql: pd.DataFrame = inputs["ql_predictions"]
    seeds: tuple[int, ...] = inputs["test_seeds"]
    class_names: tuple[str, ...] = prepared.class_names
    class_to_index = {name: index for index, name in enumerate(class_names)}
    n_cases = len(prepared.X_test)
    n_scenarios = len(seeds)

    expected_ids = dataset.loc[prepared.X_test.index, ID_COLUMN].astype(str).tolist()
    expected_true_names = prepared.y_test.astype(str).tolist()
    expected_true_indices = [class_to_index[name] for name in expected_true_names]

    missing_rf = set(RF_REQUIRED_COLUMNS) - set(rf.columns)
    missing_ql = set(QL_REQUIRED_COLUMNS) - set(ql.columns)
    _require(not missing_rf, f"Faltan columnas en predicciones de Random Forest: {sorted(missing_rf)}")
    _require(not missing_ql, f"Faltan columnas en predicciones de Q-Learning: {sorted(missing_ql)}")

    _require(len(rf) == n_cases, f"Random Forest tiene {len(rf)} predicciones; se esperaban {n_cases}")
    _require(rf["case_id"].astype(str).tolist() == expected_ids, "Random Forest no conserva el orden de test")
    _require(not rf["case_id"].duplicated().any(), "Hay case_id duplicados en Random Forest")
    _require(
        not set(expected_ids) - set(rf["case_id"].astype(str)),
        "Faltan casos de test en Random Forest",
    )
    _require(
        rf["diagnosis_true"].astype(str).tolist() == expected_true_names,
        "Las etiquetas verdaderas de Random Forest no coinciden con test",
    )
    _require(
        set(rf["diagnosis_pred"].astype(str)).issubset(set(class_names)),
        "Random Forest predice una clase fuera de las 15 válidas",
    )
    rf_correct = rf["diagnosis_pred"].astype(str).to_numpy() == rf["diagnosis_true"].astype(str).to_numpy()
    _require(
        np.array_equal(rf_correct, rf["correct"].to_numpy(dtype=bool)),
        "La columna 'correct' de Random Forest no coincide con las predicciones",
    )

    _require(
        len(ql) == n_cases * n_scenarios,
        f"Q-Learning tiene {len(ql)} episodios; se esperaban {n_cases * n_scenarios}",
    )
    _require(
        sorted(ql["scenario"].astype(int).unique().tolist()) == list(range(n_scenarios)),
        "Los escenarios de Q-Learning no están identificados de 0 a 9",
    )
    for scenario, seed in enumerate(seeds):
        group = ql.loc[ql["scenario"].astype(int) == scenario]
        _require(len(group) == n_cases, f"El escenario {scenario} no tiene {n_cases} episodios")
        _require(
            group["case_index"].astype(int).tolist() == list(range(n_cases)),
            f"El escenario {scenario} no conserva el orden original de los casos",
        )
        _require(
            group["case_id"].astype(str).tolist() == expected_ids,
            f"El escenario {scenario} no usa los mismos case_id que test",
        )
        _require(
            group["scenario_seed"].astype(int).unique().tolist() == [seed],
            f"El escenario {scenario} no corresponde a la semilla guardada",
        )
        _require(
            group["true_class_index"].astype(int).tolist() == expected_true_indices,
            f"Las etiquetas verdaderas del escenario {scenario} no coinciden con test",
        )
        predicted = group["predicted_class_index"].astype(int)
        _require(
            bool(predicted.between(0, len(class_names) - 1).all()),
            f"El escenario {scenario} predice un índice de clase inválido",
        )
        ql_correct = predicted.to_numpy() == group["true_class_index"].astype(int).to_numpy()
        _require(
            np.array_equal(ql_correct, group["correct"].to_numpy(dtype=bool)),
            f"La columna 'correct' del escenario {scenario} no coincide con las predicciones",
        )
        _require(
            bool((group["questions"].astype(int) >= 0).all()),
            f"El escenario {scenario} tiene un número de preguntas negativo",
        )
        _require(
            bool(np.isfinite(group["reward"].astype(float).to_numpy()).all()),
            f"El escenario {scenario} tiene recompensas no finitas",
        )

    id_sets = {
        split: set(dataset.loc[getattr(prepared, f"X_{split}").index, ID_COLUMN].astype(str))
        for split in ("train", "validation", "test")
    }
    overlaps = {
        f"{first}_vs_{second}": len(id_sets[first] & id_sets[second])
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test"))
    }
    _require(not any(overlaps.values()), "Las particiones oficiales comparten identificadores")
    _require(
        set(prepared.feature_names).isdisjoint(set(METADATA_COLUMNS)),
        "Las características incluyen metadatos prohibidos",
    )

    return {
        "test_cases": n_cases,
        "random_forest_predictions": int(len(rf)),
        "q_learning_episodes": int(len(ql)),
        "q_learning_scenarios": n_scenarios,
        "scenario_seeds": list(seeds),
        "case_ids_match_dataset_order": True,
        "case_ids_duplicated": 0,
        "case_ids_missing": 0,
        "true_labels_match_official_test": True,
        "predicted_labels_in_valid_classes": True,
        "split_id_overlaps": overlaps,
        "metadata_used_as_features": False,
        "training_data_restriction": (
            "Las pruebas de las etapas 3 y 4 comprueban que el ajuste usa solo "
            "train/validation; la ETAPA 5 no entrena ni ajusta modelos."
        ),
        "checks_passed": True,
    }


def build_primary_predictions(inputs: Mapping[str, Any]) -> pd.DataFrame:
    """Devuelve una tabla con una predicción por modelo y caso de test."""

    prepared: SupervisedData = inputs["prepared"]
    rf: pd.DataFrame = inputs["rf_predictions"]
    ql: pd.DataFrame = inputs["ql_predictions"]
    class_names: tuple[str, ...] = prepared.class_names
    expected_ids = inputs["dataset"].loc[prepared.X_test.index, ID_COLUMN].astype(str).tolist()

    scenario_zero = ql.loc[ql["scenario"].astype(int) == PRIMARY_SCENARIO]
    _require(len(scenario_zero) == len(expected_ids), "El escenario principal no tiene 225 casos")
    _require(
        scenario_zero["case_id"].astype(str).tolist() == expected_ids,
        "El escenario principal no está alineado con el orden de test",
    )
    _require(
        rf["case_id"].astype(str).tolist() == expected_ids,
        "Random Forest no está alineado con el orden de test",
    )

    ql_true = [class_names[int(index)] for index in scenario_zero["true_class_index"].astype(int)]
    ql_pred = [class_names[int(index)] for index in scenario_zero["predicted_class_index"].astype(int)]
    frame = pd.DataFrame(
        {
            "case_index": np.arange(len(expected_ids), dtype=int),
            "case_id": expected_ids,
            "diagnosis_true": prepared.y_test.astype(str).to_numpy(),
            "random_forest_pred": rf["diagnosis_pred"].astype(str).to_numpy(),
            "q_learning_pred": ql_pred,
        }
    )
    _require(
        np.array_equal(frame["diagnosis_true"].to_numpy(), np.asarray(ql_true)),
        "Random Forest y Q-Learning no usan la misma etiqueta verdadera",
    )
    frame["random_forest_correct"] = (
        frame["random_forest_pred"] == frame["diagnosis_true"]
    ).to_numpy(dtype=bool)
    frame["q_learning_correct"] = (frame["q_learning_pred"] == frame["diagnosis_true"]).to_numpy(dtype=bool)
    frame["q_learning_questions"] = scenario_zero["questions"].astype(int).to_numpy()
    frame["q_learning_reward"] = scenario_zero["reward"].astype(float).to_numpy()
    return frame


def _name_from_true_indices(indices: Sequence[int], class_names: Sequence[str]) -> list[str]:
    return [class_names[int(index)] for index in indices]


def _name_from_pred_indices(indices: Sequence[int], class_names: Sequence[str]) -> list[str]:
    return [class_names[int(index)] for index in indices]


def compute_primary_metrics(
    primary: pd.DataFrame,
    class_names: Sequence[str],
) -> dict[str, ClassificationMetrics]:
    """Calcula métricas idénticas para ambos modelos con las mismas etiquetas."""

    return {
        "Random Forest": compute_classification_metrics(
            primary["diagnosis_true"], primary["random_forest_pred"], labels=class_names
        ),
        "Q-Learning": compute_classification_metrics(
            primary["diagnosis_true"], primary["q_learning_pred"], labels=class_names
        ),
    }


def per_class_rows(
    metrics_by_name: Mapping[str, ClassificationMetrics],
    class_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Tabla comparativa de Precision/Recall/F1 por avería."""

    rows: list[dict[str, Any]] = []
    rf_report = metrics_by_name["Random Forest"].report
    ql_report = metrics_by_name["Q-Learning"].report
    for name in class_names:
        rf_entry = rf_report.get(name, {})
        ql_entry = ql_report.get(name, {})
        rf_f1 = float(rf_entry.get("f1-score", 0.0))
        ql_f1 = float(ql_entry.get("f1-score", 0.0))
        rows.append(
            {
                "class": name,
                "support": int(rf_entry.get("support", 0)),
                "random_forest_precision": float(rf_entry.get("precision", 0.0)),
                "random_forest_recall": float(rf_entry.get("recall", 0.0)),
                "random_forest_f1": rf_f1,
                "q_learning_precision": float(ql_entry.get("precision", 0.0)),
                "q_learning_recall": float(ql_entry.get("recall", 0.0)),
                "q_learning_f1": ql_f1,
                "f1_difference_rf_minus_ql": rf_f1 - ql_f1,
            }
        )
    return rows


def analyze_q_learning_scenarios(
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Analiza los diez escenarios como evaluación complementaria de robustez."""

    ql: pd.DataFrame = inputs["ql_predictions"]
    seeds: tuple[int, ...] = inputs["test_seeds"]
    class_names: tuple[str, ...] = inputs["prepared"].class_names
    n_cases = len(inputs["prepared"].X_test)

    scenario_rows: list[dict[str, Any]] = []
    for scenario, seed in enumerate(seeds):
        group = ql.loc[ql["scenario"].astype(int) == scenario]
        true_names = _name_from_true_indices(
            group["true_class_index"].astype(int).tolist(), class_names
        )
        pred_names = _name_from_pred_indices(
            group["predicted_class_index"].astype(int).tolist(), class_names
        )
        metrics = compute_classification_metrics(true_names, pred_names, labels=class_names)
        scenario_rows.append(
            {
                "scenario": scenario,
                "scenario_seed": seed,
                "episodes": metrics.n_samples,
                "accuracy": metrics.accuracy,
                "precision_macro": metrics.precision_macro,
                "recall_macro": metrics.recall_macro,
                "f1_macro": metrics.f1_macro,
                "mean_questions": float(group["questions"].astype(float).mean()),
                "mean_reward": float(group["reward"].astype(float).mean()),
                "question_limit_rate": float(group["reached_question_limit"].astype(bool).mean()),
            }
        )
    scenario_frame = pd.DataFrame(scenario_rows)

    stability_rows: list[dict[str, Any]] = []
    for case_id, group in ql.groupby("case_id", sort=False):
        counts = group["predicted_class_index"].astype(int).value_counts()
        best_count = int(counts.max())
        modal_index = min(int(index) for index, count in counts.items() if int(count) == best_count)
        stability_rows.append(
            {
                "case_id": str(case_id),
                "scenarios": int(len(group)),
                "distinct_predictions": int(counts.size),
                "modal_prediction": class_names[modal_index],
                "modal_agreement": best_count / len(group),
                "all_scenarios_agree": bool(counts.size == 1),
                "correct_scenarios": int(group["correct"].astype(bool).sum()),
            }
        )
    stability_frame = pd.DataFrame(stability_rows)
    _require(len(stability_frame) == n_cases, "El análisis de estabilidad no cubre los 225 casos")

    by_questions = (
        ql.groupby("questions", sort=True)
        .agg(
            episodes=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_reward=("reward", "mean"),
            question_limit_rate=("reached_question_limit", "mean"),
        )
        .reset_index()
    )
    by_questions["share"] = by_questions["episodes"] / len(ql)

    overall_true = _name_from_true_indices(
        ql["true_class_index"].astype(int).tolist(), class_names
    )
    overall_pred = _name_from_pred_indices(
        ql["predicted_class_index"].astype(int).tolist(), class_names
    )
    overall = compute_classification_metrics(overall_true, overall_pred, labels=class_names)
    questions = ql["questions"].astype(int).to_numpy()
    rewards = ql["reward"].astype(float).to_numpy()
    accuracies = scenario_frame["accuracy"].tolist()

    summary = {
        **overall.summary(),
        "episodes": int(len(ql)),
        "mean_questions": float(questions.mean()),
        "median_questions": float(np.median(questions)),
        "max_questions": int(questions.max()),
        "question_limit_rate": float(ql["reached_question_limit"].astype(bool).mean()),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=0)),
        "cases": n_cases,
        "cases_with_identical_prediction": int(stability_frame["all_scenarios_agree"].sum()),
        "rate_cases_with_identical_prediction": float(stability_frame["all_scenarios_agree"].mean()),
        "mean_distinct_predictions_per_case": float(stability_frame["distinct_predictions"].mean()),
        "mean_modal_agreement": float(stability_frame["modal_agreement"].mean()),
        "scenario_accuracy_min": float(min(accuracies)),
        "scenario_accuracy_max": float(max(accuracies)),
        "scenario_accuracy_range": float(max(accuracies) - min(accuracies)),
        "scenario_accuracy_std": float(np.std(accuracies, ddof=0)),
        "share_episodes_without_questions": float(
            (by_questions.loc[by_questions["questions"] == 0, "share"].sum())
        ),
    }
    return {
        "summary": summary,
        "scenarios": scenario_frame,
        "stability_by_case": stability_frame,
        "questions_distribution": by_questions,
    }


def verify_scenario_zero_reproduction(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Repite el escenario 0 con el agente guardado, sin reentrenar ni actualizar Q."""

    prepared: SupervisedData = inputs["prepared"]
    hyper: Mapping[str, Any] = inputs["hyperparameters"]
    ql: pd.DataFrame = inputs["ql_predictions"]
    seeds: tuple[int, ...] = inputs["test_seeds"]
    paths: ProjectPaths = inputs["paths"]

    environment_block = hyper.get("environment")
    _require(isinstance(environment_block, Mapping), "Falta la configuración del entorno guardada")
    reward_block = environment_block.get("rewards")
    _require(isinstance(reward_block, Mapping), "Falta la configuración de recompensas guardada")
    config = EnvironmentConfig(
        rewards=RewardConfig(
            question_cost=float(reward_block["question_cost"]),
            correct_diagnosis=float(reward_block["correct_diagnosis"]),
            incorrect_diagnosis=float(reward_block["incorrect_diagnosis"]),
            max_questions=int(reward_block["max_questions"]),
        ),
        initial_reveal_fraction=float(environment_block["initial_reveal_fraction"]),
    )
    question_texts = build_question_texts(inputs["catalogs"].symptoms, prepared.feature_names)
    environment = _build_environment(
        prepared.X_test,
        prepared.y_test,
        inputs["dataset"],
        prepared,
        question_texts,
        config,
    )
    agent, _ = load_agent(paths.models_dir / "q_learning" / QL_AGENT_FILENAME)
    replayed = results_to_frame(evaluate_agent(agent, environment, seeds=(seeds[0],)))
    stored = ql.loc[ql["scenario"].astype(int) == PRIMARY_SCENARIO].reset_index(drop=True)

    comparisons = {
        column: bool(
            np.array_equal(replayed[column].to_numpy(), stored[column].to_numpy())
        )
        for column in REPRODUCED_COLUMNS
    }
    return {
        "scenario": PRIMARY_SCENARIO,
        "scenario_seed": int(seeds[0]),
        "replayed_episodes": int(len(replayed)),
        "stored_episodes": int(len(stored)),
        "column_matches": comparisons,
        "reproduced_exactly": bool(all(comparisons.values())),
        "policy": "greedy (epsilon=0), sin actualizaciones Q",
        "note": (
            "Reevaluación del agente guardado; no hubo entrenamiento, ajuste ni "
            "modificación de models/q_learning/agent.json."
        ),
    }


def _top_confusions(metrics: ClassificationMetrics, limit: int = 3) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    matrix = metrics.confusion
    for real_index, real_name in enumerate(metrics.labels):
        for pred_index, pred_name in enumerate(metrics.labels):
            count = int(matrix[real_index, pred_index])
            if real_index != pred_index and count > 0:
                pairs.append({"real": real_name, "predicted": pred_name, "cases": count})
    return sorted(pairs, key=lambda item: (-item["cases"], item["real"], item["predicted"]))[:limit]


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(header) for header in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _format(value: float) -> str:
    return f"{float(value):.4f}".replace(".", ",")


def _write_report(document: Mapping[str, Any], output_dir: Path) -> Path:
    verification = document["verification"]
    primary = document["primary_comparison"]
    rf_metrics = primary["random_forest"]
    ql_metrics = primary["q_learning"]
    scenarios = document["q_learning_complementary"]["summary"]
    class_rows = document["per_class_metrics"]
    reproduction = document["reproducibility"]
    n_cases = verification["test_cases"]

    rf_top = sorted(class_rows, key=lambda row: row["f1_difference_rf_minus_ql"], reverse=True)[:3]
    ql_top = sorted(class_rows, key=lambda row: row["f1_difference_rf_minus_ql"])[:3]

    lines: list[str] = [
        "# Informe técnico — ETAPA 5: auditoría y consolidación de la evaluación",
        "",
        f"Generado: {document['generated_utc']}. Datos: **sintéticos**. "
        "Prototipo académico; no constituye diagnóstico profesional.",
        "",
        "## 1. Objetivo y alcance",
        "",
        "Verificar que Random Forest y Q-Learning se comparan sobre exactamente los "
        f"mismos {n_cases} casos de `test` y calcular métricas equivalentes con una "
        "predicción por modelo y caso. No se reentrenaron modelos, no se cambiaron "
        "hiperparámetros, no se modificaron los CSV originales ni las particiones.",
        "",
        "## 2. Protocolo común aplicado",
        "",
        "- Random Forest: las 225 predicciones guardadas en la ETAPA 3.",
        "- Q-Learning: únicamente el escenario inicial 0 (semilla 0) de la ETAPA 4.",
        "- Mismo orden de casos, mismas etiquetas y mismas 15 clases para ambos.",
        "- Métricas calculadas con la misma función (`compute_classification_metrics`).",
        "- Los 2.250 episodios completos se analizan aparte como prueba de robustez; "
        "no se usaron para elegir el escenario principal.",
        "",
        "## 3. Verificación de casos",
        "",
        _markdown_table(
            ("Comprobación", "Resultado"),
            (
                ("Casos de test", verification["test_cases"]),
                ("Predicciones de Random Forest", verification["random_forest_predictions"]),
                ("Episodios de Q-Learning", verification["q_learning_episodes"]),
                ("Escenarios identificados", verification["q_learning_scenarios"]),
                ("Mismo orden de case_id", "sí"),
                ("case_id duplicados o ausentes", "0"),
                ("Etiquetas verdaderas coincidentes", "sí"),
                ("Predicciones dentro de las 15 clases", "sí"),
                ("Solapamiento de IDs entre particiones", verification["split_id_overlaps"]),
                ("Metadatos usados como características", "no"),
                ("Restricción de entrenamiento", verification["training_data_restriction"]),
            ),
        ),
        "",
        "## 4. Comparación principal (una predicción por modelo y caso)",
        "",
        _markdown_table(
            ("Modelo", "Accuracy", "Precision macro", "Recall macro", "F1 macro", "Casos"),
            (
                (
                    "Random Forest",
                    _format(rf_metrics["accuracy"]),
                    _format(rf_metrics["precision_macro"]),
                    _format(rf_metrics["recall_macro"]),
                    _format(rf_metrics["f1_macro"]),
                    rf_metrics["n_samples"],
                ),
                (
                    "Q-Learning (escenario 0)",
                    _format(ql_metrics["accuracy"]),
                    _format(ql_metrics["precision_macro"]),
                    _format(ql_metrics["recall_macro"]),
                    _format(ql_metrics["f1_macro"]),
                    ql_metrics["n_samples"],
                ),
            ),
        ),
        "",
        "Random Forest obtiene el mayor valor en las cuatro métricas bajo este protocolo. "
        "La diferencia no se atribuye únicamente al algoritmo: Random Forest recibe los "
        "30 síntomas completos y Q-Learning parte de información parcial, con una tabla Q "
        "dispersa y respuestas simuladas.",
        "",
        "## 5. Resultados por clase (F1)",
        "",
        _markdown_table(
            ("Avería", "n", "F1 RF", "F1 QL", "Diferencia"),
            (
                (
                    row["class"],
                    row["support"],
                    _format(row["random_forest_f1"]),
                    _format(row["q_learning_f1"]),
                    _format(row["f1_difference_rf_minus_ql"]),
                )
                for row in class_rows
            ),
        ),
        "",
        "Mayores diferencias a favor de Random Forest: "
        + ", ".join(f"{row['class']} ({_format(row['f1_difference_rf_minus_ql'])})" for row in rf_top)
        + ".",
        "",
        "Clases con menor diferencia a favor de Random Forest (Q-Learning relativamente más cercano): "
        + ", ".join(f"{row['class']} ({_format(row['f1_difference_rf_minus_ql'])})" for row in ql_top)
        + ".",
        "",
        "Confusiones más frecuentes (Random Forest):\n\n"
        + _markdown_table(
            ("Clase real", "Predicha", "Casos"),
            (
                (item["real"], item["predicted"], item["cases"])
                for item in document["top_confusions"]["Random Forest"]
            ),
        ),
        "",
        "Confusiones más frecuentes (Q-Learning):\n\n"
        + _markdown_table(
            ("Clase real", "Predicha", "Casos"),
            (
                (item["real"], item["predicted"], item["cases"])
                for item in document["top_confusions"]["Q-Learning"]
            ),
        ),
        "",
        "## 6. Análisis complementario de Q-Learning (2.250 episodios)",
        "",
        "Estos resultados describen estabilidad ante distintas informaciones iniciales; "
        "**no son 2.250 casos independientes**.",
        "",
        _markdown_table(
            ("Indicador", "Valor"),
            (
                ("Accuracy global", _format(scenarios["accuracy"])),
                ("Precision macro", _format(scenarios["precision_macro"])),
                ("Recall macro", _format(scenarios["recall_macro"])),
                ("F1 macro", _format(scenarios["f1_macro"])),
                ("Preguntas medias", _format(scenarios["mean_questions"])),
                ("Mediana de preguntas", _format(scenarios["median_questions"])),
                ("Máximo de preguntas", scenarios["max_questions"]),
                ("Recompensa media", _format(scenarios["mean_reward"])),
                ("Tasa límite de preguntas", _format(scenarios["question_limit_rate"])),
                ("Casos con la misma predicción en los 10 escenarios", scenarios["cases_with_identical_prediction"]),
                ("Proporción de casos estables", _format(scenarios["rate_cases_with_identical_prediction"])),
                ("Predicciones distintas medias por caso", _format(scenarios["mean_distinct_predictions_per_case"])),
                ("Acuerdo modal medio", _format(scenarios["mean_modal_agreement"])),
                ("Accuracy mínimo entre escenarios", _format(scenarios["scenario_accuracy_min"])),
                ("Accuracy máximo entre escenarios", _format(scenarios["scenario_accuracy_max"])),
                ("Rango de accuracy entre escenarios", _format(scenarios["scenario_accuracy_range"])),
            ),
        ),
        "",
        "La mayoría de los episodios no requiere preguntas adicionales; cuando el agente "
        "pregunta suele encontrarse en situaciones ambiguas. El detalle completo está en "
        "`scenario_metrics.csv`, `question_distribution.csv` y `stability_by_case.csv`.",
        "",
        "## 7. Respuestas a las preguntas de análisis",
        "",
        "1. **Mejor resultado en la comparación principal:** Random Forest, en las cuatro "
        "métricas, con el mismo protocolo de 225 casos y una predicción por modelo.",
        "2. **Averías favorables a cada método:** véase la tabla por clase y las listas "
        "anteriores; las diferencias se interpretan con cautela por el reducido soporte "
        "(15 casos por clase en test).",
        "3. **Clases con más confusiones:** las listas de pares real/predicho de la "
        "sección 5; se concentran en síntomas compartidos y patrones sintéticos ambiguos.",
        "4. **Preguntas de Q-Learning:** media "
        f"{_format(scenarios['mean_questions'])}, mediana {_format(scenarios['median_questions'])}; "
        f"{_format(scenarios['share_episodes_without_questions'])} de los episodios no pregunta.",
        "5. **Estabilidad:** "
        f"{_format(scenarios['rate_cases_with_identical_prediction'])} de los casos mantiene "
        "el mismo prediagnóstico en los diez escenarios; el rango de accuracy entre "
        f"escenarios es de {_format(scenarios['scenario_accuracy_range'])}.",
        "6. **Diferencia de mecanismos:** clasificación directa con información completa "
        "frente a política secuencial con información parcial, coste por pregunta y "
        "recompensa final. No son procedimientos intercambiables.",
        "7. **Limitaciones:** dataset sintético con anclas artificiales y patrones "
        "repetidos, simulación de respuestas, estado disperso con baja generalización, "
        "muestras pequeñas por clase y ninguna validación en taller real.",
        "",
        "## 8. Reproducibilidad del escenario principal",
        "",
        f"Escenario {reproduction['scenario']}, semilla {reproduction['scenario_seed']}: "
        f"reproducido exactamente = {reproduction['reproduced_exactly']} "
        f"({reproduction['replayed_episodes']} episodios comparados). "
        + reproduction["note"],
        "",
        "## 9. Limitaciones que permanecen",
        "",
        "- Los resultados no son evidencia de eficacia en un taller real.",
        "- La comparación principal fija el escenario 0 por protocolo; otras "
        "condiciones iniciales producen resultados diferentes (sección 6).",
        "- La implementación de Q-Learning guardada pregunta por síntomas observables, "
        "con límite de 10 preguntas y coste −0,2; difiere del diseño original de 15 "
        "pruebas diagnósticas de `AGENTS.md`, documentado en la ETAPA 4. Esta etapa "
        "no modifica ese funcionamiento.",
        "- El análisis por clase usa 15 casos por clase en test: las diferencias "
        "puntuales no son conclusiones estadísticas robustas.",
        "- La interfaz Streamlit y las pruebas integrales finales siguen pendientes.",
        "",
        "## 10. Artefactos generados",
        "",
        "\n".join(f"- `{path}`" for path in document["artifacts"]["files"]),
        "",
    ]
    destination = output_dir / "informe_etapa_5.md"
    destination.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return destination


def _to_confusion_frame(metrics: ClassificationMetrics) -> pd.DataFrame:
    frame = pd.DataFrame(metrics.confusion, index=list(metrics.labels), columns=list(metrics.labels))
    return frame.reset_index(names="clase_real")


def _plot_scenario_accuracy(scenarios: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"S{int(row.scenario)}\n(seed {int(row.scenario_seed)})" for row in scenarios.itertuples()]
    values = scenarios["accuracy"].astype(float).to_numpy()
    ax.bar(labels, values, color="#4C72B0", label="Accuracy por escenario")
    mean_value = float(values.mean())
    ax.axhline(mean_value, color="#C44E52", linestyle="--", label=f"Media = {mean_value:.3f}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Escenario inicial de Q-Learning")
    ax.set_ylabel("Accuracy (proporción de 225 casos)")
    ax.set_title("Q-Learning: accuracy por escenario inicial (2.250 episodios)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_question_distribution(distribution: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    counts = distribution["questions"].astype(int).to_numpy()
    labels = [str(count) for count in counts]
    bars = ax.bar(labels, distribution["share"].astype(float), color="#8172B2", label="Episodios")
    for bar, value in zip(bars, distribution["share"].astype(float)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Número de preguntas realizadas por episodio")
    ax.set_ylabel("Proporción de los 2.250 episodios")
    ax.set_title("Q-Learning: distribución de preguntas en test")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_per_class_f1(rows: pd.DataFrame, path: Path) -> Path:
    frame = rows.sort_values("f1_difference_rf_minus_ql", ascending=True)
    y = np.arange(len(frame))
    height = 0.38
    fig, ax = plt.subplots(figsize=(10, max(7.0, 0.42 * len(frame) + 2.0)))
    ax.barh(
        y + height / 2,
        frame["random_forest_f1"].astype(float),
        height=height,
        label="Random Forest",
        color="#4C72B0",
    )
    ax.barh(
        y - height / 2,
        frame["q_learning_f1"].astype(float),
        height=height,
        label="Q-Learning (escenario 0)",
        color="#55A868",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(frame["class"].tolist(), fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score (proporción)")
    ax.set_ylabel("Avería")
    ax.set_title("F1 por avería: comparación principal (225 casos)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_comparison_experiment(
    *,
    paths: ProjectPaths | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Ejecuta la ETAPA 5 completa y devuelve el documento de resultados."""

    inputs = load_comparison_inputs(paths)
    verification = verify_case_correspondence(inputs)
    primary = build_primary_predictions(inputs)
    metrics_by_name = compute_primary_metrics(primary, inputs["prepared"].class_names)
    class_rows = per_class_rows(metrics_by_name, inputs["prepared"].class_names)
    complementary = analyze_q_learning_scenarios(inputs)
    reproduction = verify_scenario_zero_reproduction(inputs)

    document: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "objective": "Comparación equivalente sobre los mismos 225 casos de test",
            "random_forest_source": RF_PREDICTIONS_FILENAME,
            "q_learning_source": QL_PREDICTIONS_FILENAME,
            "primary_q_learning_scenario": PRIMARY_SCENARIO,
            "primary_q_learning_seed": int(inputs["test_seeds"][PRIMARY_SCENARIO]),
            "primary_predictions_per_model": int(len(primary)),
            "macro_average": True,
            "additional_scenarios_purpose": "análisis complementario de robustez, no selección de escenario",
            "retraining": False,
            "hyperparameter_tuning": False,
            "data_modified": False,
        },
        "verification": verification,
        "primary_comparison": {
            "random_forest": metrics_by_name["Random Forest"].as_dict(),
            "q_learning": metrics_by_name["Q-Learning"].as_dict(),
            "note": (
                "Una predicción por modelo y caso. Las métricas históricas de Q-Learning "
                "(2.250 episodios) se conservan en reports/q_learning_metrics.json y se "
                "reportan aquí como análisis complementario."
            ),
        },
        "per_class_metrics": class_rows,
        "top_confusions": {
            name: _top_confusions(metrics_by_name[name])
            for name in ("Random Forest", "Q-Learning")
        },
        "q_learning_complementary": {
            "summary": complementary["summary"],
            "scenarios": complementary["scenarios"].to_dict(orient="records"),
            "questions_distribution": complementary["questions_distribution"].to_dict(orient="records"),
            "stability_by_case_rows": int(len(complementary["stability_by_case"])),
            "note": "2.250 episodios sobre 225 casos; no son muestras independientes.",
        },
        "reproducibility": reproduction,
        "historical_results_unchanged": {
            "random_forest_test_accuracy": float(
                _read_json(inputs["paths"].reports_dir / "random_forest_metrics.json")["test"]["accuracy"]
            ),
            "q_learning_test_accuracy_2250_episodes": float(
                _read_json(inputs["paths"].reports_dir / "q_learning_metrics.json")["test"]["accuracy"]
            ),
            "note": "Valores leídos de las etapas 3 y 4; no se sobrescribieron.",
        },
        "limitations": [
            "Dataset sintético con anclas muy diferenciadas y patrones repetidos.",
            "Simulación de respuestas; no hay resultados de pruebas físicas reales.",
            "Quince casos por clase en test: las diferencias por clase son sensibles a la muestra.",
            "El escenario principal se fija por protocolo, no por rendimiento observado.",
            "Q-Learning usa un estado disperso con generalización limitada.",
        ],
        "artifacts": {"directory": None, "files": []},
    }

    if not save:
        return document

    output_dir = inputs["paths"].reports_dir / COMPARISON_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)
    document["artifacts"]["directory"] = output_dir.relative_to(inputs["paths"].root).as_posix()

    written: list[str] = []

    def relative(path: Path) -> str:
        return path.relative_to(inputs["paths"].root).as_posix()

    primary.to_csv(output_dir / "primary_predictions.csv", index=False, encoding="utf-8")
    written.append(relative(output_dir / "primary_predictions.csv"))

    class_frame = pd.DataFrame(class_rows)
    class_frame.to_csv(output_dir / "per_class_metrics.csv", index=False, encoding="utf-8")
    written.append(relative(output_dir / "per_class_metrics.csv"))

    for name, filename in (
        ("Random Forest", "confusion_random_forest.csv"),
        ("Q-Learning", "confusion_q_learning.csv"),
    ):
        path = output_dir / filename
        _to_confusion_frame(metrics_by_name[name]).to_csv(path, index=False, encoding="utf-8")
        written.append(relative(path))

    complementary["scenarios"].to_csv(output_dir / "scenario_metrics.csv", index=False, encoding="utf-8")
    written.append(relative(output_dir / "scenario_metrics.csv"))
    complementary["questions_distribution"].to_csv(
        output_dir / "question_distribution.csv", index=False, encoding="utf-8"
    )
    written.append(relative(output_dir / "question_distribution.csv"))
    complementary["stability_by_case"].to_csv(
        output_dir / "stability_by_case.csv", index=False, encoding="utf-8"
    )
    written.append(relative(output_dir / "stability_by_case.csv"))

    metrics_path = save_json(document, output_dir / "metrics_summary.json")
    written.append(relative(metrics_path))

    paths_to_plots = [
        plot_metrics_comparison(
            metrics_by_name,
            output_dir / "metrics_comparison.png",
            title="Comparación principal: mismos 225 casos de test",
        ),
        plot_confusion_matrix(
            metrics_by_name["Random Forest"].confusion,
            metrics_by_name["Random Forest"].labels,
            output_dir / "confusion_random_forest.png",
            title="Random Forest: matriz de confusión (225 casos)",
        ),
        plot_confusion_matrix(
            metrics_by_name["Q-Learning"].confusion,
            metrics_by_name["Q-Learning"].labels,
            output_dir / "confusion_q_learning.png",
            title="Q-Learning: matriz de confusión (escenario 0, 225 casos)",
        ),
        _plot_scenario_accuracy(
            complementary["scenarios"], output_dir / "q_learning_scenario_accuracy.png"
        ),
        _plot_question_distribution(
            complementary["questions_distribution"],
            output_dir / "q_learning_question_distribution.png",
        ),
        _plot_per_class_f1(class_frame, output_dir / "per_class_f1_comparison.png"),
    ]
    written.extend(relative(path) for path in paths_to_plots)

    report_path = output_dir / "informe_etapa_5.md"
    document["artifacts"]["files"] = written + [relative(report_path)]
    save_json(document, output_dir / "metrics_summary.json")
    _write_report(document, output_dir)
    return document


if __name__ == "__main__":
    result = run_comparison_experiment()
    print(json.dumps(result["protocol"], ensure_ascii=False, indent=2))
    print(json.dumps(result["verification"], ensure_ascii=False, indent=2))
    for model_name, metrics in result["primary_comparison"].items():
        if model_name == "note":
            continue
        print(model_name, metrics["accuracy"], metrics["f1_macro"])
