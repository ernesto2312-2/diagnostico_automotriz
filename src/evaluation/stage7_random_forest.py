"""Evaluación experimental de Random Forest sobre el modelo ya guardado.

ETAPA 7. Este módulo **no entrena ni ajusta**. Carga
``models/random_forest/random_forest.joblib``, predice los 225 casos oficiales
de ``test`` con el mismo orden de columnas usado al entrenar y calcula métricas,
matriz de confusión, análisis por clase y análisis de patrones repetidos.

Todos los resultados nuevos se escriben en ``reports/stage7/``. Los datos y el
modelo original se leen en modo solo lectura.
"""

from __future__ import annotations

import sys
from math import ceil
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.catalogs import ID_COLUMN, assert_feature_columns_safe
from ..supervised.random_forest import load_model, predict
from .comparison import _to_confusion_frame, _top_confusions
from .metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    save_json,
)
from .stage7_common import (
    Stage7Inputs,
    docs_dir,
    integrity_section,
    load_stage7_inputs,
    relative_path,
    stage7_dir,
    weighted_f1,
)


def _per_class_rows(metrics: ClassificationMetrics, predictions: np.ndarray) -> list[dict[str, Any]]:
    """Tabla por avería con soporte, aciertos y predicciones emitidas."""

    predicted_counts = pd.Series(predictions.astype(str)).value_counts().to_dict()
    rows: list[dict[str, Any]] = []
    for label in metrics.labels:
        entry = metrics.report.get(label, {})
        rows.append(
            {
                "class": label,
                "support": int(entry.get("support", 0)),
                "precision": float(entry.get("precision", 0.0)),
                "recall": float(entry.get("recall", 0.0)),
                "f1": float(entry.get("f1-score", 0.0)),
                "predicted_count": int(predicted_counts.get(label, 0)),
            }
        )
    return rows


def _pattern_analysis(
    inputs: Stage7Inputs,
    predictions: np.ndarray,
) -> dict[str, Any]:
    """Desempeño según la frecuencia del patrón de 30 síntomas en train.

    No se eliminan filas: solo se estratifica la evaluación para hacer visible
    el efecto de los patrones repetidos y de los patrones no vistos.
    """

    prepared = inputs.prepared
    train_patterns: dict[tuple[int, ...], int] = {}
    for row in prepared.X_train.to_numpy().tolist():
        pattern = tuple(int(value) for value in row)
        train_patterns[pattern] = train_patterns.get(pattern, 0) + 1

    test_patterns = [
        tuple(int(value) for value in row) for row in prepared.X_test.to_numpy().tolist()
    ]
    frequencies = np.asarray(
        [train_patterns.get(pattern, 0) for pattern in test_patterns], dtype=int
    )
    buckets = (
        ("sin_patron_en_train", frequencies == 0),
        ("patrón_visto_una_vez", frequencies == 1),
        ("patrón_repetido_en_train", frequencies >= 2),
    )

    rows: list[dict[str, Any]] = []
    for name, mask in buckets:
        if not bool(mask.any()):
            continue
        subset_metrics = compute_classification_metrics(
            prepared.y_test.loc[mask],
            predictions[mask],
            labels=prepared.class_names,
        )
        rows.append(
            {
                "bucket": name,
                "cases": int(mask.sum()),
                "accuracy": subset_metrics.accuracy,
                "precision_macro": subset_metrics.precision_macro,
                "recall_macro": subset_metrics.recall_macro,
                "f1_macro": subset_metrics.f1_macro,
            }
        )

    test_counts: dict[tuple[int, ...], int] = {}
    for pattern in test_patterns:
        test_counts[pattern] = test_counts.get(pattern, 0) + 1
    duplicate_patterns = sum(1 for count in test_counts.values() if count > 1)

    return {
        "definition": (
            "Frecuencia con la que el vector completo de 30 síntomas de un caso de test "
            "aparece en los 1.050 casos de train. No modifica el dataset."
        ),
        "buckets": rows,
        "unseen_cases": int((frequencies == 0).sum()),
        "seen_cases": int((frequencies > 0).sum()),
        "mean_train_frequency": float(frequencies.mean()),
        "max_train_frequency": int(frequencies.max()),
        "test_patterns_repeated_within_test": duplicate_patterns,
        "note": (
            "Los patrones idénticos pueden explicar parte del resultado. Esta tabla "
            "describe sensibilidad, no una estimación de rendimiento en vehículos reales."
        ),
    }


def _analysis_text(
    per_class: list[dict[str, Any]],
    pattern: Mapping[str, Any],
) -> dict[str, Any]:
    """Resumen automatizado de clasientes, confusiones y tendencias."""

    ranked = sorted(per_class, key=lambda row: (-row["f1"], row["class"]))
    best = ranked[0]
    worst = ranked[-1]
    buckets = pattern["buckets"]
    by_accuracy = sorted(buckets, key=lambda row: -row["accuracy"])
    sorted_by_prediction = sorted(per_class, key=lambda row: (-row["predicted_count"], row["class"]))
    return {
        "best_class": {"class": best["class"], "f1": best["f1"]},
        "worst_class": {"class": worst["class"], "f1": worst["f1"]},
        "classes_below_0_85_f1": [row["class"] for row in ranked if row["f1"] < 0.85],
        "most_predicted_classes": [row["class"] for row in sorted_by_prediction[:3]],
        "least_predicted_classes": [row["class"] for row in sorted_by_prediction[-3:]],
        "pattern_bucket_with_highest_accuracy": {
            "bucket": by_accuracy[0]["bucket"],
            "accuracy": by_accuracy[0]["accuracy"],
        },
        "pattern_bucket_with_lowest_accuracy": {
            "bucket": by_accuracy[-1]["bucket"],
            "accuracy": by_accuracy[-1]["accuracy"],
        },
        "note": (
            "Las 15 clases tienen 15 casos de test. Una clase con F1 bajo puede deberse "
            "a muy pocos casos; no se interpreta como una propiedad clínica de la avería."
        ),
    }


def _partial_information_analysis(
    inputs: Stage7Inputs,
    model: Any,
    *,
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Sensibilidad del modelo a información incompleta de síntomas.

    Random Forest no puede representar "síntoma desconocido": su entrada es un
    vector binario. Por eso los síntomas no revelados se codifican como 0
    (ausentes). Esta aproximación **no es equivalente** a las máscaras de
    Q-Learning y se documenta explícitamente como limitación.
    """

    prepared = inputs.prepared
    X_values = prepared.X_test.to_numpy(dtype=int)
    fraction = inputs.env_config.initial_reveal_fraction
    rows: list[dict[str, Any]] = []

    for scenario, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        masked = np.zeros_like(X_values)
        for case_index, symptoms in enumerate(X_values):
            positive_indices = np.flatnonzero(symptoms)
            if positive_indices.size == 0:
                continue
            count = min(
                max(1, int(ceil(positive_indices.size * fraction))),
                int(positive_indices.size),
            )
            chosen = rng.choice(positive_indices, size=count, replace=False)
            masked[case_index, chosen] = 1

        frame = pd.DataFrame(
            masked, columns=list(prepared.feature_names), index=prepared.X_test.index
        )
        predictions = predict(model, frame)
        metrics = compute_classification_metrics(
            prepared.y_test, predictions, labels=prepared.class_names
        )
        rows.append(
            {
                "scenario": scenario,
                "scenario_seed": int(seed),
                "initial_reveal_fraction": float(fraction),
                "accuracy": metrics.accuracy,
                "precision_macro": metrics.precision_macro,
                "recall_macro": metrics.recall_macro,
                "f1_macro": metrics.f1_macro,
            }
        )

    no_info_predictions = predict(
        model,
        pd.DataFrame(
            np.zeros_like(X_values),
            columns=list(prepared.feature_names),
            index=prepared.X_test.index,
        ),
    )
    no_info_metrics = compute_classification_metrics(
        prepared.y_test, no_info_predictions, labels=prepared.class_names
    )
    first = rows[0]
    return {
        "partial_scenarios": rows,
        "primary_partial": first,
        "without_any_symptom": {
            "accuracy": no_info_metrics.accuracy,
            "precision_macro": no_info_metrics.precision_macro,
            "recall_macro": no_info_metrics.recall_macro,
            "f1_macro": no_info_metrics.f1_macro,
        },
        "limitation": (
            "Los síntomas no revelados se codifican como ausentes porque Random Forest "
            "exige los 30 valores. No es comparable directamente con las máscaras "
            "known_mask/positive_mask de Q-Learning."
        ),
    }


def run_stage7_random_forest(
    *,
    paths: Any = None,
    save: bool = True,
    inputs: Stage7Inputs | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evalúa el modelo guardado y devuelve un documento serializable."""

    resolved_inputs = inputs or load_stage7_inputs(paths)
    scenario_seeds = tuple(seeds) if seeds is not None else resolved_inputs.test_seeds
    prepared = resolved_inputs.prepared
    model_path = resolved_inputs.paths.models_dir / "random_forest" / "random_forest.joblib"
    loaded = load_model(model_path)

    if tuple(loaded.feature_names) != tuple(prepared.feature_names):
        raise ValueError("El modelo guardado no coincide con el orden oficial de características")
    if tuple(loaded.class_names) != tuple(prepared.class_names):
        raise ValueError("El modelo guardado no coincide con las 15 clases oficiales")
    assert_feature_columns_safe(loaded.feature_names)

    X_test = prepared.X_test
    start = perf_counter()
    predictions = predict(loaded.model, X_test)
    batch_seconds = perf_counter() - start

    single_start = perf_counter()
    for index in range(len(X_test)):
        predict(loaded.model, X_test.iloc[[index]])
    single_loop_seconds = perf_counter() - single_start

    metrics = compute_classification_metrics(
        prepared.y_test, predictions, labels=prepared.class_names
    )
    case_ids = (
        resolved_inputs.dataset.loc[X_test.index, ID_COLUMN].astype(str).reset_index(drop=True)
    )
    predictions_frame = pd.DataFrame(
        {
            "case_id": case_ids,
            "diagnosis_true": prepared.y_test.reset_index(drop=True).astype(str),
            "diagnosis_pred": pd.Series(predictions.astype(str)),
        }
    )
    predictions_frame["correct"] = (
        predictions_frame["diagnosis_true"] == predictions_frame["diagnosis_pred"]
    )

    per_class = _per_class_rows(metrics, predictions)
    pattern = _pattern_analysis(resolved_inputs, predictions)
    document: dict[str, Any] = {
        "protocol": {
            "objective": "Evaluar el modelo guardado sobre el conjunto de prueba oficial",
            "model_path": relative_path(model_path, resolved_inputs.paths.root),
            "split": "test",
            "n_cases": int(len(X_test)),
            "partial_information_seeds": list(scenario_seeds),
            "feature_names": list(prepared.feature_names),
            "class_names": list(prepared.class_names),
            "excluded_columns": ["case_id", "split", "diagnosis", "data_origin"],
            "retraining": False,
            "hyperparameter_tuning": False,
            "test_labels_used_for": "cálculo de métricas, después de predecir",
            "data_origin": "synthetic",
            "warning": (
                "Los votos del bosque no son probabilidades clínicas calibradas; "
                "los resultados no son evidencia de rendimiento en talleres."
            ),
        },
        "metrics": {
            **metrics.summary(),
            "f1_weighted": weighted_f1(
                prepared.y_test, predictions, labels=prepared.class_names
            ),
            "labels": list(metrics.labels),
            "classification_report": metrics.report,
            "confusion_matrix": metrics.confusion.astype(int).tolist(),
        },
        "predictions": predictions_frame.to_dict(orient="records"),
        "per_class_metrics": per_class,
        "top_confusions": _top_confusions(metrics, limit=10),
        "pattern_analysis": pattern,
        "partial_information_analysis": _partial_information_analysis(
            resolved_inputs, loaded.model, seeds=scenario_seeds
        ),
        "inference_time": {
            "batch_seconds": float(batch_seconds),
            "batch_ms_per_case": float(1000.0 * batch_seconds / len(X_test)),
            "single_case_loop_seconds": float(single_loop_seconds),
            "single_case_loop_ms_per_case": float(1000.0 * single_loop_seconds / len(X_test)),
            "note": (
                "Tiempos de una ejecución local con Python "
                + sys.version.split()[0]
                + "; dependen del equipo y no miden calidad diagnóstica."
            ),
        },
        "analysis": _analysis_text(per_class, pattern),
        "integrity": integrity_section(resolved_inputs),
    }

    if save:
        output = stage7_dir(resolved_inputs.paths)
        output.mkdir(parents=True, exist_ok=True)
        save_json(document, output / "rf_results.json")
        predictions_frame.to_csv(output / "rf_predictions.csv", index=False, encoding="utf-8")
        pd.DataFrame(per_class).to_csv(
            output / "rf_per_class_metrics.csv", index=False, encoding="utf-8"
        )
        _to_confusion_frame(metrics).to_csv(
            output / "rf_confusion_matrix.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(pattern["buckets"]).to_csv(
            output / "rf_pattern_analysis.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(document["partial_information_analysis"]["partial_scenarios"]).to_csv(
            output / "rf_partial_information.csv", index=False, encoding="utf-8"
        )
        plot_confusion_matrix(
            metrics.confusion,
            metrics.labels,
            output / "rf_confusion_matrix.png",
            title="Random Forest: matriz de confusión en test (modelo guardado)",
        )
        # El directorio docs se crea aquí para que el informe pueda escribirse después.
        docs_dir(resolved_inputs.paths).mkdir(parents=True, exist_ok=True)

    return document


if __name__ == "__main__":
    import json

    result = run_stage7_random_forest()
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2, default=str))
