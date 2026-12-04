"""Ejecución completa de la ETAPA 3 para Random Forest.

Flujo deliberado:
1. Cargar y validar el dataset.
2. Ajustar hiperparámetros usando **solo** train y validation.
3. Seleccionar la mejor configuración.
4. Evaluar una única vez sobre test.
5. Comparar con un baseline sin aprendizaje real.
6. Evaluar el subconjunto de test cuyos patrones de síntomas no aparecen en
   train (análisis de sensibilidad).
7. Guardar modelo, metadatos, métricas, predicciones y gráficos.

Nunca se usan etiquetas de test para seleccionar parámetros ni para reentrenar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from ..data.catalogs import ID_COLUMN
from ..data.loader import ProjectPaths, load_bundle
from ..data.preprocessing import SupervisedData, prepare_supervised_data
from ..supervised.random_forest import (
    DEFAULT_RANDOM_STATE,
    TuningResult,
    build_model_metadata,
    get_feature_importances,
    predict,
    predict_proba,
    save_metadata,
    save_model,
    tune_random_forest,
)
from .metrics import (
    ClassificationMetrics,
    compute_classification_metrics,
    plot_class_f1,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_metrics_comparison,
    plot_validation_candidates,
    save_json,
)


MODEL_FILENAME = "random_forest.joblib"
METADATA_FILENAME = "metadata.json"


class ExperimentError(ValueError):
    """La ejecución de evaluación no cumple el contrato del proyecto."""


def find_unseen_test_patterns(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """Marca las filas de test cuyo patrón binario no existe en train.

    La comparación se hace con las 30 variables de síntomas, no con etiquetas
    ni con ``case_id``. No se elimina ni modifica ningún registro.
    """

    if tuple(X_train.columns) != tuple(X_test.columns):
        raise ExperimentError("Train y test no tienen las mismas características")
    train_patterns = {tuple(row) for row in X_train.to_numpy().tolist()}
    return np.asarray(
        [tuple(row) not in train_patterns for row in X_test.to_numpy().tolist()],
        dtype=bool,
    )


def _candidate_rows(tuning: TuningResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    best_params = tuning.best_params
    for index, candidate in enumerate(tuning.candidates, start=1):
        row: dict[str, Any] = {
            "candidate": f"C{index}",
            "selected": candidate.params == best_params,
            "accuracy": candidate.accuracy,
            "precision_macro": candidate.precision_macro,
            "recall_macro": candidate.recall_macro,
            "f1_macro": candidate.f1_macro,
        }
        for key, value in candidate.params.items():
            row[f"param_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _test_predictions_frame(
    bundle_dataset: pd.DataFrame,
    prepared: SupervisedData,
    predictions: np.ndarray,
    probabilities: pd.DataFrame,
    unseen_mask: np.ndarray,
) -> pd.DataFrame:
    case_ids = (
        bundle_dataset.loc[prepared.X_test.index, ID_COLUMN].astype(str).reset_index(drop=True)
    )
    frame = pd.DataFrame(
        {
            "case_id": case_ids,
            "diagnosis_true": prepared.y_test.reset_index(drop=True).astype(str),
            "diagnosis_pred": pd.Series(predictions).astype(str),
            "confidence": probabilities.max(axis=1).reset_index(drop=True).astype(float),
            "pattern_seen_in_train": ~unseen_mask,
        }
    )
    frame["correct"] = frame["diagnosis_true"] == frame["diagnosis_pred"]
    return frame


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def run_random_forest_experiment(
    *,
    paths: ProjectPaths | None = None,
    param_grid: Iterable[Mapping[str, Any]] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Ejecuta la selección, evaluación, baseline y análisis de sensibilidad."""

    resolved_paths = paths or ProjectPaths()
    reports_dir = resolved_paths.reports_dir
    model_dir = resolved_paths.models_dir / "random_forest"
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(resolved_paths)
    prepared = prepare_supervised_data(bundle.dataset, bundle.catalogs)

    # Selección: la función no recibe test. Solo train + validation.
    tuning = tune_random_forest(
        prepared.X_train,
        prepared.y_train,
        prepared.X_validation,
        prepared.y_validation,
        param_grid=param_grid,
        random_state=random_state,
    )
    best_model = tuning.best_model

    # A partir de aquí, y solo después de fijar la configuración, se usa test.
    test_predictions = predict(best_model, prepared.X_test)
    test_probabilities = predict_proba(best_model, prepared.X_test)
    test_metrics = compute_classification_metrics(
        prepared.y_test,
        test_predictions,
        labels=prepared.class_names,
    )

    baseline = DummyClassifier(strategy="most_frequent", random_state=random_state)
    baseline.fit(prepared.X_train, prepared.y_train)
    baseline_predictions = baseline.predict(prepared.X_test)
    baseline_metrics = compute_classification_metrics(
        prepared.y_test,
        baseline_predictions,
        labels=prepared.class_names,
    )

    unseen_mask = find_unseen_test_patterns(prepared.X_train, prepared.X_test)
    unseen_count = int(unseen_mask.sum())
    seen_count = int(len(unseen_mask) - unseen_count)
    unseen_metrics: ClassificationMetrics | None = None
    seen_metrics: ClassificationMetrics | None = None
    unseen_predictions: np.ndarray | None = None
    if unseen_count:
        unseen_predictions = test_predictions[unseen_mask]
        unseen_metrics = compute_classification_metrics(
            prepared.y_test.loc[unseen_mask],
            unseen_predictions,
            labels=prepared.class_names,
        )
    if seen_count:
        seen_metrics = compute_classification_metrics(
            prepared.y_test.loc[~unseen_mask],
            test_predictions[~unseen_mask],
            labels=prepared.class_names,
        )

    feature_importance = get_feature_importances(best_model, prepared.feature_names)

    model_path = model_dir / MODEL_FILENAME
    metadata_path = model_dir / METADATA_FILENAME
    predictions_path = reports_dir / "random_forest_test_predictions.csv"
    unseen_predictions_path = reports_dir / "random_forest_test_unseen_predictions.csv"
    metrics_path = reports_dir / "random_forest_metrics.json"
    candidates_path = reports_dir / "random_forest_hyperparameters.csv"
    importance_path = reports_dir / "random_forest_feature_importance.csv"

    predictions_frame = _test_predictions_frame(
        bundle.dataset,
        prepared,
        test_predictions,
        test_probabilities,
        unseen_mask,
    )
    predictions_frame.to_csv(predictions_path, index=False, encoding="utf-8")
    if unseen_count:
        predictions_frame.loc[unseen_mask].to_csv(
            unseen_predictions_path, index=False, encoding="utf-8"
        )

    candidates_frame = _candidate_rows(tuning)
    candidates_frame.to_csv(candidates_path, index=False, encoding="utf-8")
    feature_importance.to_csv(importance_path, index=False, encoding="utf-8")

    sensitivity: dict[str, Any] = {
        "definition": "Casos de test cuyo patrón de 30 síntomas no aparece en train.",
        "unseen_count": unseen_count,
        "seen_count": seen_count,
        "unseen_metrics": unseen_metrics.as_dict() if unseen_metrics else None,
        "seen_metrics": seen_metrics.as_dict() if seen_metrics else None,
    }

    metadata = build_model_metadata(
        best_model,
        random_state=random_state,
        training_rows=len(prepared.X_train),
        validation_rows=len(prepared.X_validation),
        test_rows=len(prepared.X_test),
        extra={
            "selection_metric": "f1_macro_validation",
            "selected_params": tuning.best_params,
            "validation_metrics": tuning.best_validation_metrics,
            "test_metrics": test_metrics.summary(),
            "baseline_test_metrics": baseline_metrics.summary(),
            "sensitivity": {
                "unseen_count": unseen_count,
                "seen_count": seen_count,
            },
            "feature_importance_top_10": feature_importance.head(10).to_dict(orient="records"),
            "notes": [
                "Modelo académico entrenado con datos sintéticos.",
                "Las importancias de características no son relaciones causales.",
                "La configuración se eligió con validation; test no participó en el ajuste.",
                "El baseline es DummyClassifier(strategy='most_frequent').",
            ],
            "artifacts": {
                "model": _relative(model_path, resolved_paths.root),
                "metadata": _relative(metadata_path, resolved_paths.root),
                "metrics": _relative(metrics_path, resolved_paths.root),
                "predictions": _relative(predictions_path, resolved_paths.root),
            },
        },
    )
    save_model(best_model, model_path, metadata=metadata)
    save_metadata(metadata, metadata_path)

    metrics_document = {
        "dataset": {
            "rows": int(len(bundle.dataset)),
            "features": len(prepared.feature_names),
            "classes": len(prepared.class_names),
            "train": len(prepared.X_train),
            "validation": len(prepared.X_validation),
            "test": len(prepared.X_test),
            "data_origin": "synthetic",
        },
        "selection": {
            "criterion": "f1_macro_validation",
            "selected_params": tuning.best_params,
            "validation_metrics": tuning.best_validation_metrics,
            "candidates": [candidate.as_dict() for candidate in tuning.candidates],
        },
        "test": test_metrics.as_dict(),
        "baseline": {
            "model": "DummyClassifier(strategy='most_frequent')",
            "test": baseline_metrics.as_dict(),
        },
        "sensitivity": sensitivity,
        "feature_importance": feature_importance.to_dict(orient="records"),
        "artifacts": {
            "model": _relative(model_path, resolved_paths.root),
            "metadata": _relative(metadata_path, resolved_paths.root),
            "hyperparameters": _relative(candidates_path, resolved_paths.root),
            "feature_importance": _relative(importance_path, resolved_paths.root),
            "test_predictions": _relative(predictions_path, resolved_paths.root),
        },
    }
    save_json(metrics_document, metrics_path)

    plot_validation_candidates(
        [candidate.as_dict() for candidate in tuning.candidates],
        reports_dir / "random_forest_validation.png",
        title="Random Forest: selección en validation",
    )
    plot_confusion_matrix(
        test_metrics.confusion,
        test_metrics.labels,
        reports_dir / "random_forest_confusion_test.png",
        title="Random Forest: test completo",
    )
    plot_confusion_matrix(
        baseline_metrics.confusion,
        baseline_metrics.labels,
        reports_dir / "random_forest_confusion_baseline.png",
        title="DummyClassifier: test completo",
    )
    if unseen_metrics is not None:
        plot_confusion_matrix(
            unseen_metrics.confusion,
            unseen_metrics.labels,
            reports_dir / "random_forest_confusion_unseen.png",
            title=f"Random Forest: test sin patrones vistos en train (n={unseen_count})",
        )
    plot_feature_importances(
        feature_importance,
        None,
        reports_dir / "random_forest_feature_importance.png",
    )
    plot_class_f1(
        test_metrics,
        reports_dir / "random_forest_class_f1_test.png",
    )
    comparison: dict[str, ClassificationMetrics] = {
        "Test completo": test_metrics,
        "DummyClassifier": baseline_metrics,
    }
    if unseen_metrics is not None:
        comparison[f"Test sin patrón visto (n={unseen_count})"] = unseen_metrics
    plot_metrics_comparison(
        comparison,
        reports_dir / "random_forest_metrics_comparison.png",
        title="Random Forest frente a baseline y subconjunto no visto",
    )

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metrics_path": str(metrics_path),
        "selected_params": tuning.best_params,
        "validation_metrics": tuning.best_validation_metrics,
        "test_metrics": test_metrics.summary(),
        "baseline_test_metrics": baseline_metrics.summary(),
        "sensitivity": {
            "unseen_count": unseen_count,
            "seen_count": seen_count,
            "unseen_metrics": unseen_metrics.summary() if unseen_metrics else None,
            "seen_metrics": seen_metrics.summary() if seen_metrics else None,
        },
        "top_features": feature_importance.head(10).to_dict(orient="records"),
    }


def main() -> None:
    summary = run_random_forest_experiment()
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
