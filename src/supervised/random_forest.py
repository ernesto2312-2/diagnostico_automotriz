"""Modelo Random Forest y utilidades de persistencia.

Este módulo contiene únicamente la lógica del clasificador supervisado:
creación, entrenamiento, predicción, probabilidades, ajuste de hiperparámetros,
importancias y guardado/carga. La evaluación y los gráficos viven en
``src/evaluation``.

Reglas:
- La matriz de entrada contiene exclusivamente las 30 variables binarias.
- ``diagnosis`` es el objetivo y nunca forma parte de ``X``.
- El ajuste de hiperparámetros usa train + validation; test no se toca.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.validation import check_is_fitted

from ..data.catalogs import FeatureSchemaError, assert_feature_columns_safe
from ..data.validator import validate_feature_matrix


DEFAULT_RANDOM_STATE = 42
ARTIFACT_VERSION = "1.0"
DEFAULT_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
}
DEFAULT_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 1, "max_features": "sqrt"},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.5},
)


class RandomForestError(ValueError):
    """La entrada o el artefacto del modelo no cumplen el contrato."""


@dataclass(frozen=True)
class TuningCandidate:
    """Resultado de una configuración evaluada en validation."""

    params: dict[str, Any]
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": dict(self.params),
            "accuracy": self.accuracy,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
        }


@dataclass(frozen=True)
class TuningResult:
    """Mejor configuración y todos los candidatos evaluados."""

    best_params: dict[str, Any]
    best_model: RandomForestClassifier
    best_validation_metrics: dict[str, float]
    candidates: tuple[TuningCandidate, ...]


@dataclass(frozen=True)
class LoadedRandomForest:
    """Artefacto cargado con nombres de features y clases."""

    model: RandomForestClassifier
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    metadata: dict[str, Any]
    params: dict[str, Any]


def _as_feature_frame(X: pd.DataFrame, context: str) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise RandomForestError(
            f"{context}: se esperaba un DataFrame con nombres de características"
        )
    columns = list(X.columns)
    try:
        assert_feature_columns_safe(columns)
    except FeatureSchemaError as exc:
        raise RandomForestError(f"{context}: {exc}") from exc
    report = validate_feature_matrix(X, columns)
    report.raise_if_errors(context)
    return X


def _validate_target(y: pd.Series | Sequence[Any], expected_length: int) -> pd.Series:
    series = y if isinstance(y, pd.Series) else pd.Series(y)
    if len(series) != expected_length:
        raise RandomForestError(
            f"X e y tienen longitudes distintas: {expected_length} vs {len(series)}"
        )
    if series.isna().any():
        raise RandomForestError("y contiene valores nulos")
    if series.nunique() < 2:
        raise RandomForestError("y debe contener al menos dos clases")
    return series


def create_random_forest(
    params: Mapping[str, Any] | None = None,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> RandomForestClassifier:
    """Crea un ``RandomForestClassifier`` reproducible."""

    resolved = dict(DEFAULT_RF_PARAMS)
    if params:
        resolved.update(dict(params))
    resolved.setdefault("random_state", random_state)
    resolved.setdefault("n_jobs", -1)
    try:
        return RandomForestClassifier(**resolved)
    except TypeError as exc:
        raise RandomForestError(f"Parámetros inválidos para RandomForestClassifier: {exc}") from exc


def train_random_forest(
    model: RandomForestClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series | Sequence[Any],
    *,
    feature_names: Iterable[str] | None = None,
) -> RandomForestClassifier:
    """Entrena el modelo exclusivamente con los datos recibidos."""

    X = _as_feature_frame(X_train, "entrenamiento")
    y = _validate_target(y_train, len(X))

    if feature_names is not None:
        expected = tuple(str(column) for column in feature_names)
        if tuple(X.columns) != expected:
            raise RandomForestError(
                "El orden de las características de entrenamiento no coincide con el contrato. "
                f"Esperado={expected}, actual={tuple(X.columns)}"
            )

    model.fit(X, y)

    fitted_names = tuple(str(column) for column in getattr(model, "feature_names_in_", ()))
    if fitted_names != tuple(X.columns):
        raise RandomForestError(
            "El modelo no conservó los nombres de características esperados. "
            f"Modelo={fitted_names}, datos={tuple(X.columns)}"
        )
    return model


def _validate_inference_features(
    model: RandomForestClassifier,
    X: pd.DataFrame | np.ndarray,
) -> tuple[str, ...]:
    check_is_fitted(model)
    expected = tuple(str(column) for column in getattr(model, "feature_names_in_", ()))
    if not expected:
        raise RandomForestError("El modelo no tiene feature_names_in_; entrene con un DataFrame")

    if isinstance(X, pd.DataFrame):
        if tuple(X.columns) != expected:
            raise RandomForestError(
                "Las características de inferencia no coinciden en nombre u orden con el modelo. "
                f"Esperado={expected}, actual={tuple(X.columns)}"
            )
        report = validate_feature_matrix(X, expected)
        report.raise_if_errors("inferencia")
    else:
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != len(expected):
            raise RandomForestError(
                f"La matriz de inferencia debe tener {len(expected)} columnas; "
                f"forma recibida={array.shape}"
            )
        report = validate_feature_matrix(array, expected)
        report.raise_if_errors("inferencia")
    return expected


def predict(
    model: RandomForestClassifier,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Predice la clase de avería."""

    _validate_inference_features(model, X)
    return model.predict(X)


def predict_proba(
    model: RandomForestClassifier,
    X: pd.DataFrame | np.ndarray,
) -> pd.DataFrame:
    """Devuelve las probabilidades por clase como DataFrame."""

    _validate_inference_features(model, X)
    probabilities = model.predict_proba(X)
    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(probabilities))
    return pd.DataFrame(probabilities, index=index, columns=list(model.classes_))


def get_class_probabilities(
    model: RandomForestClassifier,
    X: pd.DataFrame | np.ndarray,
) -> pd.DataFrame:
    """Alias explícito de :func:`predict_proba`."""

    return predict_proba(model, X)


def get_class_scores(
    model: RandomForestClassifier,
    X: pd.DataFrame | np.ndarray,
) -> pd.DataFrame:
    """Puntuaciones por clase; para Random Forest son probabilidades."""

    return predict_proba(model, X)


def get_feature_importances(
    model: RandomForestClassifier,
    feature_names: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Importancia de cada variable, ordenada de mayor a menor.

    La importancia describe el uso de la variable por el bosque; no es una
    relación causal ni evidencia clínica.
    """

    check_is_fitted(model)
    if not hasattr(model, "feature_importances_"):
        raise RandomForestError("El modelo no expone feature_importances_")
    names = tuple(feature_names) if feature_names is not None else tuple(
        str(column) for column in getattr(model, "feature_names_in_", ())
    )
    importances = np.asarray(model.feature_importances_, dtype=float)
    if len(names) != len(importances):
        raise RandomForestError(
            f"Hay {len(names)} nombres y {len(importances)} importancias"
        )
    frame = pd.DataFrame({"feature": names, "importance": importances})
    frame = frame.sort_values(["importance", "feature"], ascending=[False, True])
    frame = frame.reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def _validation_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    *,
    param_grid: Iterable[Mapping[str, Any]] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> TuningResult:
    """Compara configuraciones usando exclusivamente train y validation.

    La firma no acepta ``test`` de forma deliberada: el conjunto de prueba no
    puede influir en la selección de hiperparámetros. El criterio principal es
    F1 macro de validation; Accuracy se usa como desempate.
    """

    X_tr = _as_feature_frame(X_train, "train")
    X_val = _as_feature_frame(X_validation, "validation")
    if tuple(X_tr.columns) != tuple(X_val.columns):
        raise RandomForestError("Train y validation no tienen las mismas características")
    y_tr = _validate_target(y_train, len(X_tr))
    y_val = _validate_target(y_validation, len(X_val))

    grid = tuple(dict(item) for item in (param_grid or DEFAULT_PARAM_GRID))
    if not grid:
        raise RandomForestError("El grid de hiperparámetros está vacío")

    candidates: list[TuningCandidate] = []
    models: list[RandomForestClassifier] = []
    for candidate_params in grid:
        model = create_random_forest(candidate_params, random_state=random_state)
        train_random_forest(model, X_tr, y_tr, feature_names=X_tr.columns)
        y_pred = predict(model, X_val)
        scores = _validation_metrics(y_val, y_pred)
        candidates.append(
            TuningCandidate(
                params=dict(candidate_params),
                accuracy=scores["accuracy"],
                precision_macro=scores["precision_macro"],
                recall_macro=scores["recall_macro"],
                f1_macro=scores["f1_macro"],
            )
        )
        models.append(model)

    best_index = max(
        range(len(candidates)),
        key=lambda index: (
            candidates[index].f1_macro,
            candidates[index].accuracy,
            -index,
        ),
    )
    best = candidates[best_index]
    return TuningResult(
        best_params=dict(best.params),
        best_model=models[best_index],
        best_validation_metrics={
            "accuracy": best.accuracy,
            "precision_macro": best.precision_macro,
            "recall_macro": best.recall_macro,
            "f1_macro": best.f1_macro,
        },
        candidates=tuple(candidates),
    )


def save_model(
    model: RandomForestClassifier,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Guarda modelo, nombres de features, clases y metadatos con joblib."""

    check_is_fitted(model)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact_version": ARTIFACT_VERSION,
        "model": model,
        "feature_names": [str(column) for column in model.feature_names_in_],
        "class_names": [str(label) for label in model.classes_],
        "params": {key: value for key, value in model.get_params().items()},
        "metadata": dict(metadata or {}),
    }
    joblib.dump(payload, destination, compress=3)
    return destination


def load_model(path: str | Path) -> LoadedRandomForest:
    """Carga un artefacto y valida sus nombres de features y clases."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No existe el artefacto del modelo: {source}")
    payload = joblib.load(source)

    if isinstance(payload, RandomForestClassifier):
        model = payload
        feature_names = tuple(str(column) for column in getattr(model, "feature_names_in_", ()))
        class_names = tuple(str(label) for label in model.classes_)
        metadata: dict[str, Any] = {}
        params = dict(model.get_params())
    elif isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        if not isinstance(model, RandomForestClassifier):
            raise RandomForestError("El artefacto no contiene un RandomForestClassifier")
        feature_names = tuple(str(column) for column in payload.get("feature_names", ()))
        class_names = tuple(str(label) for label in payload.get("class_names", ()))
        metadata = dict(payload.get("metadata", {}))
        params = dict(payload.get("params", model.get_params()))
    else:
        raise RandomForestError("Formato de artefacto no reconocido")

    check_is_fitted(model)
    if not feature_names:
        raise RandomForestError("El artefacto no contiene feature_names")
    if len(feature_names) != len(getattr(model, "feature_names_in_", ())):
        raise RandomForestError("Los feature_names del artefacto no coinciden con el modelo")
    return LoadedRandomForest(
        model=model,
        feature_names=feature_names,
        class_names=class_names,
        metadata=metadata,
        params=params,
    )


def save_metadata(metadata: Mapping[str, Any], path: str | Path) -> Path:
    """Guarda metadatos JSON legibles."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    return destination


def load_metadata(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No existe el archivo de metadatos: {source}")
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RandomForestError("Los metadatos deben ser un objeto JSON")
    return data


def build_model_metadata(
    model: RandomForestClassifier,
    *,
    random_state: int,
    training_rows: int,
    validation_rows: int,
    test_rows: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metadatos mínimos para reproducir y auditar el modelo."""

    check_is_fitted(model)
    metadata: dict[str, Any] = {
        "model_name": type(model).__name__,
        "artifact_version": ARTIFACT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "feature_names": [str(column) for column in model.feature_names_in_],
        "class_names": [str(label) for label in model.classes_],
        "params": {key: value for key, value in model.get_params().items()},
        "training_rows": int(training_rows),
        "validation_rows": int(validation_rows),
        "test_rows": int(test_rows),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    if extra:
        metadata.update(dict(extra))
    return metadata
