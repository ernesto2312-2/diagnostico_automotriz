"""Métricas de clasificación y gráficos de evaluación.

El módulo es independiente del modelo: recibe etiquetas verdaderas y predichas.
Todas las métricas principales usan promedio **macro**, porque interesa evaluar
las 15 clases por igual y no solo las clases mayoritarias.

Los gráficos se guardan en disco con el backend no interactivo ``Agg`` para que
la evaluación funcione en un servidor o en pruebas automatizadas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class MetricsError(ValueError):
    """Las etiquetas o los argumentos de evaluación no son válidos."""


@dataclass(frozen=True)
class ClassificationMetrics:
    """Resultado completo de una evaluación de clasificación."""

    labels: tuple[str, ...]
    n_samples: int
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    report: dict[str, Any]
    confusion: np.ndarray

    def summary(self) -> dict[str, float | int]:
        """Métricas escalares, sin matriz ni reporte por clase."""

        return {
            "n_samples": int(self.n_samples),
            "accuracy": float(self.accuracy),
            "precision_macro": float(self.precision_macro),
            "recall_macro": float(self.recall_macro),
            "f1_macro": float(self.f1_macro),
        }

    def as_dict(self) -> dict[str, Any]:
        """Representación JSON serializable de todas las métricas."""

        return {
            **self.summary(),
            "labels": list(self.labels),
            "classification_report": _to_builtin(self.report),
            "confusion_matrix": self.confusion.astype(int).tolist(),
        }


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_labels(
    y_true: Sequence[Any] | np.ndarray | pd.Series,
    y_pred: Sequence[Any] | np.ndarray | pd.Series,
    labels: Iterable[Any] | None,
) -> tuple[str, ...]:
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise MetricsError("y_true e y_pred deben ser vectores 1D")
    if len(true_array) != len(pred_array):
        raise MetricsError(
            f"y_true e y_pred tienen longitudes distintas: {len(true_array)} vs {len(pred_array)}"
        )
    if len(true_array) == 0:
        raise MetricsError("No se pueden calcular métricas sin muestras")
    if labels is None:
        resolved = sorted({str(value) for value in true_array} | {str(value) for value in pred_array})
    else:
        resolved = [str(value) for value in labels]
    if not resolved:
        raise MetricsError("La lista de etiquetas está vacía")
    if len(resolved) != len(set(resolved)):
        raise MetricsError("La lista de etiquetas contiene duplicados")
    return tuple(resolved)


def compute_classification_metrics(
    y_true: Sequence[Any] | np.ndarray | pd.Series,
    y_pred: Sequence[Any] | np.ndarray | pd.Series,
    *,
    labels: Iterable[Any] | None = None,
) -> ClassificationMetrics:
    """Calcula Accuracy, Precision/Recall/F1 macro, reporte y matriz de confusión."""

    resolved_labels = _as_labels(y_true, y_pred, labels)
    true_array = np.asarray(y_true).astype(str)
    pred_array = np.asarray(y_pred).astype(str)

    report = classification_report(
        true_array,
        pred_array,
        labels=list(resolved_labels),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_array, pred_array, labels=list(resolved_labels))
    return ClassificationMetrics(
        labels=resolved_labels,
        n_samples=int(len(true_array)),
        accuracy=float(accuracy_score(true_array, pred_array)),
        precision_macro=float(
            precision_score(
                true_array,
                pred_array,
                labels=list(resolved_labels),
                average="macro",
                zero_division=0,
            )
        ),
        recall_macro=float(
            recall_score(
                true_array,
                pred_array,
                labels=list(resolved_labels),
                average="macro",
                zero_division=0,
            )
        ),
        f1_macro=float(
            f1_score(
                true_array,
                pred_array,
                labels=list(resolved_labels),
                average="macro",
                zero_division=0,
            )
        ),
        report=report,
        confusion=matrix,
    )


def save_json(data: Mapping[str, Any] | Sequence[Any], path: str | Path) -> Path:
    """Guarda datos JSON con UTF-8 e indentación legible."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_to_builtin(data), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return destination


def plot_confusion_matrix(
    confusion: np.ndarray | Sequence[Sequence[int]],
    labels: Sequence[str],
    path: str | Path,
    *,
    title: str = "Matriz de confusión",
    normalize: bool = False,
) -> Path:
    """Genera una matriz de confusión legible para 15 clases."""

    raw_matrix = np.asarray(confusion)
    names = [str(label) for label in labels]
    if raw_matrix.ndim != 2 or raw_matrix.shape[0] != raw_matrix.shape[1]:
        raise MetricsError("La matriz de confusión debe ser cuadrada")
    if raw_matrix.shape[0] != len(names):
        raise MetricsError(
            f"La matriz tiene {raw_matrix.shape[0]} clases y se recibieron {len(names)} etiquetas"
        )

    if normalize:
        matrix = raw_matrix.astype(float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
        fmt = ".2f"
        colorbar_label = "Proporción por clase real"
    else:
        matrix = raw_matrix.astype(int)
        fmt = "d"
        colorbar_label = "Número de casos"

    width = max(8.0, 0.72 * len(names) + 2.0)
    height = max(6.5, 0.62 * len(names) + 2.0)
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        cbar=True,
        cbar_kws={"label": colorbar_label},
        xticklabels=names,
        yticklabels=names,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.tight_layout()

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_feature_importances(
    importances: pd.DataFrame | Sequence[float],
    feature_names: Sequence[str] | None,
    path: str | Path,
    *,
    top_n: int | None = None,
    title: str = "Importancia de características (Random Forest)",
) -> Path:
    """Representa la importancia de las variables.

    La importancia indica cuánto usa el bosque cada variable para reducir la
    impureza; no demuestra causalidad ni relación clínica.
    """

    if isinstance(importances, pd.DataFrame):
        if {"feature", "importance"}.issubset(importances.columns):
            frame = importances.loc[:, ["feature", "importance"]].copy()
        else:
            raise MetricsError("El DataFrame debe tener columnas 'feature' e 'importance'")
    else:
        if feature_names is None:
            raise MetricsError("Se requieren feature_names cuando se pasan importancias")
        if len(importances) != len(feature_names):
            raise MetricsError(
                f"Hay {len(feature_names)} nombres y {len(importances)} importancias"
            )
        frame = pd.DataFrame(
            {"feature": [str(name) for name in feature_names], "importance": list(importances)}
        )

    if frame.empty:
        raise MetricsError("No hay importancias para graficar")
    frame["importance"] = pd.to_numeric(frame["importance"], errors="coerce")
    if frame["importance"].isna().any():
        raise MetricsError("Las importancias deben ser numéricas")
    frame = frame.sort_values(["importance", "feature"], ascending=[False, True])
    if top_n is not None:
        if top_n <= 0:
            raise MetricsError("top_n debe ser positivo")
        frame = frame.head(top_n)
    frame = frame.reset_index(drop=True)

    height = max(6.0, 0.34 * len(frame) + 2.0)
    fig, ax = plt.subplots(figsize=(10.0, height))
    ax.barh(frame["feature"], frame["importance"], color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlabel("Importancia relativa del modelo (no causal)")
    ax.set_ylabel("Variable de síntoma")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    max_value = float(frame["importance"].max())
    for position, value in enumerate(frame["importance"].tolist()):
        ax.text(
            float(value) + max_value * 0.01,
            position,
            f"{float(value):.4f}",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, max_value * 1.18 if max_value > 0 else 1.0)
    fig.tight_layout()

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_metrics_comparison(
    metrics_by_name: Mapping[str, ClassificationMetrics | Mapping[str, float]],
    path: str | Path,
    *,
    title: str = "Comparación de métricas",
) -> Path:
    """Gráfico de barras agrupadas para comparar evaluaciones."""

    if not metrics_by_name:
        raise MetricsError("No hay métricas para comparar")
    metric_keys = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
    metric_labels = ("Accuracy", "Precision macro", "Recall macro", "F1 macro")
    names = list(metrics_by_name.keys())
    values: dict[str, list[float]] = {key: [] for key in metric_keys}
    for name in names:
        item = metrics_by_name[name]
        source = item.summary() if isinstance(item, ClassificationMetrics) else item
        for key in metric_keys:
            if key not in source:
                raise MetricsError(f"Falta la métrica {key!r} para {name!r}")
            values[key].append(float(source[key]))

    x = np.arange(len(names))
    width = 0.8 / len(metric_keys)
    colors = ("#4C72B0", "#55A868", "#C44E52", "#8172B2")
    fig, ax = plt.subplots(figsize=(max(9.0, 1.8 * len(names) + 3.0), 6.0))
    for index, (key, label, color) in enumerate(zip(metric_keys, metric_labels, colors)):
        offsets = x - 0.4 + width / 2 + index * width
        bars = ax.bar(offsets, values[key], width=width, label=label, color=color)
        for bar, value in zip(bars, values[key]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Valor")
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_class_f1(
    metrics: ClassificationMetrics,
    path: str | Path,
    *,
    title: str = "F1 por clase",
) -> Path:
    """Barras de F1 por clase, excluyendo promedios del reporte."""

    rows: list[dict[str, Any]] = []
    for label in metrics.labels:
        entry = metrics.report.get(label)
        if not isinstance(entry, dict):
            continue
        rows.append(
            {
                "class": label,
                "f1": float(entry.get("f1-score", 0.0)),
                "support": int(entry.get("support", 0)),
            }
        )
    if not rows:
        raise MetricsError("El reporte no contiene clases para graficar")
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["f1", "class"], ascending=[False, True])

    fig, ax = plt.subplots(figsize=(max(9.0, 0.55 * len(frame) + 3.0), 6.0))
    bars = ax.bar(frame["class"], frame["f1"], color="#55A868")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Clase")
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    for bar, value, support in zip(bars, frame["f1"].tolist(), frame["support"].tolist()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{value:.3f}\n(n={support})",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    fig.tight_layout()

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination


def plot_validation_candidates(
    candidates: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    title: str = "Selección de hiperparámetros en validation",
) -> Path:
    """Compara F1 macro y Accuracy de los candidatos evaluados."""

    if not candidates:
        raise MetricsError("No hay candidatos para graficar")
    labels = [f"C{index + 1}" for index in range(len(candidates))]
    f1_values = [float(item["f1_macro"]) for item in candidates]
    accuracy_values = [float(item["accuracy"]) for item in candidates]

    x = np.arange(len(candidates))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(9.0, 1.2 * len(candidates) + 3.0), 5.5))
    bars_f1 = ax.bar(x - width / 2, f1_values, width, label="F1 macro", color="#4C72B0")
    bars_acc = ax.bar(x + width / 2, accuracy_values, width, label="Accuracy", color="#C44E52")
    for bars in (bars_f1, bars_acc):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Valor en validation")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destination
