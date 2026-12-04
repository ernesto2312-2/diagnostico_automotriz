"""Pruebas de métricas y gráficos de evaluación."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    MetricsError,
    compute_classification_metrics,
    plot_class_f1,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_metrics_comparison,
    plot_validation_candidates,
)


def test_perfect_predictions():
    labels = ("A", "B", "C")
    metrics = compute_classification_metrics(
        ["A", "A", "B", "B", "C", "C"],
        ["A", "A", "B", "B", "C", "C"],
        labels=labels,
    )
    assert metrics.n_samples == 6
    assert metrics.accuracy == 1.0
    assert metrics.precision_macro == 1.0
    assert metrics.recall_macro == 1.0
    assert metrics.f1_macro == 1.0
    assert np.array_equal(metrics.confusion, np.eye(3, dtype=int) * 2)


def test_known_metrics_and_report():
    labels = ("A", "B", "C")
    metrics = compute_classification_metrics(
        ["A", "A", "B", "B", "C", "C"],
        ["A", "B", "B", "B", "C", "C"],
        labels=labels,
    )
    assert metrics.accuracy == pytest.approx(5 / 6)
    assert metrics.precision_macro == pytest.approx(8 / 9)
    assert metrics.recall_macro == pytest.approx(5 / 6)
    assert metrics.f1_macro == pytest.approx((2 / 3 + 0.8 + 1.0) / 3)
    assert metrics.report["A"]["precision"] == pytest.approx(1.0)
    assert metrics.report["A"]["recall"] == pytest.approx(0.5)
    assert metrics.report["B"]["support"] == 2
    assert "accuracy" in metrics.report
    assert metrics.confusion.shape == (3, 3)


def test_metrics_are_json_serializable():
    metrics = compute_classification_metrics(["A", "B"], ["A", "A"], labels=("A", "B"))
    payload = json.dumps(metrics.as_dict(), ensure_ascii=False)
    assert "confusion_matrix" in payload
    assert "classification_report" in payload


def test_invalid_lengths_raise():
    with pytest.raises(MetricsError):
        compute_classification_metrics(["A", "B"], ["A"])


def test_plot_confusion_matrix(tmp_path):
    metrics = compute_classification_metrics(
        ["A", "B", "C"], ["A", "B", "C"], labels=("A", "B", "C")
    )
    path = plot_confusion_matrix(
        metrics.confusion,
        metrics.labels,
        tmp_path / "confusion.png",
        title="Prueba",
    )
    assert path.exists() and path.stat().st_size > 0


def test_plot_feature_importances(tmp_path):
    frame = pd.DataFrame(
        {
            "feature": ["s01_a", "s01_b", "s02_a", "s02_b"],
            "importance": [0.4, 0.3, 0.2, 0.1],
        }
    )
    path = plot_feature_importances(frame, None, tmp_path / "importance.png")
    assert path.exists() and path.stat().st_size > 0


def test_plot_metrics_comparison(tmp_path):
    first = compute_classification_metrics(["A", "B"], ["A", "B"], labels=("A", "B"))
    second = compute_classification_metrics(["A", "B"], ["A", "A"], labels=("A", "B"))
    path = plot_metrics_comparison(
        {"Perfecto": first, "Baseline": second},
        tmp_path / "comparison.png",
    )
    assert path.exists() and path.stat().st_size > 0


def test_plot_class_f1(tmp_path):
    metrics = compute_classification_metrics(
        ["A", "A", "B", "B"], ["A", "B", "B", "B"], labels=("A", "B")
    )
    path = plot_class_f1(metrics, tmp_path / "class_f1.png")
    assert path.exists() and path.stat().st_size > 0


def test_plot_validation_candidates(tmp_path):
    candidates = [
        {"f1_macro": 0.8, "accuracy": 0.82},
        {"f1_macro": 0.9, "accuracy": 0.91},
    ]
    path = plot_validation_candidates(candidates, tmp_path / "validation.png")
    assert path.exists() and path.stat().st_size > 0
