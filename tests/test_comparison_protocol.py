"""Pruebas del protocolo común de comparación de la ETAPA 5."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.catalogs import ID_COLUMN
from src.evaluation.comparison import (
    ComparisonError,
    analyze_q_learning_scenarios,
    build_primary_predictions,
    compute_primary_metrics,
    load_comparison_inputs,
    per_class_rows,
    run_comparison_experiment,
    verify_case_correspondence,
    verify_scenario_zero_reproduction,
)


@pytest.fixture(scope="module")
def comparison_inputs(paths):
    return load_comparison_inputs(paths)


@pytest.fixture(scope="module")
def primary(comparison_inputs):
    return build_primary_predictions(comparison_inputs)


@pytest.fixture(scope="module")
def primary_metrics(comparison_inputs, primary):
    return compute_primary_metrics(primary, comparison_inputs["prepared"].class_names)


def test_both_models_evaluate_the_same_225_test_cases(comparison_inputs, primary):
    verification = verify_case_correspondence(comparison_inputs)
    prepared = comparison_inputs["prepared"]

    assert verification["checks_passed"] is True
    assert verification["test_cases"] == 225
    assert verification["random_forest_predictions"] == 225
    assert verification["q_learning_episodes"] == 2250
    assert verification["case_ids_duplicated"] == 0
    assert verification["case_ids_missing"] == 0
    assert verification["true_labels_match_official_test"] is True
    assert all(value == 0 for value in verification["split_id_overlaps"].values())
    assert verification["metadata_used_as_features"] is False

    expected_ids = comparison_inputs["dataset"].loc[
        prepared.X_test.index, ID_COLUMN
    ].astype(str).tolist()
    assert len(primary) == 225
    assert primary["case_id"].tolist() == expected_ids
    assert not primary["case_id"].duplicated().any()


def test_one_prediction_per_model_and_case(primary):
    for column in (
        "diagnosis_true",
        "random_forest_pred",
        "q_learning_pred",
        "random_forest_correct",
        "q_learning_correct",
        "q_learning_questions",
        "q_learning_reward",
    ):
        assert primary[column].notna().all(), f"Hay valores ausentes en {column}"
    assert len(primary) == primary["case_id"].nunique()
    assert np.array_equal(
        primary["random_forest_correct"].to_numpy(dtype=bool),
        (primary["random_forest_pred"] == primary["diagnosis_true"]).to_numpy(dtype=bool),
    )
    assert np.array_equal(
        primary["q_learning_correct"].to_numpy(dtype=bool),
        (primary["q_learning_pred"] == primary["diagnosis_true"]).to_numpy(dtype=bool),
    )


def test_predicted_labels_belong_to_the_15_valid_classes(comparison_inputs, primary):
    valid = set(comparison_inputs["prepared"].class_names)
    assert len(valid) == 15
    assert set(primary["diagnosis_true"]).issubset(valid)
    assert set(primary["random_forest_pred"]).issubset(valid)
    assert set(primary["q_learning_pred"]).issubset(valid)


def test_primary_metrics_match_sklearn_reference(comparison_inputs, primary, primary_metrics):
    labels = list(comparison_inputs["prepared"].class_names)
    y_true = primary["diagnosis_true"].astype(str).to_numpy()
    for name, column in (("Random Forest", "random_forest_pred"), ("Q-Learning", "q_learning_pred")):
        y_pred = primary[column].astype(str).to_numpy()
        expected = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
            "recall_macro": recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
            "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        }
        result = primary_metrics[name]
        for key, value in expected.items():
            assert getattr(result, key) == pytest.approx(value)
        assert result.n_samples == 225
        assert result.labels == tuple(labels)


def test_confusion_matrices_have_expected_dimensions(comparison_inputs, primary, primary_metrics):
    n_classes = len(comparison_inputs["prepared"].class_names)
    assert n_classes == 15
    for name in ("Random Forest", "Q-Learning"):
        matrix = primary_metrics[name].confusion
        assert matrix.shape == (15, 15)
        assert int(matrix.sum()) == 225
        correct_column = "random_forest_correct" if name == "Random Forest" else "q_learning_correct"
        assert int(np.trace(matrix)) == int(primary[correct_column].sum())
    sklearn_matrix = confusion_matrix(
        primary["diagnosis_true"],
        primary["q_learning_pred"],
        labels=list(comparison_inputs["prepared"].class_names),
    )
    assert np.array_equal(sklearn_matrix, primary_metrics["Q-Learning"].confusion)


def test_ten_q_learning_scenarios_stay_identified(comparison_inputs):
    ql = comparison_inputs["ql_predictions"]
    seeds = comparison_inputs["test_seeds"]
    assert seeds == tuple(range(10))
    assert len(ql) == 2250
    assert set(ql["scenario"].astype(int)) == set(range(10))
    for scenario, seed in enumerate(seeds):
        group = ql.loc[ql["scenario"].astype(int) == scenario]
        assert len(group) == 225
        assert group["scenario_seed"].astype(int).unique().tolist() == [seed]
        assert group["case_index"].astype(int).tolist() == list(range(225))


def test_scenario_zero_is_reproducible_from_saved_agent(comparison_inputs):
    reproduction = verify_scenario_zero_reproduction(comparison_inputs)
    assert reproduction["reproduced_exactly"] is True
    assert reproduction["replayed_episodes"] == 225
    assert reproduction["stored_episodes"] == 225
    assert reproduction["scenario"] == 0
    assert reproduction["scenario_seed"] == 0
    assert all(reproduction["column_matches"].values())


def test_complementary_analysis_covers_all_episodes(comparison_inputs):
    analysis = analyze_q_learning_scenarios(comparison_inputs)
    summary = analysis["summary"]

    assert summary["episodes"] == 2250
    assert summary["n_samples"] == 2250
    assert summary["cases"] == 225
    assert len(analysis["scenarios"]) == 10
    assert len(analysis["stability_by_case"]) == 225
    assert int(analysis["questions_distribution"]["episodes"].sum()) == 2250
    assert 0.0 <= summary["rate_cases_with_identical_prediction"] <= 1.0
    assert 1.0 <= summary["mean_distinct_predictions_per_case"] <= 10.0
    assert 0.0 <= summary["mean_modal_agreement"] <= 1.0
    assert summary["scenario_accuracy_min"] <= summary["scenario_accuracy_max"]
    assert summary["mean_questions"] >= 0.0


def test_misaligned_predictions_are_rejected(comparison_inputs):
    corrupted = dict(comparison_inputs)
    broken_rf = comparison_inputs["rf_predictions"].copy(deep=True)
    broken_rf.loc[0, "case_id"] = "CASE-INVALIDO"
    corrupted["rf_predictions"] = broken_rf
    with pytest.raises(ComparisonError):
        verify_case_correspondence(corrupted)


def test_run_without_saving_is_reproducible(comparison_inputs, paths):
    first = run_comparison_experiment(paths=paths, save=False)
    second = run_comparison_experiment(paths=paths, save=False)

    keys = ("protocol", "verification", "primary_comparison", "per_class_metrics")
    for key in keys:
        assert first[key] == second[key]
    assert first["q_learning_complementary"]["summary"] == second["q_learning_complementary"]["summary"]
    assert first["reproducibility"]["reproduced_exactly"] is True
    assert first["protocol"]["retraining"] is False
    assert first["protocol"]["hyperparameter_tuning"] is False


def test_per_class_table_has_one_row_per_class(comparison_inputs, primary_metrics):
    rows = per_class_rows(primary_metrics, comparison_inputs["prepared"].class_names)
    assert len(rows) == 15
    assert [row["class"] for row in rows] == list(comparison_inputs["prepared"].class_names)
    assert all(row["support"] == 15 for row in rows)
    assert all(0.0 <= row["random_forest_f1"] <= 1.0 for row in rows)
    assert all(0.0 <= row["q_learning_f1"] <= 1.0 for row in rows)


def test_primary_dataframe_is_not_sorted_or_modified_by_analysis(comparison_inputs, primary):
    before = primary.copy(deep=True)
    compute_primary_metrics(primary, comparison_inputs["prepared"].class_names)
    per_class_rows(
        compute_primary_metrics(primary, comparison_inputs["prepared"].class_names),
        comparison_inputs["prepared"].class_names,
    )
    pd.testing.assert_frame_equal(primary, before)
