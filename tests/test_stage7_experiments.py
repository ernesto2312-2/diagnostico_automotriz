"""Pruebas de la evaluación experimental de la ETAPA 7.

Los experimentos se ejecutan sobre los artefactos guardados, sin reentrenar.
Las pruebas que necesitan escribir usan una copia aislada del proyecto en
``tmp_path``; la suite nunca modifica dataset, modelos ni resultados antiguos.
"""

from __future__ import annotations

import inspect
import json
import shutil
from dataclasses import fields
from pathlib import Path
from typing import Any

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
from src.evaluation.stage7_common import (
    EXPECTED_CORRECT_REWARD,
    EXPECTED_INCORRECT_REWARD,
    EXPECTED_MAX_QUESTIONS,
    EXPECTED_QUESTION_COST,
    PROTECTED_RELATIVE_PATHS,
    Stage7Error,
    load_stage7_inputs,
    stage7_artifact_hashes,
    weighted_f1,
)
from src.evaluation.stage7_comparison import run_stage7_comparison
from src.evaluation.stage7_q_learning import (
    PROTOCOL_HISTORIC,
    PROTOCOL_NO_INFO,
    q_table_signature,
    run_simulated_episode,
)
from src.reinforcement.interactive import InteractiveDiagnosticEnvironment
from src.reinforcement.q_learning import load_agent
from src.supervised.random_forest import load_model, predict

# Dos escenarios bastan para comprobar el protocolo sin repetir la evaluación
# completa de diez semillas en cada prueba.
TEST_SEEDS = (0, 1)
FORBIDDEN_FEATURES = {"case_id", "split", "data_origin", "diagnosis"}


@pytest.fixture(scope="module")
def stage7_inputs(paths):
    return load_stage7_inputs(paths)


@pytest.fixture(scope="module")
def experiment(paths, stage7_inputs):
    return run_stage7_comparison(paths=paths, save=False, seeds=TEST_SEEDS)


def _class_names(inputs: Any) -> list[str]:
    return list(inputs.prepared.class_names)


def _expected_test_ids(inputs: Any) -> list[str]:
    return (
        inputs.dataset.loc[inputs.prepared.X_test.index, ID_COLUMN]
        .astype(str)
        .reset_index(drop=True)
        .tolist()
    )


def _make_environment(inputs: Any) -> InteractiveDiagnosticEnvironment:
    return InteractiveDiagnosticEnvironment(
        feature_names=inputs.prepared.feature_names,
        class_names=inputs.prepared.class_names,
        symptom_questions=inputs.question_texts,
        config=inputs.env_config,
    )


def _copy_protected_project(source_root: Path, destination_root: Path) -> None:
    """Copia solo los archivos que el experimento necesita y protege."""

    for relative in PROTECTED_RELATIVE_PATHS:
        source = source_root / relative
        if not source.is_file():
            continue
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def test_saved_artifacts_respect_official_contract(stage7_inputs):
    prepared = stage7_inputs.prepared

    assert len(prepared.feature_names) == 30
    assert tuple(prepared.feature_names) == tuple(stage7_inputs.catalogs.feature_columns)
    assert len(prepared.class_names) == 15
    assert FORBIDDEN_FEATURES.isdisjoint(prepared.feature_names)
    assert len(prepared.X_test) == 225

    assert tuple(stage7_inputs.agent.feature_names or ()) == tuple(prepared.feature_names)
    assert tuple(stage7_inputs.agent.class_names or ()) == tuple(prepared.class_names)
    assert stage7_inputs.test_seeds == tuple(range(10))

    rewards = stage7_inputs.env_config.rewards
    assert rewards.question_cost == pytest.approx(EXPECTED_QUESTION_COST)
    assert rewards.correct_diagnosis == pytest.approx(EXPECTED_CORRECT_REWARD)
    assert rewards.incorrect_diagnosis == pytest.approx(EXPECTED_INCORRECT_REWARD)
    assert rewards.max_questions == EXPECTED_MAX_QUESTIONS
    assert stage7_inputs.env_config.initial_reveal_fraction == pytest.approx(0.5)


def test_random_forest_uses_only_test_cases_and_saved_model(experiment, stage7_inputs, paths):
    rf = experiment["random_forest"]
    prepared = stage7_inputs.prepared
    predictions = pd.DataFrame(rf["predictions"])

    assert rf["protocol"]["split"] == "test"
    assert rf["protocol"]["n_cases"] == 225
    assert rf["protocol"]["retraining"] is False
    assert rf["protocol"]["hyperparameter_tuning"] is False
    assert set(rf["protocol"]["excluded_columns"]) == FORBIDDEN_FEATURES
    assert predictions["case_id"].tolist() == _expected_test_ids(stage7_inputs)
    assert not predictions["case_id"].duplicated().any()
    assert predictions.notna().all().all()

    loaded = load_model(paths.models_dir / "random_forest" / "random_forest.joblib")
    assert tuple(loaded.feature_names) == tuple(prepared.feature_names)
    assert tuple(loaded.class_names) == tuple(prepared.class_names)
    direct_predictions = predict(loaded.model, prepared.X_test)
    assert np.array_equal(
        np.asarray(direct_predictions).astype(str),
        predictions["diagnosis_pred"].astype(str).to_numpy(),
    )

    # Coincide con la métrica histórica: es el mismo modelo guardado, no uno nuevo.
    assert rf["metrics"]["accuracy"] == pytest.approx(0.8933333333333333)


def test_random_forest_metrics_match_sklearn(experiment, stage7_inputs):
    rf = experiment["random_forest"]
    labels = _class_names(stage7_inputs)
    y_true = stage7_inputs.prepared.y_test.astype(str).to_numpy()
    y_pred = pd.DataFrame(rf["predictions"])["diagnosis_pred"].astype(str).to_numpy()
    metrics = rf["metrics"]

    assert metrics["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert metrics["precision_macro"] == pytest.approx(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert metrics["recall_macro"] == pytest.approx(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert metrics["f1_macro"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert metrics["f1_weighted"] == pytest.approx(
        weighted_f1(y_true, y_pred, labels=tuple(labels))
    )
    assert np.array_equal(
        np.asarray(metrics["confusion_matrix"], dtype=int),
        confusion_matrix(y_true, y_pred, labels=labels),
    )
    assert int(np.asarray(metrics["confusion_matrix"]).sum()) == 225
    assert len(rf["per_class_metrics"]) == 15
    assert all(row["support"] == 15 for row in rf["per_class_metrics"])


def test_q_learning_primary_metrics_match_sklearn(experiment, stage7_inputs):
    protocol = experiment["q_learning"]["protocols"][PROTOCOL_HISTORIC]
    labels = _class_names(stage7_inputs)
    episodes = [row for row in protocol["episodes"] if row["scenario"] == 0]
    summary = protocol["primary"]

    assert len(episodes) == 225
    assert [row["case_id"] for row in episodes] == _expected_test_ids(stage7_inputs)
    assert all(row["scenario_seed"] == 0 for row in episodes)

    y_true = [row["diagnosis_true"] for row in episodes]
    y_pred = [row["diagnosis_pred"] for row in episodes]
    assert set(y_true) <= set(labels)
    assert set(y_pred) <= set(labels)
    assert summary["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert summary["precision_macro"] == pytest.approx(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert summary["recall_macro"] == pytest.approx(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert summary["f1_macro"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert summary["f1_weighted"] == pytest.approx(
        weighted_f1(y_true, y_pred, labels=tuple(labels))
    )
    assert np.array_equal(
        np.asarray(summary["confusion_matrix"], dtype=int),
        confusion_matrix(y_true, y_pred, labels=labels),
    )
    assert int(np.asarray(summary["confusion_matrix"]).sum()) == 225

    for index, row in enumerate(episodes):
        assert row["diagnosis_true"] == y_true[index]
        assert row["diagnosis_pred"] == y_pred[index]
        assert bool(row["correct"]) is (row["diagnosis_pred"] == row["diagnosis_true"])
        assert 0 <= int(row["questions"]) <= EXPECTED_MAX_QUESTIONS
        expected_reward = (
            EXPECTED_QUESTION_COST * int(row["questions"])
            + (EXPECTED_CORRECT_REWARD if row["correct"] else EXPECTED_INCORRECT_REWARD)
        )
        assert float(row["reward"]) == pytest.approx(expected_reward)


def test_q_learning_inference_uses_only_observable_symptoms(stage7_inputs, monkeypatch):
    symptoms = stage7_inputs.prepared.X_test.iloc[0].to_numpy(dtype=int)
    environment = _make_environment(stage7_inputs)
    environment.reset()

    observation = environment.current_observation
    assert [field.name for field in fields(observation)] == ["known_mask", "positive_mask"]
    assert not hasattr(environment, "diagnosis_true")
    assert "diagnosis" not in inspect.signature(run_simulated_episode).parameters

    recorded: list[tuple[int, bool]] = []
    original_step = environment.step

    def recording_step(action: int, *, positive: bool | None = None):
        if environment.is_question(action):
            assert positive is not None
            assert bool(positive) is bool(int(symptoms[int(action)]))
            recorded.append((int(action), bool(positive)))
        return original_step(action, positive=positive)

    monkeypatch.setattr(environment, "step", recording_step)

    class FirstQuestionThenDiagnose:
        def __init__(self) -> None:
            self.question: int | None = None

        def select_action(self, current_observation, allowed, *, training, rng):
            assert training is False
            if self.question is None:
                questions = [action for action in allowed if environment.is_question(action)]
                assert questions
                self.question = questions[0]
                return self.question, 0.0
            diagnoses = [action for action in allowed if environment.is_diagnosis(action)]
            return diagnoses[0], 0.0

    completed = run_simulated_episode(
        environment,
        symptoms,
        FirstQuestionThenDiagnose(),
        np.random.default_rng(0),
        max_steps=EXPECTED_MAX_QUESTIONS + 1,
    )

    assert completed is True
    assert environment.done is True
    assert len(recorded) == 1
    assert environment.answers == {recorded[0][0]: recorded[0][1]}
    assert 0 <= environment.predicted_class_index < 15


def test_episode_never_exceeds_the_question_limit(stage7_inputs):
    symptoms = np.zeros(30, dtype=int)

    class AlwaysAsk:
        def __init__(self, env: InteractiveDiagnosticEnvironment) -> None:
            self.env = env

        def select_action(self, current_observation, allowed, *, training, rng):
            assert training is False
            questions = [action for action in allowed if self.env.is_question(action)]
            if questions:
                return questions[0], 0.0
            return allowed[0], 0.0

    completed_environment = _make_environment(stage7_inputs)
    completed = run_simulated_episode(
        completed_environment,
        symptoms,
        AlwaysAsk(completed_environment),
        np.random.default_rng(0),
        max_steps=EXPECTED_MAX_QUESTIONS + 1,
    )
    assert completed is True
    assert completed_environment.questions_asked == EXPECTED_MAX_QUESTIONS
    assert completed_environment.done is True

    truncated_environment = _make_environment(stage7_inputs)
    truncated = run_simulated_episode(
        truncated_environment,
        symptoms,
        AlwaysAsk(truncated_environment),
        np.random.default_rng(0),
        max_steps=EXPECTED_MAX_QUESTIONS,
    )
    assert truncated is False
    assert truncated_environment.questions_asked == EXPECTED_MAX_QUESTIONS
    assert truncated_environment.done is False


def test_protocol_does_not_retrain_or_update_q(experiment, stage7_inputs, paths):
    assert experiment["protocol"]["retraining"] is False
    assert experiment["protocol"]["hyperparameter_tuning"] is False
    assert experiment["protocol"]["data_modified"] is False
    assert experiment["protocol"]["q_updates"] is False

    integrity = experiment["integrity"]
    assert integrity["checked_files"] >= 20
    assert integrity["changed_files"] == 0
    assert integrity["result"] == "sin cambios"

    for protocol in experiment["q_learning"]["protocols"].values():
        settings = protocol["protocol"]
        assert settings["q_table_unchanged"] is True
        assert settings["epsilon_unchanged"] is True
        assert settings["policy"] == "greedy (training=False, epsilon=0)"
        assert settings["max_questions"] == EXPECTED_MAX_QUESTIONS
        assert settings["question_cost"] == pytest.approx(EXPECTED_QUESTION_COST)
        assert "known_mask" in settings["masks"]
        assert "positive_mask" in settings["masks"]
        assert protocol["integrity"]["changed_files"] == 0

    fresh_agent, _ = load_agent(paths.models_dir / "q_learning" / "agent.json")
    assert q_table_signature(stage7_inputs.agent) == q_table_signature(fresh_agent)
    assert float(stage7_inputs.agent.epsilon) == pytest.approx(float(fresh_agent.epsilon))


def test_both_q_learning_protocols_are_recorded(experiment):
    protocols = experiment["q_learning"]["protocols"]
    assert set(protocols) == {PROTOCOL_HISTORIC, PROTOCOL_NO_INFO}

    historic = protocols[PROTOCOL_HISTORIC]
    no_info = protocols[PROTOCOL_NO_INFO]
    assert historic["protocol"]["initial_reveal_fraction"] == pytest.approx(0.5)
    assert no_info["protocol"]["initial_reveal_fraction"] == pytest.approx(0.0)
    assert historic["protocol"]["primary_seed"] == TEST_SEEDS[0]
    assert no_info["protocol"]["primary_seed"] == TEST_SEEDS[0]
    assert len(historic["episodes"]) == len(TEST_SEEDS) * 225
    assert len(no_info["episodes"]) == len(TEST_SEEDS) * 225
    assert historic["questions_summary"]["diagnoses_completed"] == len(historic["episodes"])
    assert no_info["questions_summary"]["diagnoses_completed_rate"] == 1.0
    assert historic["questions_summary"]["max"] <= EXPECTED_MAX_QUESTIONS
    assert no_info["questions_summary"]["max"] <= EXPECTED_MAX_QUESTIONS
    assert "Solo en la capa de evaluación" in historic["protocol"]["true_label_access"]
    assert "después" in historic["protocol"]["true_label_access"]


def test_evaluation_is_reproducible_without_writing(paths, experiment):
    repeated = run_stage7_comparison(paths=paths, save=False, seeds=(0,))

    assert repeated["random_forest"]["metrics"] == experiment["random_forest"]["metrics"]
    assert repeated["random_forest"]["predictions"] == experiment["random_forest"]["predictions"]

    for name in (PROTOCOL_HISTORIC, PROTOCOL_NO_INFO):
        first = experiment["q_learning"]["protocols"][name]
        second = repeated["q_learning"]["protocols"][name]
        for key in (
            "primary",
            "primary_per_class_metrics",
            "primary_top_confusions",
        ):
            assert second[key] == first[key], f"{name}: {key} no es reproducible"
        # El primer bloque de episodios corresponde siempre a la semilla 0.
        assert second["episodes"][:225] == first["episodes"][:225]

    assert repeated["integrity"]["changed_files"] == 0


def test_comparison_summary_and_criteria_are_consistent(experiment):
    summary = experiment["dataset_summary"]
    assert summary["rows"] == 1500
    assert summary["features"] == 30
    assert summary["classes"] == 15
    assert (summary["train"], summary["validation"], summary["test"]) == (1050, 225, 225)
    assert summary["data_origin"] == "synthetic"
    assert experiment["protocol"]["primary_predictions_per_model"] == 225

    criteria = {row["criterio"]: row for row in experiment["comparison"]["criteria"]}
    assert {
        "Enfoque de aprendizaje",
        "Información necesaria",
        "Cantidad de interacciones",
        "Métricas de clasificación",
        "Cantidad de preguntas",
        "Tiempo de inferencia",
        "Comportamiento con información parcial",
    }.issubset(criteria)
    assert "Accuracy" in criteria["Métricas de clasificación"]["random_forest"]
    assert "Media" in criteria["Cantidad de preguntas"]["q_learning"]
    assert "No se declara" in experiment["comparison"]["note"]
    assert experiment["artifacts"] == {"directory": None, "files": []}


def test_missing_artifacts_are_reported_before_evaluation(paths, tmp_path):
    empty_paths = type(paths).from_root(tmp_path / "proyecto_vacio")
    empty_paths.raw_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises((FileNotFoundError, Stage7Error)):
        run_stage7_comparison(paths=empty_paths, save=False, seeds=(0,))


def test_saving_generates_new_artifacts_without_touching_originals(paths, tmp_path):
    protected_before = stage7_artifact_hashes(paths)
    temporary_root = tmp_path / "proyecto_temporal"
    temporary_paths = type(paths).from_root(temporary_root)
    _copy_protected_project(paths.root, temporary_root)

    document = run_stage7_comparison(paths=temporary_paths, save=True, seeds=(0,))

    assert document["integrity"]["checked_files"] >= 20
    assert document["integrity"]["changed_files"] == 0
    assert stage7_artifact_hashes(paths) == protected_before

    expected_files = (
        "reports/stage7/rf_results.json",
        "reports/stage7/rf_predictions.csv",
        "reports/stage7/rf_per_class_metrics.csv",
        "reports/stage7/rf_confusion_matrix.csv",
        "reports/stage7/rf_pattern_analysis.csv",
        "reports/stage7/rf_partial_information.csv",
        "reports/stage7/rf_confusion_matrix.png",
        "reports/stage7/ql_results.json",
        "reports/stage7/ql_episodes_historico_revelacion_parcial.csv",
        "reports/stage7/ql_episodes_sin_informacion_inicial.csv",
        "reports/stage7/ql_per_class_historico_revelacion_parcial.csv",
        "reports/stage7/ql_questions_historico_revelacion_parcial.csv",
        "reports/stage7/comparison_results.json",
        "reports/stage7/comparison_table.csv",
        "reports/stage7/comparison_per_class.csv",
        "reports/stage7/comparison_questions.csv",
        "reports/stage7/metrics_comparison.png",
        "reports/stage7/confusion_random_forest.png",
        "reports/stage7/confusion_q_learning.png",
        "reports/stage7/question_distribution.png",
        "reports/stage7/per_class_f1_comparison.png",
        "docs/evaluacion_experimental.md",
    )
    assert all((temporary_root / name).is_file() for name in expected_files)

    registered = document["artifacts"]["files"]
    assert len(registered) >= 10
    assert all((temporary_root / name).is_file() for name in registered)

    report = (temporary_root / "docs" / "evaluacion_experimental.md").read_text(
        encoding="utf-8"
    )
    assert "ETAPA 7" in report
    assert "sintético" in report.lower()

    saved_results = json.loads(
        (temporary_root / "reports" / "stage7" / "comparison_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved_results["protocol"]["retraining"] is False
    assert saved_results["protocol"]["q_updates"] is False
    assert saved_results["integrity"]["changed_files"] == 0
