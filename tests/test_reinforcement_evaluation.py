"""Pruebas de evaluación, gráficos y experimento completo de Q-Learning."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from src.reinforcement.environment import (
    SYMPTOM_ACTION_COUNT,
    DiagnosticEnvironment,
)
from src.reinforcement.evaluation import (
    evaluate_agent,
    performance_by_questions,
    plot_comparison_with_random_forest,
    plot_questions_behavior,
    plot_training_history,
    plot_validation_test,
    run_reinforcement_experiment,
    split_results_by_pattern,
    summarize_results,
)
from src.reinforcement.q_learning import QLearningAgent, QLearningConfig
from src.reinforcement.training import TrainingConfig, train_agent


@pytest.fixture()
def tiny_env(prepared_data):
    matrix = np.zeros((15, SYMPTOM_ACTION_COUNT), dtype=int)
    for index in range(15):
        matrix[index, index] = 1
    return DiagnosticEnvironment(
        matrix,
        np.arange(15),
        class_names=prepared_data.class_names,
        feature_names=prepared_data.feature_names,
        case_ids=[f"caso-{index}" for index in range(15)],
    )


@pytest.fixture()
def trained_agent(tiny_env):
    agent = QLearningAgent(QLearningConfig(seed=4))
    train_agent(agent, tiny_env, TrainingConfig(episodes=30, seed=4, window_size=10))
    return agent


def test_evaluation_uses_greedy_policy_without_updating_q(tiny_env, trained_agent):
    before = copy.deepcopy(trained_agent.q_table)
    epsilon_before = trained_agent.epsilon
    results = evaluate_agent(trained_agent, tiny_env, seeds=(0, 1, 2))
    assert len(results) == 45
    assert {result.scenario_seed for result in results} == {0, 1, 2}
    assert trained_agent.q_table == before
    assert trained_agent.epsilon == pytest.approx(epsilon_before)
    assert all(0 <= result.questions <= 10 for result in results)


def test_evaluation_is_reproducible(tiny_env, trained_agent):
    first = evaluate_agent(trained_agent, tiny_env, seeds=(7,))
    second = evaluate_agent(trained_agent, tiny_env, seeds=(7,))
    assert [result.as_dict() for result in first] == [result.as_dict() for result in second]


def test_summary_metrics_and_question_behavior(tiny_env, trained_agent, prepared_data):
    results = evaluate_agent(trained_agent, tiny_env, seeds=(0, 1))
    summary = summarize_results(results, prepared_data.class_names)
    for key in (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "mean_questions",
        "correct_diagnosis_rate",
        "mean_reward",
        "question_limit_rate",
        "confusion_matrix",
    ):
        assert key in summary
    assert summary["episodes"] == 30
    assert 0.0 <= summary["accuracy"] <= 1.0
    assert sum(summary["questions_histogram"].values()) == 30

    frame = performance_by_questions(results)
    assert frame["episodes"].sum() == 30
    assert frame["share"].sum() == pytest.approx(1.0)


def test_split_results_by_pattern(tiny_env, trained_agent):
    results = evaluate_agent(trained_agent, tiny_env, seeds=(0, 1))
    mask = np.asarray([True] + [False] * 14)
    seen, unseen = split_results_by_pattern(results, mask, 2)
    assert len(seen) == 28
    assert len(unseen) == 2
    with pytest.raises(ValueError):
        split_results_by_pattern(results, mask, 3)


def test_plots_and_comparison_are_generated(
    tiny_env, trained_agent, prepared_data, tmp_path
):
    history = train_agent(
        QLearningAgent(QLearningConfig(seed=8)), tiny_env, TrainingConfig(episodes=12, seed=8, window_size=5)
    )
    results = evaluate_agent(trained_agent, tiny_env, seeds=(0, 1))
    summary = summarize_results(results, prepared_data.class_names)

    paths = plot_training_history(history, tmp_path, window_size=5)
    assert len(paths) == 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)

    comparison_paths = plot_validation_test(summary, summary, tmp_path)
    assert len(comparison_paths) == 2
    rf_path = plot_comparison_with_random_forest(
        {"accuracy": 0.9, "precision_macro": 0.9, "recall_macro": 0.9, "f1_macro": 0.9},
        summary,
        tmp_path,
    )
    questions_path = plot_questions_behavior(performance_by_questions(results), tmp_path)
    assert rf_path.is_file()
    assert questions_path.is_file()


def test_full_experiment_runs_with_small_config(paths):
    document = run_reinforcement_experiment(
        paths=paths,
        training_config=TrainingConfig(episodes=12, seed=3, window_size=5),
        q_config=QLearningConfig(seed=3),
        validation_seeds=(0,),
        test_seeds=(1,),
        save=False,
    )
    assert document["dataset"]["train"] == 1050
    assert document["dataset"]["validation"] == 225
    assert document["dataset"]["test"] == 225
    assert document["validation"]["episodes"] == 225
    assert document["test"]["episodes"] == 225
    assert document["pattern_analysis"]["unseen_count"] > 0
    assert document["comparison"]["random_forest_test"]["accuracy"] == pytest.approx(
        0.8933333333, abs=1e-6
    )
