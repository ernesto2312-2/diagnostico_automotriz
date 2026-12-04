"""Pruebas del bucle de entrenamiento y de la separación de particiones."""

from __future__ import annotations

import numpy as np
import pytest

from src.reinforcement.environment import (
    SYMPTOM_ACTION_COUNT,
    DiagnosticEnvironment,
    EnvironmentConfig,
)
from src.reinforcement.q_learning import QLearningAgent, QLearningConfig
from src.reinforcement.training import TrainingConfig, TrainingError, train_agent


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
        case_ids=[f"train-{index}" for index in range(15)],
    )


def test_training_records_and_history(tiny_env):
    agent = QLearningAgent(QLearningConfig(seed=5))
    config = TrainingConfig(episodes=25, seed=5, window_size=10)
    history = train_agent(agent, tiny_env, config)

    assert len(history.records) == 25
    assert all(0 <= record.case_index < tiny_env.n_cases for record in history.records)
    assert all(0 <= record.questions <= 10 for record in history.records)
    assert agent.epsilon < QLearningConfig().epsilon_initial
    assert agent.epsilon >= QLearningConfig().epsilon_min
    assert agent.state_count > 0
    assert history.summary(10)["episodes"] == 25
    assert len(history.windows(10)) == 3


def test_training_is_reproducible(tiny_env):
    first = QLearningAgent(QLearningConfig(seed=12))
    second = QLearningAgent(QLearningConfig(seed=12))
    config = TrainingConfig(episodes=15, seed=12, window_size=5)
    first_history = train_agent(first, tiny_env, config)
    second_history = train_agent(second, tiny_env, config)

    assert first.q_table == second.q_table
    assert [record.reward for record in first_history.records] == [
        record.reward for record in second_history.records
    ]
    assert first.epsilon == pytest.approx(second.epsilon)


def test_invalid_training_config(tiny_env):
    agent = QLearningAgent()
    with pytest.raises(TrainingError):
        train_agent(agent, tiny_env, TrainingConfig(episodes=0))
    with pytest.raises(TrainingError):
        TrainingConfig(window_size=0)


def test_environment_built_from_train_has_no_test_or_validation_cases(prepared_data):
    train_env = DiagnosticEnvironment(
        prepared_data.X_train.to_numpy(dtype=int),
        np.asarray([prepared_data.class_names.index(str(label)) for label in prepared_data.y_train]),
        class_names=prepared_data.class_names,
        feature_names=prepared_data.feature_names,
        case_ids=tuple(str(index) for index in prepared_data.X_train.index),
        config=EnvironmentConfig(),
    )
    train_ids = set(train_env.case_ids)
    validation_ids = {str(index) for index in prepared_data.X_validation.index}
    test_ids = {str(index) for index in prepared_data.X_test.index}
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert train_env.n_cases == len(prepared_data.X_train)
    assert np.array_equal(train_env.symptom_matrix, prepared_data.X_train.to_numpy(dtype=int))
