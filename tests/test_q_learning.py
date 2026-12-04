"""Pruebas del agente Q-Learning tabular."""

from __future__ import annotations

import numpy as np
import pytest

from src.reinforcement.environment import Observation
from src.reinforcement.q_learning import (
    QLearningAgent,
    QLearningConfig,
    QLearningError,
    load_agent,
    save_agent,
)


def make_agent(**overrides):
    return QLearningAgent(QLearningConfig(**overrides))


def test_default_hyperparameters():
    config = QLearningConfig()
    assert config.learning_rate == 0.1
    assert config.discount_factor == 0.95
    assert config.epsilon_initial == 1.0
    assert config.epsilon_min == 0.05
    assert config.epsilon_decay == 0.9995
    assert config.seed == 42
    with pytest.raises(QLearningError):
        QLearningConfig(learning_rate=0)
    with pytest.raises(QLearningError):
        QLearningConfig(epsilon_min=0.9, epsilon_initial=0.1)


def test_state_key_and_unseen_q_values():
    agent = make_agent()
    observation = Observation(known_mask=0b101, positive_mask=0b001)
    assert agent.state_key(observation) == (5, 1)
    values = agent.q_values((5, 1), (0, 30))
    assert values == {0: 0.0, 30: 0.0}
    assert agent.state_count == 0
    with pytest.raises(QLearningError):
        agent.q_values((2, 1), (0,))


def test_q_update_matches_equation():
    agent = make_agent(learning_rate=0.1, discount_factor=0.95)
    state = (0b001, 0b001)
    next_state = (0b011, 0b001)
    agent.q_table.setdefault(next_state, {})[30] = 4.0
    agent.q_table[next_state][31] = 7.0
    new_value = agent.update(state, 30, -0.2, next_state, (30, 31), done=False)
    assert new_value == pytest.approx(0.1 * (-0.2 + 0.95 * 7.0))
    assert agent.q_table[state][30] == pytest.approx(new_value)
    assert agent.action_count == 1 + 2  # estado actual + estado siguiente


def test_terminal_update_ignores_future():
    agent = make_agent()
    new_value = agent.update((0, 0), 30, 10.0, (0, 0), (), done=True)
    assert new_value == pytest.approx(1.0)
    with pytest.raises(QLearningError):
        agent.update((0, 0), 30, 1.0, (0, 0), None, done=False)


def test_epsilon_greedy_and_greedy_tie_breaking():
    agent = make_agent(epsilon_initial=1.0, epsilon_min=1.0)
    observation = Observation(1, 1)
    selected = {
        agent.select_action(observation, (0, 1, 30), training=True)[0] for _ in range(100)
    }
    assert selected == {0, 1, 30}

    # training=False ignora epsilon, aunque quede exploración activa.
    agent = make_agent()
    agent.q_table[(1, 1)] = {0: 4.0, 30: 9.0}
    action, value = agent.select_action(observation, (0, 30), training=False)
    assert (action, value) == (30, 9.0)


def test_epsilon_decay_respects_minimum():
    agent = make_agent()
    agent.epsilon = 0.05001
    assert agent.decay_epsilon() == pytest.approx(0.05)
    for _ in range(10):
        assert agent.decay_epsilon() == pytest.approx(0.05)


def test_invalid_actions_rejected():
    agent = make_agent()
    observation = Observation(1, 1)
    with pytest.raises(QLearningError):
        agent.select_action(observation, (45,), training=False)
    with pytest.raises(QLearningError):
        agent.select_action(observation, (), training=False)
    with pytest.raises(QLearningError):
        agent.update((1, 1), 45, 1.0, (1, 1), (), done=True)


def test_save_and_load_preserves_behavior_and_contract(tmp_path):
    features = tuple(f"s{n:02d}_{suffix}" for n in range(1, 16) for suffix in "ab")
    classes = tuple(f"clase-{index}" for index in range(15))
    agent = QLearningAgent(
        QLearningConfig(seed=17), feature_names=features, class_names=classes
    )
    observation = Observation(0b0011, 0b0001)
    agent.update(observation.key, 30, 10.0, observation.key, (), done=True)
    agent.update(observation.key, 0, -0.2, observation.key, (30,), done=False)
    agent.epsilon = 0.07
    metadata = {"training": {"episodes": 5}, "seed": 17}
    path = save_agent(agent, tmp_path / "q_learning" / "agent.json", metadata=metadata)

    loaded, loaded_metadata = load_agent(path)
    assert loaded_metadata["training"] == {"episodes": 5}
    assert loaded.feature_names == features
    assert loaded.class_names == classes
    assert loaded.config.seed == 17
    assert loaded.epsilon == pytest.approx(0.07)
    assert loaded.q_table == agent.q_table

    first_rng = np.random.default_rng(99)
    second_rng = np.random.default_rng(99)
    original_action = agent.select_action(observation, (0, 30), training=False, rng=first_rng)
    loaded_action = loaded.select_action(observation, (0, 30), training=False, rng=second_rng)
    assert original_action == loaded_action


def test_load_rejects_wrong_feature_and_class_counts(tmp_path):
    agent = make_agent()
    path = tmp_path / "agent.json"
    save_agent(agent, path)
    document = path.read_text(encoding="utf-8").replace(
        '"feature_names": []', '"feature_names": ["s01_a"]'
    )
    path.write_text(document, encoding="utf-8")
    with pytest.raises(QLearningError):
        load_agent(path)
