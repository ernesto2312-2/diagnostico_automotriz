"""Pruebas del entorno simulado de preguntas sobre síntomas."""

from __future__ import annotations

import numpy as np
import pytest

from src.reinforcement.environment import (
    ACTION_COUNT,
    DIAGNOSIS_ACTION_COUNT,
    SYMPTOM_ACTION_COUNT,
    DiagnosticEnvironment,
    EnvironmentConfig,
    EnvironmentError,
    Observation,
    RewardConfig,
    build_question_texts,
)


@pytest.fixture()
def tiny_env(prepared_data):
    matrix = np.zeros((15, SYMPTOM_ACTION_COUNT), dtype=int)
    for index in range(15):
        matrix[index, index] = 1
        matrix[index, (index + 15) % SYMPTOM_ACTION_COUNT] = 1
    return DiagnosticEnvironment(
        matrix,
        np.arange(15),
        class_names=prepared_data.class_names,
        feature_names=prepared_data.feature_names,
        case_ids=[f"caso-{index}" for index in range(15)],
    )


def test_constants_and_default_config():
    assert SYMPTOM_ACTION_COUNT == 30
    assert DIAGNOSIS_ACTION_COUNT == 15
    assert ACTION_COUNT == 45
    config = EnvironmentConfig()
    assert config.rewards.question_cost == -0.2
    assert config.rewards.correct_diagnosis == 10.0
    assert config.rewards.incorrect_diagnosis == -10.0
    assert config.rewards.max_questions == 10
    assert config.initial_reveal_fraction == 0.5


def test_invalid_reward_configuration():
    with pytest.raises(EnvironmentError):
        RewardConfig(question_cost=0.0)
    with pytest.raises(EnvironmentError):
        RewardConfig(correct_diagnosis=-1.0)
    with pytest.raises(EnvironmentError):
        RewardConfig(max_questions=-1)
    with pytest.raises(EnvironmentError):
        EnvironmentConfig(initial_reveal_fraction=1.2)


def test_observation_distinguishes_three_states():
    observed = Observation(known_mask=0b011, positive_mask=0b001)
    assert observed.known_count == 2
    assert observed.positive_count == 1
    assert observed.key == (3, 1)
    assert set(observed.as_dict()) == {
        "known_mask",
        "positive_mask",
        "known_count",
        "positive_count",
    }
    with pytest.raises(EnvironmentError):
        Observation(known_mask=0b001, positive_mask=0b010)


def test_reset_reveals_only_positive_symptoms(tiny_env):
    rng = np.random.default_rng(42)
    observation = tiny_env.reset(0, rng)
    row = tiny_env.symptom_matrix[0]
    assert observation.positive_mask == observation.known_mask
    assert observation.known_mask != 0
    for index in range(30):
        if observation.known_mask & (1 << index):
            assert row[index] == 1
    assert observation.known_count == 1  # ceil(2 * 0.5)


def test_question_updates_masks_without_leaking_label(tiny_env):
    rng = np.random.default_rng(7)
    observation = tiny_env.reset(0, rng)
    pending_positive = next(
        index for index in (0, 15) if not observation.known_mask & (1 << index)
    )
    # El síntoma 14 no está presente en el caso 0.
    result = tiny_env.step(14)
    assert result.action_kind == "pregunta"
    assert result.reward == -0.2
    assert result.observation.known_mask & (1 << 14)
    assert not result.observation.positive_mask & (1 << 14)
    assert "true_class_index" not in result.as_dict()

    result = tiny_env.step(pending_positive)
    assert result.observation.known_mask & (1 << pending_positive)
    assert result.observation.positive_mask & (1 << pending_positive)
    assert tiny_env.questions_asked == 2
    final = tiny_env.step(30)  # diagnóstico de la clase 0
    assert final.done
    assert tiny_env.outcome.true_class_index == 0  # solo para evaluación


def test_cannot_ask_twice_and_cannot_exceed_limit(tiny_env):
    rng = np.random.default_rng(11)
    observation = tiny_env.reset(1, rng)
    first_question = next(action for action in tiny_env.allowed_actions(observation) if action < 30)
    tiny_env.step(first_question)
    assert first_question not in tiny_env.allowed_actions()

    for _ in range(9):
        action = next(action for action in tiny_env.allowed_actions() if action < 30)
        tiny_env.step(action)
    assert tiny_env.questions_asked == 10
    assert tiny_env.allowed_actions() == tuple(range(30, 45))
    with pytest.raises(EnvironmentError):
        tiny_env.step(0)


def test_rewards_and_episode_outcome(tiny_env):
    rng = np.random.default_rng(3)
    tiny_env.reset(2, rng)
    tiny_env.step(next(action for action in tiny_env.allowed_actions() if action < 30))
    result = tiny_env.step(30 + 2)
    assert result.done
    assert result.reward == 10.0
    assert tiny_env.outcome.correct
    assert tiny_env.outcome.total_reward == pytest.approx(9.8)
    assert tiny_env.outcome.case_id == "caso-2"

    tiny_env.reset(2, rng)
    result = tiny_env.step(30 + 3)
    assert result.reward == -10.0
    assert not tiny_env.outcome.correct
    assert tiny_env.outcome.total_reward == pytest.approx(-10.0)


def test_invalid_actions_and_observations(tiny_env):
    tiny_env.reset(0, np.random.default_rng(5))
    with pytest.raises(EnvironmentError):
        tiny_env.step(45)
    with pytest.raises(EnvironmentError):
        tiny_env.step(-1)
    stale = Observation(known_mask=0, positive_mask=0)
    with pytest.raises(EnvironmentError):
        tiny_env.allowed_actions(stale)


def test_question_texts_come_from_catalog(catalogs, tiny_env):
    texts = build_question_texts(catalogs.symptoms, tiny_env.feature_names)
    assert len(texts) == 30
    assert texts[0].startswith("¿Presenta actualmente este síntoma:")
    assert "La luz del ABS permanece encendida" in texts[0]


def test_environment_rejects_non_binary_matrix(prepared_data):
    matrix = np.full((15, 30), 2, dtype=int)
    with pytest.raises(EnvironmentError):
        DiagnosticEnvironment(
            matrix,
            np.arange(15),
            class_names=prepared_data.class_names,
            feature_names=prepared_data.feature_names,
        )
