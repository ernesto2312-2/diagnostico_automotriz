"""Entrenamiento del agente Q-Learning con episodios simulados.

Cada episodio selecciona un caso del entorno (que debe haberse construido solo
con la partición train), revela una parte aleatoria de sus síntomas presentes y
ejecuta la interacción hasta el diagnóstico final. No se usa validation ni test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .environment import DiagnosticEnvironment
from .q_learning import QLearningAgent


class TrainingError(ValueError):
    """La configuración de entrenamiento no es válida."""


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 20_000
    seed: int = 42
    window_size: int = 500

    def __post_init__(self) -> None:
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int):
            raise TrainingError("episodes debe ser entero")
        if self.episodes <= 0:
            raise TrainingError("episodes debe ser positivo")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TrainingError("seed debe ser entero")
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int):
            raise TrainingError("window_size debe ser entero")
        if self.window_size <= 0:
            raise TrainingError("window_size debe ser positivo")

    def as_dict(self) -> dict[str, int]:
        return {
            "episodes": int(self.episodes),
            "seed": int(self.seed),
            "window_size": int(self.window_size),
        }


@dataclass(frozen=True)
class TrainingRecord:
    episode: int
    case_index: int
    reward: float
    questions: int
    epsilon: float
    correct: bool
    reached_question_limit: bool


class TrainingHistory:
    """Historial de episodios y ventanas móviles para los gráficos."""

    def __init__(self, records: Sequence[TrainingRecord] | None = None) -> None:
        self.records: list[TrainingRecord] = list(records or [])

    def append(self, record: TrainingRecord) -> None:
        self.records.append(record)

    def windows(self, window_size: int = 500) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "episode_end",
                    "mean_reward",
                    "mean_questions",
                    "accuracy",
                    "epsilon",
                    "question_limit_rate",
                ]
            )
        frame = self.to_frame()
        rows = []
        for start in range(0, len(frame), window_size):
            chunk = frame.iloc[start : start + window_size]
            rows.append(
                {
                    "episode_end": int(chunk["episode"].iloc[-1]),
                    "mean_reward": float(chunk["reward"].mean()),
                    "mean_questions": float(chunk["questions"].mean()),
                    "accuracy": float(chunk["correct"].mean()),
                    "epsilon": float(chunk["epsilon"].iloc[-1]),
                    "question_limit_rate": float(chunk["reached_question_limit"].mean()),
                }
            )
        return pd.DataFrame(rows)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "episode": record.episode,
                    "case_index": record.case_index,
                    "reward": record.reward,
                    "questions": record.questions,
                    "epsilon": record.epsilon,
                    "correct": int(record.correct),
                    "reached_question_limit": int(record.reached_question_limit),
                }
                for record in self.records
            ]
        )

    def summary(self, window_size: int = 500) -> dict[str, object]:
        windows = self.windows(window_size)
        if windows.empty:
            return {"episodes": 0}
        first = windows.iloc[0]
        last = windows.iloc[-1]
        return {
            "episodes": int(len(self.records)),
            "first_window_mean_reward": float(first["mean_reward"]),
            "last_window_mean_reward": float(last["mean_reward"]),
            "first_window_accuracy": float(first["accuracy"]),
            "last_window_accuracy": float(last["accuracy"]),
            "last_window_mean_questions": float(last["mean_questions"]),
            "epsilon_start": float(self.records[0].epsilon),
            "epsilon_end": float(self.records[-1].epsilon),
            "overall_mean_reward": float(np.mean([record.reward for record in self.records])),
            "overall_mean_questions": float(np.mean([record.questions for record in self.records])),
            "overall_accuracy": float(np.mean([record.correct for record in self.records])),
        }


def train_agent(
    agent: QLearningAgent,
    environment: DiagnosticEnvironment,
    config: TrainingConfig | None = None,
) -> TrainingHistory:
    """Entrena con episodios del entorno; nunca modifica validation ni test."""

    training_config = config or TrainingConfig()
    if environment.n_cases <= 0:
        raise TrainingError("El entorno de entrenamiento está vacío")
    rng = np.random.default_rng(training_config.seed)
    history = TrainingHistory()
    max_steps = environment.config.rewards.max_questions + 1

    for episode in range(1, training_config.episodes + 1):
        case_index = int(rng.integers(environment.n_cases))
        observation = environment.reset(case_index, rng)
        reached_limit = False
        total_reward = 0.0
        questions = 0

        for _ in range(max_steps):
            state = agent.state_key(observation)
            allowed = environment.allowed_actions(observation)
            action, _ = agent.select_action(observation, allowed, training=True)
            result = environment.step(action)
            total_reward += float(result.reward)
            reached_limit = reached_limit or result.reached_question_limit

            if result.done:
                agent.update(
                    state,
                    action,
                    result.reward,
                    agent.state_key(result.observation),
                    (),
                    done=True,
                )
                break

            next_allowed = environment.allowed_actions(result.observation)
            agent.update(
                state,
                action,
                result.reward,
                agent.state_key(result.observation),
                next_allowed,
                done=False,
            )
            observation = result.observation
            questions += 1
        else:
            raise TrainingError("El episodio no terminó dentro del límite de preguntas")

        outcome = environment.outcome
        history.append(
            TrainingRecord(
                episode=episode,
                case_index=case_index,
                reward=total_reward,
                questions=questions,
                epsilon=agent.epsilon,
                correct=outcome.correct,
                reached_question_limit=reached_limit,
            )
        )
        agent.decay_epsilon()

    return history
