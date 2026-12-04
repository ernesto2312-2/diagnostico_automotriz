"""Sesión interactiva de preguntas con el agente Q-Learning guardado.

ETAPA 6. Orquesta la política del agente y el entorno interactivo de
:inmod:`src.reinforcement.interactive`. No entrena, no actualiza Q y no lee
etiquetas verdaderas: únicamente pasa al entorno las respuestas del usuario.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ...data.catalogs import CatalogData
from ...reinforcement.environment import (
    SYMPTOM_ACTION_COUNT,
    EnvironmentConfig,
    RewardConfig,
)
from ...reinforcement.interactive import InteractiveDiagnosticEnvironment
from ...reinforcement.q_learning import QLearningAgent


DEFAULT_INTERACTION_SEED = 42
Q_LEARNING_ARTIFACT = "agent.json"


def _reward_config_from_metadata(metadata: Mapping[str, object]) -> RewardConfig:
    """Recupera el límite y costes con los que se entrenó al agente."""

    raw = metadata.get("reward_configuration")
    if not isinstance(raw, Mapping):
        return RewardConfig()
    try:
        return RewardConfig(
            question_cost=float(raw["question_cost"]),
            correct_diagnosis=float(raw["correct_diagnosis"]),
            incorrect_diagnosis=float(raw["incorrect_diagnosis"]),
            max_questions=int(raw["max_questions"]),
        )
    except (KeyError, TypeError, ValueError):
        return RewardConfig()


@dataclass
class QInteractionSession:
    """Estado de una entrevista: acción pendiente, respuestas y diagnóstico."""

    agent: QLearningAgent
    environment: InteractiveDiagnosticEnvironment
    class_names: tuple[str, ...]
    rng: np.random.Generator
    seed: int
    pending_action: int | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    predicted_class_index: int | None = None
    finished: bool = False

    @property
    def pending_question_index(self) -> int | None:
        if self.pending_action is None:
            return None
        if InteractiveDiagnosticEnvironment.is_question(self.pending_action):
            return int(self.pending_action)
        return None

    @property
    def pending_diagnosis_index(self) -> int | None:
        if self.pending_action is None:
            return None
        if InteractiveDiagnosticEnvironment.is_diagnosis(self.pending_action):
            return int(self.pending_action) - SYMPTOM_ACTION_COUNT
        return None

    @property
    def questions_asked(self) -> int:
        return self.environment.questions_asked

    @property
    def max_questions(self) -> int:
        return int(self.environment.config.rewards.max_questions)

    @property
    def progress(self) -> float:
        if self.max_questions <= 0:
            return 1.0 if self.finished else 0.0
        return min(self.questions_asked / self.max_questions, 1.0)

    @property
    def diagnosis(self) -> str | None:
        if self.predicted_class_index is None:
            return None
        return self.class_names[int(self.predicted_class_index)]

    def _select_next_action(self) -> None:
        observation = self.environment.current_observation
        allowed = self.environment.allowed_actions(observation)
        # training=False equivale a epsilon=0: sin exploración aleatoria.
        # El generador solo resuelve empates, como en la evaluación guardada.
        action, _ = self.agent.select_action(
            observation, allowed, training=False, rng=self.rng
        )
        self.pending_action = int(action)

    def submit_answer(self, positive: bool) -> None:
        """Registra la respuesta real del cliente y pide la siguiente acción."""

        if self.finished:
            raise ValueError("La entrevista ya terminó")
        question_index = self.pending_question_index
        if question_index is None:
            raise ValueError("El agente no está esperando una respuesta")

        result = self.environment.step(self.pending_action, positive=bool(positive))
        self.history.append(
            {
                "tipo": "pregunta",
                "indice": question_index,
                "pregunta": self.environment.question_text(question_index),
                "respuesta": bool(positive),
            }
        )
        if result.done:  # Defensivo: una pregunta nunca debería terminar.
            self._finish_from_step()
            return
        self._select_next_action()

    def emit_diagnosis(self) -> None:
        """Ejecuta la acción de diagnóstico ya elegida por la política."""

        if self.finished:
            raise ValueError("La entrevista ya terminó")
        if self.pending_diagnosis_index is None:
            raise ValueError("El agente todavía no ha elegido un prediagnóstico")
        result = self.environment.step(self.pending_action)
        if not result.done or result.diagnosis_index is None:
            raise ValueError("La acción de diagnóstico no terminó correctamente")
        self.history.append(
            {
                "tipo": "diagnostico",
                "indice": int(result.diagnosis_index),
                "diagnosis": self.class_names[int(result.diagnosis_index)],
            }
        )
        self._finish_from_step()

    def _finish_from_step(self) -> None:
        self.predicted_class_index = self.environment.predicted_class_index
        self.pending_action = None
        self.finished = True

    def answered_summary(self, catalogs: CatalogData | None = None) -> list[dict[str, object]]:
        """Síntomas respondidos con el texto del catálogo."""

        from .model_service import symptom_labels

        resolved = catalogs  # importación diferida para evitar ciclos
        labels = symptom_labels(resolved)
        return self.environment.answered_summary(labels)


def create_q_interaction_session(
    agent: QLearningAgent,
    metadata: Mapping[str, object],
    catalogs: CatalogData,
    *,
    symptom_questions: Sequence[str] | None = None,
    seed: int = DEFAULT_INTERACTION_SEED,
) -> QInteractionSession:
    """Construye una sesión limpia a partir del agente cargado."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed debe ser entero")

    questions = (
        tuple(str(text) for text in symptom_questions)
        if symptom_questions is not None
        else tuple(
            f"¿Presenta actualmente este síntoma: {row.symptom_es}?"
            for row in catalogs.symptoms.itertuples(index=False)
        )
    )
    config = EnvironmentConfig(rewards=_reward_config_from_metadata(metadata))
    environment = InteractiveDiagnosticEnvironment(
        feature_names=catalogs.feature_columns,
        class_names=catalogs.class_names,
        symptom_questions=questions,
        config=config,
    )
    session = QInteractionSession(
        agent=agent,
        environment=environment,
        class_names=catalogs.class_names,
        rng=np.random.default_rng(seed),
        seed=seed,
    )
    environment.reset()
    session._select_next_action()
    return session


def q_table_snapshot(agent: QLearningAgent) -> dict[tuple[int, int], dict[int, float]]:
    """Copia de la tabla Q para comprobar que la interfaz no la modifica."""

    return {
        tuple(key): {int(action): float(value) for action, value in values.items()}
        for key, values in agent.q_table.items()
    }


def q_table_path() -> Path:
    """Ruta del artefacto; expuesta para pruebas de no modificación."""

    from ...data.loader import ProjectPaths

    return ProjectPaths().models_dir / "q_learning" / Q_LEARNING_ARTIFACT
