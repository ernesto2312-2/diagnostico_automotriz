"""Entorno simulado de preguntas sobre síntomas para Q-Learning.

Decisión metodológica de la ETAPA 4
-----------------------------------
El agente no realiza pruebas mecánicas: solo pregunta al cliente por síntomas
observables. El estado se representa con dos máscaras de 30 bits:

- ``known_mask``: síntomas que ya tienen respuesta.
- ``positive_mask``: síntomas confirmados como presentes (siempre ⊆ known_mask).

Así se distingue "desconocido" de "ausente", algo imposible con un único vector
binario. El entorno conoce la avería real para simular las respuestas y calcular
la recompensa final, pero esa etiqueta nunca forma parte de la observación.

Este módulo sustituye, para la ETAPA 4, al diseño de 15 pruebas diagnósticas de
la ETAPA 2. El módulo ``state_encoder.py`` se conserva intacto por razones de
trazabilidad; no se usa en el entrenamiento de este agente.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ..data.catalogs import EXPECTED_CLASS_COUNT, EXPECTED_FEATURE_COUNT


SYMPTOM_ACTION_COUNT = EXPECTED_FEATURE_COUNT
DIAGNOSIS_ACTION_COUNT = EXPECTED_CLASS_COUNT
ACTION_COUNT = SYMPTOM_ACTION_COUNT + DIAGNOSIS_ACTION_COUNT

QUESTION_KIND = "pregunta"
DIAGNOSIS_KIND = "diagnostico"

STATE_SPACE_SIZE = 1 << EXPECTED_FEATURE_COUNT


class EnvironmentError(ValueError):
    """El entorno, la observación o la acción no cumplen el contrato."""


@dataclass(frozen=True)
class RewardConfig:
    """Recompensas y límite de preguntas, centralizados y configurables."""

    question_cost: float = -0.2
    correct_diagnosis: float = 10.0
    incorrect_diagnosis: float = -10.0
    max_questions: int = 10

    def __post_init__(self) -> None:
        for name in ("question_cost", "correct_diagnosis", "incorrect_diagnosis"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise EnvironmentError(f"{name} debe ser finito")
        if self.question_cost >= 0:
            raise EnvironmentError("question_cost debe ser negativo para desincentivar preguntas")
        if self.correct_diagnosis <= 0:
            raise EnvironmentError("correct_diagnosis debe ser positivo")
        if self.incorrect_diagnosis >= 0:
            raise EnvironmentError("incorrect_diagnosis debe ser negativo")
        if isinstance(self.max_questions, bool) or not isinstance(self.max_questions, int):
            raise EnvironmentError("max_questions debe ser entero")
        if self.max_questions < 0:
            raise EnvironmentError("max_questions no puede ser negativo")

    def as_dict(self) -> dict[str, float | int]:
        return {
            "question_cost": float(self.question_cost),
            "correct_diagnosis": float(self.correct_diagnosis),
            "incorrect_diagnosis": float(self.incorrect_diagnosis),
            "max_questions": int(self.max_questions),
        }


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configuración del entorno: recompensas y comunicación inicial."""

    rewards: RewardConfig = field(default_factory=RewardConfig)
    initial_reveal_fraction: float = 0.5

    def __post_init__(self) -> None:
        fraction = float(self.initial_reveal_fraction)
        if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            raise EnvironmentError("initial_reveal_fraction debe estar en (0, 1]")

    def as_dict(self) -> dict[str, object]:
        return {
            "rewards": self.rewards.as_dict(),
            "initial_reveal_fraction": float(self.initial_reveal_fraction),
            "question_actions": SYMPTOM_ACTION_COUNT,
            "diagnosis_actions": DIAGNOSIS_ACTION_COUNT,
            "total_actions": ACTION_COUNT,
            "state_representation": "known_mask + positive_mask (30 bits cada una)",
            "simulation": "dataset sintético; respuestas exactas a preguntas sobre síntomas",
        }


@dataclass(frozen=True)
class Observation:
    """Información que recibe el agente: dos máscaras, sin etiqueta real."""

    known_mask: int
    positive_mask: int

    def __post_init__(self) -> None:
        for name, value in (("known_mask", self.known_mask), ("positive_mask", self.positive_mask)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise EnvironmentError(f"{name} debe ser entero; recibido={value!r}")
        known = int(self.known_mask)
        positive = int(self.positive_mask)
        if not 0 <= known < STATE_SPACE_SIZE:
            raise EnvironmentError(f"known_mask fuera de rango: {known}")
        if not 0 <= positive < STATE_SPACE_SIZE:
            raise EnvironmentError(f"positive_mask fuera de rango: {positive}")
        if positive & ~known:
            raise EnvironmentError("positive_mask debe ser subconjunto de known_mask")
        object.__setattr__(self, "known_mask", known)
        object.__setattr__(self, "positive_mask", positive)

    @property
    def key(self) -> tuple[int, int]:
        """Clave tabular: exclusivamente las dos máscaras."""

        return (self.known_mask, self.positive_mask)

    @property
    def known_count(self) -> int:
        return int(self.known_mask).bit_count()

    @property
    def positive_count(self) -> int:
        return int(self.positive_mask).bit_count()

    def as_dict(self) -> dict[str, object]:
        return {
            "known_mask": self.known_mask,
            "positive_mask": self.positive_mask,
            "known_count": self.known_count,
            "positive_count": self.positive_count,
        }


@dataclass(frozen=True)
class StepResult:
    """Transición devuelta al agente; no incluye la avería verdadera."""

    observation: Observation
    reward: float
    done: bool
    action_kind: str
    symptom_index: int | None = None
    diagnosis_index: int | None = None
    reached_question_limit: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "observation": self.observation.as_dict(),
            "reward": float(self.reward),
            "done": bool(self.done),
            "action_kind": self.action_kind,
            "symptom_index": self.symptom_index,
            "diagnosis_index": self.diagnosis_index,
            "reached_question_limit": bool(self.reached_question_limit),
        }


@dataclass(frozen=True)
class EpisodeOutcome:
    """Resultado reservado al entrenador/evaluador, nunca al agente."""

    case_index: int
    case_id: str
    true_class_index: int
    predicted_class_index: int
    correct: bool
    questions_asked: int
    total_reward: float
    reached_question_limit: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "case_index": int(self.case_index),
            "case_id": self.case_id,
            "true_class_index": int(self.true_class_index),
            "predicted_class_index": int(self.predicted_class_index),
            "correct": bool(self.correct),
            "questions_asked": int(self.questions_asked),
            "total_reward": float(self.total_reward),
            "reached_question_limit": bool(self.reached_question_limit),
        }


class DiagnosticEnvironment:
    """Simula la interacción con un cliente a partir de un registro sintético."""

    def __init__(
        self,
        symptom_matrix: pd.DataFrame | np.ndarray,
        class_indices: Sequence[int] | np.ndarray | pd.Series,
        *,
        class_names: Sequence[str],
        feature_names: Sequence[str],
        case_ids: Sequence[str] | None = None,
        symptom_questions: Sequence[str] | None = None,
        config: EnvironmentConfig | None = None,
    ) -> None:
        matrix = symptom_matrix.to_numpy() if isinstance(symptom_matrix, pd.DataFrame) else np.asarray(symptom_matrix)
        if matrix.ndim != 2 or matrix.shape[1] != EXPECTED_FEATURE_COUNT:
            raise EnvironmentError(
                f"La matriz debe tener forma (n_casos, {EXPECTED_FEATURE_COUNT}); "
                f"recibida={matrix.shape}"
            )
        if len(matrix) == 0:
            raise EnvironmentError("El entorno necesita al menos un caso")
        try:
            numeric_matrix = matrix.astype(int)
        except (TypeError, ValueError) as exc:
            raise EnvironmentError("Los síntomas deben ser binarios enteros") from exc
        if not np.array_equal(numeric_matrix, matrix) or not set(np.unique(numeric_matrix)).issubset({0, 1}):
            raise EnvironmentError("Los síntomas deben contener solo 0 y 1")

        labels = np.asarray(class_indices)
        if labels.ndim != 1 or len(labels) != len(matrix):
            raise EnvironmentError("class_indices debe tener una etiqueta por caso")
        if not np.issubdtype(labels.dtype, np.integer):
            raise EnvironmentError("class_indices debe ser entero")
        if not np.all((labels >= 0) & (labels < DIAGNOSIS_ACTION_COUNT)):
            raise EnvironmentError("class_indices fuera del rango de clases")

        features = tuple(str(name) for name in feature_names)
        classes = tuple(str(name) for name in class_names)
        if len(features) != EXPECTED_FEATURE_COUNT or len(set(features)) != len(features):
            raise EnvironmentError("feature_names debe contener 30 nombres únicos")
        if len(classes) != DIAGNOSIS_ACTION_COUNT or len(set(classes)) != len(classes):
            raise EnvironmentError("class_names debe contener 15 nombres únicos")
        if set(np.unique(labels)) != set(range(len(classes))):
            raise EnvironmentError("Cada clase debe aparecer al menos una vez en el entorno")

        ids = (
            tuple(str(value) for value in case_ids)
            if case_ids is not None
            else tuple(str(index) for index in range(len(matrix)))
        )
        if len(ids) != len(matrix):
            raise EnvironmentError("case_ids debe tener una entrada por caso")

        if symptom_questions is None:
            questions = tuple(f"¿Presenta actualmente este síntoma: {name}?" for name in features)
        else:
            questions = tuple(str(text) for text in symptom_questions)
        if len(questions) != EXPECTED_FEATURE_COUNT:
            raise EnvironmentError("symptom_questions debe contener 30 textos")

        self._symptom_matrix = numeric_matrix.copy()
        self._class_indices = labels.astype(int).copy()
        self.feature_names = features
        self.class_names = classes
        self.case_ids = ids
        self.symptom_questions = questions
        self.config = config or EnvironmentConfig()

        self._case_index: int | None = None
        self._true_class_index: int | None = None
        self._known_mask = 0
        self._positive_mask = 0
        self._questions_asked = 0
        self._done = False
        self._total_reward = 0.0
        self._outcome: EpisodeOutcome | None = None

    @property
    def n_cases(self) -> int:
        return int(len(self._symptom_matrix))

    @property
    def symptom_matrix(self) -> np.ndarray:
        """Copia de solo lectura: el agente nunca recibe este objeto."""

        view = self._symptom_matrix.view()
        view.setflags(write=False)
        return view

    @property
    def questions_asked(self) -> int:
        return self._questions_asked

    @property
    def done(self) -> bool:
        return self._done

    @property
    def current_observation(self) -> Observation:
        return Observation(self._known_mask, self._positive_mask)

    @property
    def outcome(self) -> EpisodeOutcome:
        """Solo para entrenamiento/evaluación; contiene la etiqueta real."""

        if self._outcome is None:
            raise EnvironmentError("El episodio aún no ha terminado")
        return self._outcome

    def reset(self, case_index: int, rng: np.random.Generator) -> Observation:
        """Inicia un episodio revelando solo algunos síntomas presentes."""

        if isinstance(case_index, bool) or not isinstance(case_index, (int, np.integer)):
            raise EnvironmentError("case_index debe ser entero")
        case_index = int(case_index)
        if not 0 <= case_index < self.n_cases:
            raise EnvironmentError(f"case_index fuera de rango: {case_index}")
        if not isinstance(rng, np.random.Generator):
            raise EnvironmentError("rng debe ser numpy.random.Generator")

        symptoms = self._symptom_matrix[case_index]
        positive_indices = np.flatnonzero(symptoms)
        if positive_indices.size == 0:
            chosen: np.ndarray = np.asarray([], dtype=int)
        else:
            n_revealed = int(ceil(positive_indices.size * self.config.initial_reveal_fraction))
            n_revealed = min(max(1, n_revealed), int(positive_indices.size))
            chosen = np.sort(
                rng.choice(positive_indices, size=n_revealed, replace=False)
            )

        self._case_index = case_index
        self._true_class_index = int(self._class_indices[case_index])
        self._known_mask = sum(1 << int(index) for index in chosen)
        self._positive_mask = self._known_mask
        self._questions_asked = 0
        self._total_reward = 0.0
        self._done = False
        self._outcome = None
        return self.current_observation

    def allowed_actions(self, observation: Observation | None = None) -> tuple[int, ...]:
        """Preguntas no respondidas + 15 diagnósticos; respeta el límite."""

        if self._case_index is None:
            raise EnvironmentError("Debe llamar a reset() antes de pedir acciones")
        observed = observation or self.current_observation
        if observed != self.current_observation:
            raise EnvironmentError("La observación no corresponde al episodio actual")

        if self._questions_asked >= self.config.rewards.max_questions:
            return tuple(range(SYMPTOM_ACTION_COUNT, ACTION_COUNT))

        pending = tuple(
            index
            for index in range(SYMPTOM_ACTION_COUNT)
            if not observed.known_mask & (1 << index)
        )
        return pending + tuple(range(SYMPTOM_ACTION_COUNT, ACTION_COUNT))

    def step(self, action: int) -> StepResult:
        """Ejecuta una pregunta o un diagnóstico final."""

        if self._case_index is None:
            raise EnvironmentError("Debe llamar a reset() antes de step()")
        if self._done:
            raise EnvironmentError("El episodio ya terminó")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise EnvironmentError(f"La acción debe ser entero; recibida={action!r}")
        action = int(action)
        if action not in self.allowed_actions():
            raise EnvironmentError(f"Acción no permitida: {action}")

        if action < SYMPTOM_ACTION_COUNT:
            symptom_index = action
            value = int(self._symptom_matrix[self._case_index, symptom_index])
            self._known_mask |= 1 << symptom_index
            if value == 1:
                self._positive_mask |= 1 << symptom_index
            self._questions_asked += 1
            self._total_reward += float(self.config.rewards.question_cost)
            reached_limit = self._questions_asked >= self.config.rewards.max_questions
            return StepResult(
                observation=self.current_observation,
                reward=float(self.config.rewards.question_cost),
                done=False,
                action_kind=QUESTION_KIND,
                symptom_index=symptom_index,
                reached_question_limit=reached_limit,
            )

        diagnosis_index = action - SYMPTOM_ACTION_COUNT
        correct = diagnosis_index == self._true_class_index
        reward = float(
            self.config.rewards.correct_diagnosis
            if correct
            else self.config.rewards.incorrect_diagnosis
        )
        self._total_reward += reward
        self._done = True
        self._outcome = EpisodeOutcome(
            case_index=int(self._case_index),
            case_id=self.case_ids[int(self._case_index)],
            true_class_index=int(self._true_class_index),
            predicted_class_index=diagnosis_index,
            correct=bool(correct),
            questions_asked=int(self._questions_asked),
            total_reward=float(self._total_reward),
            reached_question_limit=bool(
                self._questions_asked >= self.config.rewards.max_questions
            ),
        )
        return StepResult(
            observation=self.current_observation,
            reward=reward,
            done=True,
            action_kind=DIAGNOSIS_KIND,
            diagnosis_index=diagnosis_index,
            reached_question_limit=self._outcome.reached_question_limit,
        )

    def question_text(self, symptom_index: int) -> str:
        """Texto cliente de una pregunta; no exige mediciones ni desmontajes."""

        if not 0 <= symptom_index < SYMPTOM_ACTION_COUNT:
            raise EnvironmentError(f"Índice de síntoma fuera de rango: {symptom_index}")
        return self.symptom_questions[symptom_index]

    def summary(self) -> dict[str, object]:
        return {
            "cases": self.n_cases,
            "features": list(self.feature_names),
            "classes": list(self.class_names),
            "config": self.config.as_dict(),
            "state": "known_mask + positive_mask",
            "actions": {
                "questions": SYMPTOM_ACTION_COUNT,
                "diagnoses": DIAGNOSIS_ACTION_COUNT,
                "total": ACTION_COUNT,
            },
            "note": "Entorno sintético; la etiqueta real nunca se incluye en la observación.",
        }


def build_question_texts(
    symptoms: pd.DataFrame,
    feature_names: Iterable[str],
) -> tuple[str, ...]:
    """Construye preguntas en español a partir del catálogo, sin inventar síntomas."""

    required = {"variable", "symptom_es"}
    if not required.issubset(symptoms.columns):
        raise EnvironmentError(f"El catálogo de síntomas necesita {sorted(required)}")
    mapping = {
        str(row.variable): str(row.symptom_es)
        for row in symptoms.itertuples(index=False)
    }
    texts: list[str] = []
    for name in feature_names:
        if name not in mapping:
            raise EnvironmentError(f"No hay texto en el catálogo para {name!r}")
        texts.append(f"¿Presenta actualmente este síntoma: {mapping[name]}?")
    return tuple(texts)
