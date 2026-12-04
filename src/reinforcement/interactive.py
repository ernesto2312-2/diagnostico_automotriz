"""Entorno interactivo de preguntas para usar el agente ya entrenado.

ETAPA 6. Este módulo es la contraparte de inferencia de
:mod:`src.reinforcement.environment`:

- El entorno de la ETAPA 4 obtiene las respuestas de un registro sintético y
  conoce la avería verdadera para calcular la recompensa.
- Este entorno **no conoce ninguna etiqueta**: las respuestas las introduce el
  usuario en la interfaz. Solo gestiona máscaras, preguntas permitidas y el
  límite de preguntas.

No contiene aprendizaje, no actualiza la tabla Q y no lee el dataset. Reutiliza
las mismas máscaras, acciones, clases de resultado y constantes que el entorno
de entrenamiento para que la política cargada pueda aplicarse sin adaptaciones.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .environment import (
    ACTION_COUNT,
    DIAGNOSIS_ACTION_COUNT,
    DIAGNOSIS_KIND,
    EnvironmentConfig,
    EnvironmentError,
    Observation,
    QUESTION_KIND,
    StepResult,
    SYMPTOM_ACTION_COUNT,
)


class InteractiveDiagnosticEnvironment:
    """Estado de una entrevista con el cliente, sin etiqueta verdadera."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        class_names: Sequence[str],
        symptom_questions: Sequence[str],
        config: EnvironmentConfig | None = None,
    ) -> None:
        features = tuple(str(name) for name in feature_names)
        classes = tuple(str(name) for name in class_names)
        questions = tuple(str(text) for text in symptom_questions)

        if len(features) != SYMPTOM_ACTION_COUNT or len(set(features)) != len(features):
            raise EnvironmentError(
                f"feature_names debe contener {SYMPTOM_ACTION_COUNT} nombres únicos"
            )
        if len(classes) != DIAGNOSIS_ACTION_COUNT or len(set(classes)) != len(classes):
            raise EnvironmentError(
                f"class_names debe contener {DIAGNOSIS_ACTION_COUNT} nombres únicos"
            )
        if len(questions) != SYMPTOM_ACTION_COUNT:
            raise EnvironmentError(
                f"symptom_questions debe contener {SYMPTOM_ACTION_COUNT} textos"
            )

        self.feature_names = features
        self.class_names = classes
        self.symptom_questions = questions
        self.config = config or EnvironmentConfig()

        self._answers: dict[int, bool] = {}
        self._known_mask = 0
        self._positive_mask = 0
        self._questions_asked = 0
        self._done = False
        self._predicted_class_index: int | None = None

    @property
    def current_observation(self) -> Observation:
        """Observación tabular: dos máscaras, sin etiqueta ni identificador."""

        return Observation(self._known_mask, self._positive_mask)

    @property
    def questions_asked(self) -> int:
        return int(self._questions_asked)

    @property
    def done(self) -> bool:
        return bool(self._done)

    @property
    def answers(self) -> Mapping[int, bool]:
        """Copia de las respuestas aportadas por el usuario."""

        return dict(self._answers)

    @property
    def predicted_class_index(self) -> int:
        if self._predicted_class_index is None:
            raise EnvironmentError("La entrevista aún no ha terminado")
        return int(self._predicted_class_index)

    def reset(self) -> Observation:
        """Inicia una entrevista sin información previa sobre los síntomas."""

        self._answers = {}
        self._known_mask = 0
        self._positive_mask = 0
        self._questions_asked = 0
        self._done = False
        self._predicted_class_index = None
        return self.current_observation

    def allowed_actions(self, observation: Observation | None = None) -> tuple[int, ...]:
        """Preguntas todavía no respondidas más las 15 acciones de diagnóstico."""

        observed = observation or self.current_observation
        if observed != self.current_observation:
            raise EnvironmentError("La observación no corresponde a la entrevista actual")

        if self._questions_asked >= self.config.rewards.max_questions:
            return tuple(range(SYMPTOM_ACTION_COUNT, ACTION_COUNT))

        pending = tuple(
            index
            for index in range(SYMPTOM_ACTION_COUNT)
            if not observed.known_mask & (1 << index)
        )
        return pending + tuple(range(SYMPTOM_ACTION_COUNT, ACTION_COUNT))

    def answer_question(self, symptom_index: int, positive: bool) -> None:
        """Registra la respuesta real del usuario para un síntoma."""

        if isinstance(symptom_index, bool) or not isinstance(symptom_index, (int, np.integer)):
            raise EnvironmentError("symptom_index debe ser entero")
        symptom_index = int(symptom_index)
        if not 0 <= symptom_index < SYMPTOM_ACTION_COUNT:
            raise EnvironmentError(f"symptom_index fuera de rango: {symptom_index}")
        if not isinstance(positive, (bool, np.bool_)):
            raise EnvironmentError("positive debe ser booleano")
        if symptom_index in self._answers:
            raise EnvironmentError("Ese síntoma ya tiene una respuesta registrada")

        value = bool(positive)
        self._answers[symptom_index] = value
        self._known_mask |= 1 << symptom_index
        if value:
            self._positive_mask |= 1 << symptom_index

    def step(self, action: int, *, positive: bool | None = None) -> StepResult:
        """Aplica una pregunta respondida por el usuario o un diagnóstico final."""

        if self._done:
            raise EnvironmentError("La entrevista ya terminó")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise EnvironmentError(f"La acción debe ser entero; recibida={action!r}")
        action = int(action)
        if action not in self.allowed_actions():
            raise EnvironmentError(f"Acción no permitida: {action}")

        if action < SYMPTOM_ACTION_COUNT:
            if positive is None:
                raise EnvironmentError("Se requiere la respuesta del usuario para una pregunta")
            self.answer_question(action, positive)
            self._questions_asked += 1
            reached_limit = self._questions_asked >= self.config.rewards.max_questions
            return StepResult(
                observation=self.current_observation,
                reward=float(self.config.rewards.question_cost),
                done=False,
                action_kind=QUESTION_KIND,
                symptom_index=action,
                reached_question_limit=reached_limit,
            )

        diagnosis_index = action - SYMPTOM_ACTION_COUNT
        self._predicted_class_index = diagnosis_index
        self._done = True
        # No hay etiqueta verdadera en esta modalidad: la recompensa no se usa.
        return StepResult(
            observation=self.current_observation,
            reward=0.0,
            done=True,
            action_kind=DIAGNOSIS_KIND,
            diagnosis_index=diagnosis_index,
            reached_question_limit=self._questions_asked >= self.config.rewards.max_questions,
        )

    def question_text(self, symptom_index: int) -> str:
        """Texto del catálogo para la pregunta siguiente."""

        if isinstance(symptom_index, bool) or not isinstance(symptom_index, (int, np.integer)):
            raise EnvironmentError("symptom_index debe ser entero")
        symptom_index = int(symptom_index)
        if not 0 <= symptom_index < SYMPTOM_ACTION_COUNT:
            raise EnvironmentError(f"Índice de síntoma fuera de rango: {symptom_index}")
        return self.symptom_questions[symptom_index]

    def answered_summary(self, symptom_labels: Mapping[str, str]) -> list[dict[str, object]]:
        """Resumen legible de las respuestas, ordenado por el orden canónico."""

        rows: list[dict[str, object]] = []
        for index in sorted(self._answers):
            variable = self.feature_names[index]
            rows.append(
                {
                    "variable": variable,
                    "symptom": symptom_labels.get(variable, variable),
                    "present": bool(self._answers[index]),
                }
            )
        return rows

    @staticmethod
    def is_question(action: int) -> bool:
        return 0 <= int(action) < SYMPTOM_ACTION_COUNT

    @staticmethod
    def is_diagnosis(action: int) -> bool:
        return SYMPTOM_ACTION_COUNT <= int(action) < ACTION_COUNT
