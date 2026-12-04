"""Componentes de aprendizaje por reforzamiento.

La ETAPA 2 conservó ``state_encoder.py`` como representación histórica. La
ETAPA 4 usa el entorno de preguntas sobre síntomas definido en ``environment.py``
y la tabla Q dispersa de ``q_learning.py``.
"""

from .environment import (
    ACTION_COUNT,
    DIAGNOSIS_ACTION_COUNT,
    SYMPTOM_ACTION_COUNT,
    DiagnosticEnvironment,
    EnvironmentConfig,
    EpisodeOutcome,
    Observation,
    RewardConfig,
    StepResult,
    build_question_texts,
)
from .q_learning import (
    QLearningAgent,
    QLearningConfig,
    load_agent,
    save_agent,
)
from .state_encoder import (
    DiagnosticState,
    MAX_TESTS_PER_EPISODE,
    N_ACTIONS,
    N_DIAGNOSIS_ACTIONS,
    N_DIAGNOSTIC_TESTS,
    SYMPTOM_STATE_SPACE_SIZE,
    StateEncodingError,
    canonical_test_history,
    make_state,
    state_space_summary,
)
from .training import TrainingConfig, TrainingHistory, train_agent

__all__ = [
    "ACTION_COUNT",
    "DIAGNOSIS_ACTION_COUNT",
    "SYMPTOM_ACTION_COUNT",
    "DiagnosticEnvironment",
    "EnvironmentConfig",
    "EpisodeOutcome",
    "Observation",
    "RewardConfig",
    "StepResult",
    "build_question_texts",
    "QLearningAgent",
    "QLearningConfig",
    "load_agent",
    "save_agent",
    "DiagnosticState",
    "MAX_TESTS_PER_EPISODE",
    "N_ACTIONS",
    "N_DIAGNOSIS_ACTIONS",
    "N_DIAGNOSTIC_TESTS",
    "SYMPTOM_STATE_SPACE_SIZE",
    "StateEncodingError",
    "canonical_test_history",
    "make_state",
    "state_space_summary",
    "TrainingConfig",
    "TrainingHistory",
    "train_agent",
]
