"""Agente Q-Learning tabular con tabla Q dispersa.

La clave de la tabla es ``(known_mask, positive_mask)``. Solo se almacenan
estados visitados. La política es ε-greedy en entrenamiento y greedy en
evaluación; en ambos casos los empates se resuelven de forma uniforme con un
generador reproducible.

La etiqueta verdadera no interviene aquí: el algoritmo recibe observaciones,
acciones permitidas y recompensas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..data.catalogs import EXPECTED_CLASS_COUNT, EXPECTED_FEATURE_COUNT
from ..evaluation.metrics import save_json
from .environment import ACTION_COUNT, Observation


class QLearningError(ValueError):
    """La configuración o el estado del agente no son válidos."""


Q_TABLE_FILENAME = "agent.json"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class QLearningConfig:
    """Hiperparámetros fijados para la ETAPA 4."""

    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon_initial: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9995
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0.0 < float(self.learning_rate) <= 1.0:
            raise QLearningError("learning_rate debe estar en (0, 1]")
        if not 0.0 <= float(self.discount_factor) < 1.0:
            raise QLearningError("discount_factor debe estar en [0, 1)")
        if not 0.0 <= float(self.epsilon_initial) <= 1.0:
            raise QLearningError("epsilon_initial debe estar en [0, 1]")
        if not 0.0 <= float(self.epsilon_min) <= 1.0:
            raise QLearningError("epsilon_min debe estar en [0, 1]")
        if float(self.epsilon_min) > float(self.epsilon_initial):
            raise QLearningError("epsilon_min no puede superar epsilon_initial")
        if not 0.0 < float(self.epsilon_decay) <= 1.0:
            raise QLearningError("epsilon_decay debe estar en (0, 1]")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise QLearningError("seed debe ser entero")

    def as_dict(self) -> dict[str, float | int]:
        return {
            "learning_rate": float(self.learning_rate),
            "discount_factor": float(self.discount_factor),
            "epsilon_initial": float(self.epsilon_initial),
            "epsilon_min": float(self.epsilon_min),
            "epsilon_decay": float(self.epsilon_decay),
            "seed": int(self.seed),
        }


StateKey = tuple[int, int]


class QLearningAgent:
    """Tabla Q dispersa y política ε-greedy."""

    def __init__(
        self,
        config: QLearningConfig | None = None,
        *,
        feature_names: Sequence[str] | None = None,
        class_names: Sequence[str] | None = None,
        q_table: Mapping[StateKey, Mapping[int, float]] | None = None,
        epsilon: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config or QLearningConfig()
        self.feature_names = (
            tuple(str(name) for name in feature_names) if feature_names is not None else None
        )
        self.class_names = (
            tuple(str(name) for name in class_names) if class_names is not None else None
        )
        if self.feature_names is not None and len(self.feature_names) != EXPECTED_FEATURE_COUNT:
            raise QLearningError("feature_names debe contener 30 nombres")
        if self.class_names is not None and len(self.class_names) != EXPECTED_CLASS_COUNT:
            raise QLearningError("class_names debe contener 15 nombres")
        self.rng = rng if rng is not None else np.random.default_rng(self.config.seed)
        if not isinstance(self.rng, np.random.Generator):
            raise QLearningError("rng debe ser numpy.random.Generator")
        initial_epsilon = float(
            self.config.epsilon_initial if epsilon is None else epsilon
        )
        if not 0.0 <= initial_epsilon <= 1.0:
            raise QLearningError("epsilon debe estar en [0, 1]")
        self.epsilon = initial_epsilon
        self.q_table: dict[StateKey, dict[int, float]] = {}
        if q_table is not None:
            for key, values in q_table.items():
                self._validate_key(key)
                cleaned: dict[int, float] = {}
                for action, value in values.items():
                    self._validate_action(action)
                    cleaned[int(action)] = float(value)
                self.q_table[tuple(key)] = cleaned

    @staticmethod
    def _validate_key(key: StateKey) -> None:
        if not isinstance(key, tuple) or len(key) != 2:
            raise QLearningError("La clave del estado debe ser (known_mask, positive_mask)")
        known, positive = key
        if isinstance(known, bool) or isinstance(positive, bool):
            raise QLearningError("Las máscaras deben ser enteros")
        if not isinstance(known, (int, np.integer)) or not isinstance(positive, (int, np.integer)):
            raise QLearningError("Las máscaras deben ser enteros")
        known, positive = int(known), int(positive)
        if known < 0 or positive < 0 or positive & ~known:
            raise QLearningError("positive_mask debe ser subconjunto de known_mask")

    @staticmethod
    def _validate_action(action: int) -> None:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise QLearningError("La acción debe ser entera")
        if not 0 <= int(action) < ACTION_COUNT:
            raise QLearningError(f"Acción fuera de rango: {action}")

    @staticmethod
    def _validate_allowed(allowed_actions: Iterable[int]) -> tuple[int, ...]:
        allowed = tuple(int(action) for action in allowed_actions)
        if not allowed:
            raise QLearningError("No hay acciones permitidas")
        if len(allowed) != len(set(allowed)):
            raise QLearningError("Hay acciones repetidas en allowed_actions")
        for action in allowed:
            QLearningAgent._validate_action(action)
        return allowed

    @property
    def state_count(self) -> int:
        return len(self.q_table)

    @property
    def action_count(self) -> int:
        return sum(len(values) for values in self.q_table.values())

    def state_key(self, observation: Observation) -> StateKey:
        """Convierte la observación en clave tabular; ignora cualquier otra información."""

        if not isinstance(observation, Observation):
            raise QLearningError("state_key espera una Observation")
        return observation.key

    def q_values(self, key: StateKey, allowed_actions: Iterable[int]) -> dict[int, float]:
        """Devuelve Q(s,a) para acciones permitidas; estados no vistos valen 0."""

        self._validate_key(key)
        allowed = self._validate_allowed(allowed_actions)
        stored = self.q_table.get(tuple(key), {})
        return {action: float(stored.get(action, 0.0)) for action in allowed}

    def select_action(
        self,
        observation: Observation,
        allowed_actions: Iterable[int],
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float]:
        """Selecciona acción con ε-greedy (entrenamiento) o greedy (evaluación)."""

        allowed = self._validate_allowed(allowed_actions)
        generator = rng if rng is not None else self.rng
        if not isinstance(generator, np.random.Generator):
            raise QLearningError("rng debe ser numpy.random.Generator")
        values = self.q_values(self.state_key(observation), allowed)
        if training and generator.random() < self.epsilon:
            action = int(generator.choice(allowed))
            return action, values[action]

        best_value = max(values.values())
        best_actions = [action for action, value in values.items() if value == best_value]
        action = int(generator.choice(best_actions))
        return action, best_value

    def update(
        self,
        state: StateKey,
        action: int,
        reward: float,
        next_state: StateKey,
        next_allowed_actions: Iterable[int] | None,
        done: bool,
    ) -> float:
        """Aplica Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]."""

        self._validate_key(state)
        self._validate_key(next_state)
        self._validate_action(action)
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise QLearningError("La recompensa debe ser finita")
        future = 0.0
        if not done:
            if next_allowed_actions is None:
                raise QLearningError("Se requieren acciones permitidas en estados no terminales")
            future = max(self.q_values(next_state, next_allowed_actions).values(), default=0.0)
        values = self.q_table.setdefault(tuple(state), {})
        old_value = float(values.get(int(action), 0.0))
        target = reward_value + float(self.config.discount_factor) * future
        new_value = old_value + float(self.config.learning_rate) * (target - old_value)
        values[int(action)] = float(new_value)
        return float(new_value)

    def decay_epsilon(self) -> float:
        """Decaimiento multiplicativo con suelo epsilon_min."""

        self.epsilon = float(
            max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
        )
        return self.epsilon

    def to_dict(
        self,
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Serializa agente, configuración y contrato de características/clases."""

        q_entries = []
        for (known, positive), values in sorted(self.q_table.items()):
            q_entries.append(
                {
                    "known_mask": int(known),
                    "positive_mask": int(positive),
                    "values": {str(action): float(value) for action, value in sorted(values.items())},
                }
            )
        document: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "hyperparameters": self.config.as_dict(),
            "epsilon_final": float(self.epsilon),
            "feature_names": list(self.feature_names or []),
            "class_names": list(self.class_names or []),
            "state_key": ["known_mask", "positive_mask"],
            "action_space": {
                "questions": EXPECTED_FEATURE_COUNT,
                "diagnoses": EXPECTED_CLASS_COUNT,
                "total": ACTION_COUNT,
                "question_action_mapping": "acción i → preguntar por feature_names[i]",
                "diagnosis_action_mapping": (
                    f"acción {EXPECTED_FEATURE_COUNT} + i → class_names[i]"
                ),
            },
            "q_table": q_entries,
        }
        if metadata:
            document["metadata"] = dict(metadata)
        return document


def _decode_agent(document: Mapping[str, object]) -> QLearningAgent:
    if int(document.get("schema_version", -1)) != SCHEMA_VERSION:
        raise QLearningError("Versión de agente no compatible")
    hyper = document.get("hyperparameters")
    if not isinstance(hyper, Mapping):
        raise QLearningError("Falta la configuración de hiperparámetros")
    try:
        config = QLearningConfig(
            learning_rate=float(hyper["learning_rate"]),
            discount_factor=float(hyper["discount_factor"]),
            epsilon_initial=float(hyper["epsilon_initial"]),
            epsilon_min=float(hyper["epsilon_min"]),
            epsilon_decay=float(hyper["epsilon_decay"]),
            seed=int(hyper["seed"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise QLearningError("Hiperparámetros incompletos o inválidos") from exc

    features = document.get("feature_names", [])
    classes = document.get("class_names", [])
    if not isinstance(features, list) or not isinstance(classes, list):
        raise QLearningError("feature_names y class_names deben ser listas")
    if features and len(features) != EXPECTED_FEATURE_COUNT:
        raise QLearningError("El agente guardado no tiene 30 características")
    if classes and len(classes) != EXPECTED_CLASS_COUNT:
        raise QLearningError("El agente guardado no tiene 15 clases")

    q_table: dict[StateKey, dict[int, float]] = {}
    entries = document.get("q_table", [])
    if not isinstance(entries, list):
        raise QLearningError("q_table debe ser una lista de estados")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise QLearningError("Cada entrada de q_table debe ser un objeto")
        key = (int(entry["known_mask"]), int(entry["positive_mask"]))
        raw_values = entry.get("values", {})
        if not isinstance(raw_values, Mapping):
            raise QLearningError("Los valores Q deben ser un objeto")
        q_table[key] = {int(action): float(value) for action, value in raw_values.items()}

    agent = QLearningAgent(
        config,
        feature_names=tuple(features) if features else None,
        class_names=tuple(classes) if classes else None,
        q_table=q_table,
        epsilon=float(document.get("epsilon_final", config.epsilon_initial)),
        rng=np.random.default_rng(config.seed),
    )
    return agent


def save_agent(
    agent: QLearningAgent,
    path: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Guarda tabla Q, hiperparámetros y metadatos en un único JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = agent.to_dict(metadata=metadata)
    save_json(document, destination)
    return destination


def load_agent(path: str | Path) -> tuple[QLearningAgent, dict[str, object]]:
    """Carga el agente sin reentrenar y devuelve también sus metadatos."""

    source = Path(path)
    if not source.is_file():
        raise QLearningError(f"No existe el archivo de agente: {source}")
    try:
        with source.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise QLearningError(f"No se pudo leer el agente: {exc}") from exc
    if not isinstance(document, dict):
        raise QLearningError("El archivo de agente debe contener un objeto JSON")
    agent = _decode_agent(document)
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise QLearningError("Los metadatos deben ser un objeto")
    return agent, dict(metadata)
