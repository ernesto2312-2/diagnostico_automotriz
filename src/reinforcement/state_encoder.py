"""Representación compacta del estado para Q-Learning.

Decisión metodológica de la ETAPA 2
------------------------------------
No se usa la agrupación en cinco sistemas. El estado conserva los 30 síntomas
mediante una máscara binaria de 30 bits (un entero entre 0 y 2^30 - 1). El
historial de pruebas se guarda como una tupla canónica de pares
``(id_prueba, resultado)``, ordenada por id y sin pruebas repetidas.

La tabla Q será un diccionario disperso cuya clave es
``(symptom_code, canonical_test_history)``. No se reserva memoria para los
4,39 billones de combinaciones teóricas: solo se almacenan los estados
visitados durante el entrenamiento.

Este módulo no entrena, no explora y no actualiza valores Q. Solo define y
valida la representación del estado para que la ETAPA 4 la reutilice.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Iterable, Sequence

from ..data.catalogs import EXPECTED_FEATURE_COUNT
from ..data.preprocessing import (
    binary_state_space_size,
    decode_binary_vector,
    encode_binary_vector,
)


SYMPTOM_COUNT = EXPECTED_FEATURE_COUNT
SYMPTOM_STATE_SPACE_SIZE = binary_state_space_size(SYMPTOM_COUNT)

N_DIAGNOSTIC_TESTS = 15
N_DIAGNOSIS_ACTIONS = 15
N_ACTIONS = N_DIAGNOSTIC_TESTS + N_DIAGNOSIS_ACTIONS
MAX_TESTS_PER_EPISODE = 3

TEST_RESULT_NEGATIVE = 0
TEST_RESULT_POSITIVE = 1
VALID_TEST_RESULTS = (TEST_RESULT_NEGATIVE, TEST_RESULT_POSITIVE)

TestObservation = tuple[int, int]


class StateEncodingError(ValueError):
    """El estado no cumple el contrato de representación."""


def canonical_test_history(
    history: Iterable[Sequence[int]] | None = None,
) -> tuple[TestObservation, ...]:
    """Valida y ordena el historial de pruebas.

    Reglas:
    - Cada prueba se identifica con un entero entre 0 y 14.
    - El resultado es 0 (negativo) o 1 (positivo).
    - No se puede repetir una prueba.
    - Como máximo se permiten tres pruebas por episodio.

    El orden de realización no forma parte del estado: dos historias con las
    mismas pruebas y resultados producen la misma clave. Esto evita duplicar
    estados equivalentes por permutación.
    """

    if history is None:
        return ()

    observations: list[TestObservation] = []
    for raw_observation in history:
        if len(raw_observation) != 2:
            raise StateEncodingError(
                f"Cada observación debe ser (id_prueba, resultado); recibido={raw_observation!r}"
            )
        test_id, result = raw_observation
        if isinstance(test_id, bool) or not isinstance(test_id, (int,)):
            raise StateEncodingError(f"El id de prueba debe ser entero; recibido={test_id!r}")
        if isinstance(result, bool) or not isinstance(result, (int,)):
            raise StateEncodingError(f"El resultado debe ser 0 o 1; recibido={result!r}")
        if not 0 <= test_id < N_DIAGNOSTIC_TESTS:
            raise StateEncodingError(
                f"El id de prueba debe estar en [0, {N_DIAGNOSTIC_TESTS}); recibido={test_id}"
            )
        if result not in VALID_TEST_RESULTS:
            raise StateEncodingError(f"El resultado debe ser 0 o 1; recibido={result}")
        observations.append((int(test_id), int(result)))

    if len(observations) > MAX_TESTS_PER_EPISODE:
        raise StateEncodingError(
            f"Se permiten como máximo {MAX_TESTS_PER_EPISODE} pruebas; "
            f"recibidas={len(observations)}"
        )

    test_ids = [test_id for test_id, _ in observations]
    if len(test_ids) != len(set(test_ids)):
        repeated = sorted({test_id for test_id in test_ids if test_ids.count(test_id) > 1})
        raise StateEncodingError(f"No se puede repetir una prueba: {repeated}")

    return tuple(sorted(observations, key=lambda item: item[0]))


@dataclass(frozen=True)
class DiagnosticState:
    """Estado tabular: máscara de síntomas + historial canónico de pruebas."""

    symptom_code: int
    test_history: tuple[TestObservation, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.symptom_code, bool) or not isinstance(
            self.symptom_code, (int,)
        ):
            raise StateEncodingError(
                f"symptom_code debe ser entero; recibido={self.symptom_code!r}"
            )
        if not 0 <= int(self.symptom_code) < SYMPTOM_STATE_SPACE_SIZE:
            raise StateEncodingError(
                f"symptom_code fuera de rango: {self.symptom_code}"
            )
        object.__setattr__(self, "symptom_code", int(self.symptom_code))
        object.__setattr__(
            self, "test_history", canonical_test_history(self.test_history)
        )

    @property
    def key(self) -> tuple[int, tuple[TestObservation, ...]]:
        """Clave hashable para la tabla Q dispersa."""

        return (self.symptom_code, self.test_history)

    @property
    def symptoms(self) -> tuple[int, ...]:
        return decode_binary_vector(self.symptom_code)

    def as_dict(self) -> dict[str, object]:
        return {
            "symptom_code": self.symptom_code,
            "symptom_bits": list(self.symptoms),
            "test_history": [list(item) for item in self.test_history],
            "key": repr(self.key),
        }


def make_state(
    symptom_values: Sequence[int],
    test_history: Iterable[Sequence[int]] | None = None,
) -> DiagnosticState:
    """Construye un estado validado a partir de 30 valores binarios."""

    return DiagnosticState(
        symptom_code=encode_binary_vector(symptom_values),
        test_history=canonical_test_history(test_history),
    )


def canonical_history_count() -> int:
    """Número de historias canónicas con hasta tres pruebas de 15 posibles."""

    return sum(
        comb(N_DIAGNOSTIC_TESTS, test_count) * (2**test_count)
        for test_count in range(MAX_TESTS_PER_EPISODE + 1)
    )


def state_space_summary() -> dict[str, object]:
    """Resumen de dimensión y consecuencias para la tabla Q dispersa."""

    histories = canonical_history_count()
    theoretical_keys = SYMPTOM_STATE_SPACE_SIZE * histories
    return {
        "symptom_count": SYMPTOM_COUNT,
        "symptom_states": SYMPTOM_STATE_SPACE_SIZE,
        "diagnostic_tests": N_DIAGNOSTIC_TESTS,
        "diagnosis_actions": N_DIAGNOSIS_ACTIONS,
        "actions": N_ACTIONS,
        "max_tests": MAX_TESTS_PER_EPISODE,
        "canonical_test_histories": histories,
        "theoretical_state_keys": theoretical_keys,
        "representation": "mascara_binaria_30_bits + historial_canonico_de_pruebas",
        "q_table": "diccionario_disperso",
        "notes": [
            "2^30 = 1.073.741.824 estados de síntomas posibles.",
            "Con hasta 3 pruebas canónicas de 15 posibles hay 4.091 historias.",
            "El límite superior teórico es 4.392.677.801.984 claves de estado.",
            "La tabla Q solo almacena estados visitados; nunca se asigna una matriz densa.",
            "Conservar los 30 síntomas evita la pérdida de información de la agrupación en 5 sistemas, "
            "pero aumenta mucho la dispersión y reduce la generalización entre estados no vistos.",
        ],
    }
