"""Pruebas de la representación compacta del estado para Q-Learning."""

from __future__ import annotations

import pytest

from src.reinforcement.state_encoder import (
    DiagnosticState,
    MAX_TESTS_PER_EPISODE,
    N_ACTIONS,
    N_DIAGNOSIS_ACTIONS,
    N_DIAGNOSTIC_TESTS,
    SYMPTOM_STATE_SPACE_SIZE,
    StateEncodingError,
    canonical_history_count,
    canonical_test_history,
    make_state,
    state_space_summary,
)


def test_constants():
    assert SYMPTOM_STATE_SPACE_SIZE == 2**30
    assert N_DIAGNOSTIC_TESTS == 15
    assert N_DIAGNOSIS_ACTIONS == 15
    assert N_ACTIONS == 30
    assert MAX_TESTS_PER_EPISODE == 3


def test_state_space_summary():
    summary = state_space_summary()
    assert summary["symptom_states"] == 2**30
    assert summary["actions"] == 30
    assert summary["max_tests"] == 3
    assert summary["canonical_test_histories"] == 4091
    assert summary["theoretical_state_keys"] == 2**30 * 4091
    assert summary["q_table"] == "diccionario_disperso"


def test_canonical_history_count():
    assert canonical_history_count() == 4091


def test_encode_decode_state_roundtrip():
    values = [0] * 30
    values[0] = 1
    values[7] = 1
    state = make_state(values)
    assert state.symptom_code == 1 + (1 << 7)
    assert state.symptoms == tuple(values)
    assert state.test_history == ()
    assert state.key == (state.symptom_code, ())


def test_canonical_history_sorts_and_deduplicates():
    history = [(2, 1), (0, 0)]
    assert canonical_test_history(history) == ((0, 0), (2, 1))
    assert canonical_test_history([(2, 1), (0, 0)]) == canonical_test_history(
        [(0, 0), (2, 1)]
    )


def test_state_key_is_permutation_invariant():
    values = [0] * 30
    first = make_state(values, [(3, 1), (1, 0)])
    second = make_state(values, [(1, 0), (3, 1)])
    assert first.key == second.key


def test_reject_duplicate_test():
    with pytest.raises(StateEncodingError):
        canonical_test_history([(1, 0), (1, 1)])


def test_reject_more_than_three_tests():
    with pytest.raises(StateEncodingError):
        canonical_test_history([(0, 0), (1, 0), (2, 0), (3, 0)])


def test_reject_invalid_test_id():
    with pytest.raises(StateEncodingError):
        canonical_test_history([(15, 0)])
    with pytest.raises(StateEncodingError):
        canonical_test_history([(-1, 0)])


def test_reject_invalid_result():
    with pytest.raises(StateEncodingError):
        canonical_test_history([(0, 2)])


def test_reject_invalid_observation_shape():
    with pytest.raises(StateEncodingError):
        canonical_test_history([(1,)])


def test_reject_invalid_symptom_code():
    with pytest.raises(StateEncodingError):
        DiagnosticState(symptom_code=-1)
    with pytest.raises(StateEncodingError):
        DiagnosticState(symptom_code=2**30)


def test_state_as_dict():
    state = make_state([0] * 30, [(0, 1)])
    data = state.as_dict()
    assert data["symptom_code"] == 0
    assert data["test_history"] == [[0, 1]]
    assert len(data["symptom_bits"]) == 30
