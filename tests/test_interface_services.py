"""Pruebas de integración de la interfaz con los modelos guardados."""

from __future__ import annotations

import pytest

from src.interface.services.model_service import (
    METHODS,
    METHOD_Q_LEARNING,
    METHOD_RANDOM_FOREST,
    InterfaceServiceError,
    build_feature_frame,
    get_catalogs,
    get_q_agent,
    get_random_forest,
    predict_with_random_forest,
    start_q_interaction,
    symptom_labels,
    symptoms_by_system,
)
from src.interface.services.q_session import (
    q_table_snapshot,
    create_q_interaction_session,
)
from src.interface.services.session_service import (
    SessionKeys,
    SessionServiceError,
    current_method,
    diagnosis_id,
    get_mechanic_confirmation,
    get_q_session,
    get_result,
    initialize_session,
    record_mechanic_confirmation,
    reset_diagnosis,
    select_method,
    set_q_session,
    set_result,
    start_new_q_result,
    start_new_random_forest_result,
)


class AlwaysQuestionAgent:
    """Agente ficticio que solo pregunta hasta agotar el límite."""

    def select_action(self, observation, allowed, *, training=False, rng=None):
        return int(allowed[0]), 0.0


# --- Contrato de modelos y catálogos ---------------------------------------


def test_catalogs_and_models_share_the_same_contract():
    catalogs = get_catalogs()
    random_forest = get_random_forest()
    q_agent = get_q_agent()

    assert catalogs.feature_count == 30
    assert catalogs.class_count == 15
    assert tuple(random_forest.feature_names) == catalogs.feature_columns
    assert set(random_forest.class_names) == set(catalogs.class_names)
    assert tuple(q_agent.agent.feature_names) == catalogs.feature_columns
    assert set(q_agent.agent.class_names) == set(catalogs.class_names)


def test_catalog_helpers_cover_all_features_and_classes():
    catalogs = get_catalogs()
    labels = symptom_labels(catalogs)
    groups = symptoms_by_system(catalogs)

    assert list(labels) == list(catalogs.feature_columns)
    assert sum(len(items) for items in groups.values()) == 30
    assert all(label for label in labels.values())


# --- Vector de características ---------------------------------------------


def test_build_feature_frame_uses_canonical_order_and_binary_values():
    frame = build_feature_frame(["s15_b", "s01_a"])
    columns = list(frame.columns)

    assert columns == list(get_catalogs().feature_columns)
    assert frame.shape == (1, 30)
    assert frame.iloc[0]["s01_a"] == 1
    assert frame.iloc[0]["s15_b"] == 1
    assert int(frame.iloc[0].sum()) == 2
    assert set(frame.iloc[0].unique()) <= {0, 1}


@pytest.mark.parametrize("metadata", ["case_id", "split", "data_origin", "diagnosis"])
def test_build_feature_frame_rejects_metadata(metadata):
    with pytest.raises(InterfaceServiceError):
        build_feature_frame([metadata])


def test_build_feature_frame_rejects_unknown_and_duplicate_symptoms():
    with pytest.raises(InterfaceServiceError, match="no reconocidos"):
        build_feature_frame(["s01_a", "s99_z"])
    with pytest.raises(InterfaceServiceError, match="repetidos"):
        build_feature_frame(["s01_a", "s01_a"])


def test_build_feature_frame_accepts_empty_selection():
    frame = build_feature_frame([])
    assert int(frame.iloc[0].sum()) == 0


# --- Random Forest en la interfaz ------------------------------------------


def test_random_forest_prediction_is_single_valid_class_with_15_scores():
    prediction = predict_with_random_forest(["s01_a", "s01_b"])

    assert prediction.diagnosis in get_catalogs().class_names
    assert "s01_a" in prediction.symptoms_present
    assert len(prediction.probabilities) == 15
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert 0.0 <= prediction.top_probability <= 1.0


def test_random_forest_prediction_is_reproducible():
    first = predict_with_random_forest(["s02_a", "s05_a", "s09_a"])
    second = predict_with_random_forest(["s09_a", "s05_a", "s02_a"])

    assert first.diagnosis == second.diagnosis
    assert first.probabilities == pytest.approx(second.probabilities)


# --- Q-Learning interactivo -------------------------------------------------


def test_q_session_starts_with_a_pending_question_and_no_answers():
    session = start_q_interaction(seed=42)

    assert session.pending_question_index is not None
    assert session.pending_diagnosis_index is None
    assert not session.finished
    assert session.questions_asked == 0
    assert session.questions_asked <= session.max_questions
    assert session.environment.answers == {}


def test_q_session_positive_and_negative_answers_update_masks():
    session = start_q_interaction(seed=42)
    first = session.pending_question_index
    session.submit_answer(True)

    observation = session.environment.current_observation
    assert observation.known_mask & (1 << first)
    assert observation.positive_mask & (1 << first)
    assert session.environment.answers[first] is True

    next_question = session.pending_question_index
    if next_question is not None:
        session.submit_answer(False)
        assert session.environment.answers[next_question] is False
        assert not session.environment.current_observation.positive_mask & (1 << next_question)


def test_q_session_does_not_repeat_questions():
    session = start_q_interaction(seed=42)
    asked: list[int] = []
    while session.pending_question_index is not None and len(asked) < 5:
        index = session.pending_question_index
        assert index not in asked
        asked.append(index)
        session.submit_answer(True)


def test_q_session_terminates_with_one_valid_diagnosis_and_no_q_updates():
    session = start_q_interaction(seed=7)
    before = q_table_snapshot(session.agent)

    for _ in range(session.max_questions + 2):
        if session.finished:
            break
        if session.pending_question_index is not None:
            session.submit_answer(True)
        else:
            session.emit_diagnosis()

    assert session.finished
    assert session.diagnosis in get_catalogs().class_names
    assert session.predicted_class_index is not None
    assert session.environment.done
    assert q_table_snapshot(session.agent) == before


def test_q_session_respects_the_question_limit():
    session = start_q_interaction(seed=1)
    session.agent = AlwaysQuestionAgent()

    while session.pending_question_index is not None:
        session.submit_answer(False)

    assert session.questions_asked == session.max_questions
    assert session.pending_diagnosis_index is not None
    session.emit_diagnosis()
    assert session.finished


def test_q_session_never_receives_dataset_labels():
    catalogs = get_catalogs()
    loaded = get_q_agent()
    questions = tuple(
        f"¿Presenta: {row.symptom_es}?" for row in catalogs.symptoms.itertuples(index=False)
    )
    session = create_q_interaction_session(
        loaded.agent,
        loaded.metadata,
        catalogs,
        symptom_questions=questions,
        seed=3,
    )
    snapshot = q_table_snapshot(session.agent)

    for _ in range(session.max_questions + 2):
        if session.finished:
            break
        if session.pending_question_index is not None:
            session.submit_answer(False)
        else:
            session.emit_diagnosis()

    assert session.finished
    assert not hasattr(session.environment, "_class_indices")
    assert not hasattr(session.environment, "_true_class_index")
    assert snapshot == q_table_snapshot(session.agent)
    assert all(entry["tipo"] in {"pregunta", "diagnostico"} for entry in session.history)


def test_q_session_rejects_invalid_answer_when_diagnosis_is_pending():
    session = start_q_interaction(seed=1)
    session.agent = AlwaysQuestionAgent()
    while session.pending_question_index is not None:
        session.submit_answer(False)

    with pytest.raises(ValueError, match="respuesta"):
        session.submit_answer(True)


# --- Estado de la sesión ----------------------------------------------------


def test_session_initializes_defaults_without_deleting_existing_values():
    state: dict[str, object] = {"custom": "keep"}
    initialize_session(state)

    assert state["custom"] == "keep"
    assert state[SessionKeys.METHOD] == METHOD_RANDOM_FOREST
    assert state[SessionKeys.RESULT] is None
    assert state[SessionKeys.MECHANIC] is None
    assert current_method(state) in METHODS


def test_select_method_resets_previous_diagnosis_only_when_it_changes():
    state: dict[str, object] = {}
    initialize_session(state)
    set_result({"method": METHOD_RANDOM_FOREST, "diagnosis": "AC Compressor"}, state)
    version = diagnosis_id(state)

    select_method(METHOD_RANDOM_FOREST, state)
    assert diagnosis_id(state) == version
    assert get_result(state) is not None

    select_method(METHOD_Q_LEARNING, state)
    assert diagnosis_id(state) == version + 1
    assert get_result(state) is None
    assert current_method(state) == METHOD_Q_LEARNING


def test_reset_diagnosis_clears_result_question_session_and_confirmation():
    state: dict[str, object] = {}
    set_result({"method": METHOD_RANDOM_FOREST, "diagnosis": "AC Compressor"}, state)
    set_q_session("sesion-anterior", state)
    record_mechanic_confirmation(True, state=state)
    previous = diagnosis_id(state)

    reset_diagnosis(state)

    assert diagnosis_id(state) == previous + 1
    assert get_result(state) is None
    assert get_q_session(state) is None
    assert get_mechanic_confirmation(state) is None


def test_set_result_requires_a_diagnosis_and_a_valid_method():
    with pytest.raises(SessionServiceError):
        set_result({"method": METHOD_RANDOM_FOREST})
    with pytest.raises(SessionServiceError):
        set_result({"method": "otro", "diagnosis": "AC Compressor"})


def test_random_forest_result_summary_keeps_symptoms_and_votes():
    state: dict[str, object] = {}
    result = start_new_random_forest_result(
        "ABS Wheel Speed Sensor",
        METHOD_RANDOM_FOREST,
        symptoms_present=("s01_a",),
        probabilities={"ABS Wheel Speed Sensor": 0.9},
        state=state,
    )

    assert result["diagnosis"] == "ABS Wheel Speed Sensor"
    assert result["symptoms"][0]["variable"] == "s01_a"
    assert result["probabilities"]["ABS Wheel Speed Sensor"] == 0.9
    assert result["diagnosis_id"] == diagnosis_id(state)


def test_q_result_summary_comes_from_the_completed_session():
    state: dict[str, object] = {}
    session = start_q_interaction(seed=5)
    for _ in range(session.max_questions + 2):
        if session.finished:
            break
        if session.pending_question_index is not None:
            session.submit_answer(True)
        else:
            session.emit_diagnosis()

    result = start_new_q_result(session, state)

    assert result["method"] == METHOD_Q_LEARNING
    assert result["diagnosis"] == session.diagnosis
    assert result["questions"] == session.questions_asked
    assert result["symptoms"] == session.answered_summary()


def test_mechanic_confirmation_is_recorded_only_in_session_state():
    state: dict[str, object] = {}
    set_result({"method": METHOD_RANDOM_FOREST, "diagnosis": "AC Compressor"}, state)

    record = record_mechanic_confirmation(True, state=state)
    assert record["confirmed"] is True
    assert record["final_diagnosis"] == "AC Compressor"

    record = record_mechanic_confirmation(False, "AC Compressor", state)
    assert record["final_diagnosis"] == "AC Compressor"
    record = record_mechanic_confirmation(False, "Avería descrita por el mecánico", state)
    assert record["final_diagnosis"] == "Avería descrita por el mecánico"
    with pytest.raises(SessionServiceError):
        record_mechanic_confirmation(False, "   ", state)


def test_confirmation_requires_an_existing_result():
    with pytest.raises(SessionServiceError, match="prediagnóstico"):
        record_mechanic_confirmation(True, state={})
