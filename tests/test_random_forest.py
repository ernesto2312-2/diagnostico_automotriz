"""Pruebas del modelo Random Forest de la ETAPA 3."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

from src.data.catalogs import METADATA_COLUMNS
from src.supervised.random_forest import (
    RandomForestError,
    create_random_forest,
    get_class_probabilities,
    get_feature_importances,
    load_metadata,
    load_model,
    predict,
    predict_proba,
    save_metadata,
    save_model,
    train_random_forest,
    tune_random_forest,
)


@pytest.fixture(scope="session")
def small_model(prepared_data):
    model = create_random_forest(
        {"n_estimators": 30, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        random_state=42,
    )
    return train_random_forest(
        model,
        prepared_data.X_train,
        prepared_data.y_train,
        feature_names=prepared_data.feature_names,
    )


def test_training_preserves_feature_names_and_all_classes(prepared_data):
    model = create_random_forest({"n_estimators": 20}, random_state=7)
    train_random_forest(
        model,
        prepared_data.X_train,
        prepared_data.y_train,
        feature_names=prepared_data.feature_names,
    )

    assert model.n_features_in_ == 30
    assert tuple(model.feature_names_in_) == prepared_data.feature_names
    assert set(model.classes_) == set(prepared_data.class_names)
    assert len(model.classes_) == 15


def test_predictions_are_known_classes(small_model, prepared_data):
    predictions = predict(small_model, prepared_data.X_test)
    assert len(predictions) == len(prepared_data.X_test)
    assert set(predictions) == set(prepared_data.class_names)
    assert set(small_model.classes_) == set(prepared_data.class_names)


def test_metadata_columns_are_rejected_as_features(prepared_data):
    X_bad = prepared_data.X_train.copy()
    X_bad = X_bad.rename(columns={prepared_data.feature_names[0]: "case_id"})
    with pytest.raises(RandomForestError):
        train_random_forest(
            create_random_forest({"n_estimators": 5}),
            X_bad,
            prepared_data.y_train,
        )

    X_extra = prepared_data.X_train.copy()
    X_extra["diagnosis"] = prepared_data.y_train.to_numpy()
    with pytest.raises(RandomForestError):
        train_random_forest(
            create_random_forest({"n_estimators": 5}),
            X_extra,
            prepared_data.y_train,
        )
    assert not set(METADATA_COLUMNS) & set(prepared_data.X_train.columns)


def test_reproducibility_with_same_seed(prepared_data):
    params = {"n_estimators": 25, "max_depth": 8}
    first = train_random_forest(
        create_random_forest(params, random_state=123),
        prepared_data.X_train,
        prepared_data.y_train,
    )
    second = train_random_forest(
        create_random_forest(params, random_state=123),
        prepared_data.X_train,
        prepared_data.y_train,
    )

    assert np.array_equal(predict(first, prepared_data.X_test), predict(second, prepared_data.X_test))
    assert np.allclose(
        predict_proba(first, prepared_data.X_test).to_numpy(),
        predict_proba(second, prepared_data.X_test).to_numpy(),
    )


def test_save_and_load_model(small_model, prepared_data, tmp_path):
    metadata = {"stage": "test", "purpose": "persistencia"}
    model_path = tmp_path / "random_forest.joblib"
    metadata_path = tmp_path / "metadata.json"
    save_model(small_model, model_path, metadata=metadata)
    save_metadata(metadata, metadata_path)

    assert model_path.exists()
    loaded = load_model(model_path)
    assert loaded.feature_names == prepared_data.feature_names
    assert set(loaded.class_names) == set(prepared_data.class_names)
    assert loaded.metadata["stage"] == "test"
    assert np.array_equal(
        predict(loaded.model, prepared_data.X_test),
        predict(small_model, prepared_data.X_test),
    )
    assert load_metadata(metadata_path)["purpose"] == "persistencia"


def test_inference_requires_exact_feature_order(small_model, prepared_data):
    reordered = prepared_data.X_test.loc[:, list(reversed(prepared_data.feature_names))]
    with pytest.raises(RandomForestError):
        predict(small_model, reordered)

    missing = prepared_data.X_test.drop(columns=[prepared_data.feature_names[0]])
    with pytest.raises(RandomForestError):
        predict(small_model, missing)

    extra = prepared_data.X_test.copy()
    extra["extra"] = 0
    with pytest.raises(RandomForestError):
        predict(small_model, extra)


def test_class_probabilities_are_dataframe(small_model, prepared_data):
    probabilities = get_class_probabilities(small_model, prepared_data.X_test)
    assert probabilities.shape == (len(prepared_data.X_test), 15)
    assert tuple(probabilities.columns) == tuple(small_model.classes_)
    assert np.allclose(probabilities.sum(axis=1).to_numpy(), 1.0)


def test_unfitted_model_raises(prepared_data):
    model = create_random_forest({"n_estimators": 5})
    with pytest.raises(NotFittedError):
        predict(model, prepared_data.X_test)


def test_feature_importances_are_ordered_and_complete(small_model, prepared_data):
    frame = get_feature_importances(small_model, prepared_data.feature_names)
    assert len(frame) == 30
    assert set(frame["feature"]) == set(prepared_data.feature_names)
    assert frame["importance"].is_monotonic_decreasing
    assert frame["importance"].sum() == pytest.approx(1.0)


def test_tuning_uses_only_train_for_fitting(prepared_data):
    signature = inspect.signature(tune_random_forest)
    assert "test" not in " ".join(signature.parameters)
    assert "X_test" not in signature.parameters

    original_fit = RandomForestClassifier.fit
    fit_sizes: list[int] = []

    def spy_fit(self, X, y, *args, **kwargs):
        fit_sizes.append(len(X))
        return original_fit(self, X, y, *args, **kwargs)

    with patch.object(RandomForestClassifier, "fit", spy_fit):
        result = tune_random_forest(
            prepared_data.X_train,
            prepared_data.y_train,
            prepared_data.X_validation,
            prepared_data.y_validation,
            param_grid=[{"n_estimators": 5, "max_depth": 5}],
            random_state=42,
        )

    assert fit_sizes == [len(prepared_data.X_train)]
    assert result.best_params == {"n_estimators": 5, "max_depth": 5}
    assert result.best_validation_metrics["f1_macro"] >= 0.0


def test_tuning_returns_all_candidates(prepared_data):
    result = tune_random_forest(
        prepared_data.X_train,
        prepared_data.y_train,
        prepared_data.X_validation,
        prepared_data.y_validation,
        param_grid=[
            {"n_estimators": 5, "max_depth": 4},
            {"n_estimators": 5, "max_depth": 8},
        ],
        random_state=42,
    )
    assert len(result.candidates) == 2
    assert result.best_params in [candidate.params for candidate in result.candidates]
    assert 0.0 <= result.best_validation_metrics["accuracy"] <= 1.0
