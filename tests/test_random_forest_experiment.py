"""Pruebas del análisis de sensibilidad de la ETAPA 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.random_forest_experiment import find_unseen_test_patterns


def test_unseen_patterns_are_absent_from_train(prepared_data):
    mask = find_unseen_test_patterns(prepared_data.X_train, prepared_data.X_test)
    assert mask.shape == (len(prepared_data.X_test),)
    assert mask.dtype == bool

    train_patterns = {tuple(row) for row in prepared_data.X_train.to_numpy().tolist()}
    test_patterns = prepared_data.X_test.to_numpy().tolist()
    for index, pattern in enumerate(test_patterns):
        if mask[index]:
            assert tuple(pattern) not in train_patterns
        else:
            assert tuple(pattern) in train_patterns


def test_unseen_analysis_does_not_modify_inputs(prepared_data):
    before_train = prepared_data.X_train.copy(deep=True)
    before_test = prepared_data.X_test.copy(deep=True)
    find_unseen_test_patterns(prepared_data.X_train, prepared_data.X_test)
    pd.testing.assert_frame_equal(prepared_data.X_train, before_train)
    pd.testing.assert_frame_equal(prepared_data.X_test, before_test)


def test_unseen_patterns_are_a_strict_subset_in_this_dataset(prepared_data):
    mask = find_unseen_test_patterns(prepared_data.X_train, prepared_data.X_test)
    unseen_count = int(mask.sum())
    assert 0 < unseen_count < len(mask)


def test_different_feature_columns_raise(prepared_data):
    with pytest.raises(ValueError):
        find_unseen_test_patterns(
            prepared_data.X_train,
            prepared_data.X_test.drop(columns=[prepared_data.feature_names[0]]),
        )
