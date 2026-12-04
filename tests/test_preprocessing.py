"""Pruebas de preprocesamiento y codificación binaria."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.catalogs import METADATA_COLUMNS
from src.data.preprocessing import (
    PreprocessingError,
    binary_state_space_size,
    decode_binary_vector,
    encode_binary_vector,
    extract_features,
    prepare_supervised_data,
    split_dataset,
)
from src.data.validator import DatasetValidationError


def test_extract_features_only_30(dataset, catalogs):
    X = extract_features(dataset, catalogs.feature_columns)
    assert X.shape == (1500, 30)
    assert tuple(X.columns) == catalogs.feature_columns
    assert set(X.columns).isdisjoint(METADATA_COLUMNS)


def test_extract_features_returns_copy(dataset, catalogs):
    X = extract_features(dataset, catalogs.feature_columns)
    original = dataset.loc[0, "s01_a"]
    X.loc[0, "s01_a"] = 1 - original
    assert dataset.loc[0, "s01_a"] == original


def test_extract_features_rejects_metadata(dataset, catalogs):
    columns = ["case_id", *list(catalogs.feature_columns)[1:]]
    with pytest.raises(PreprocessingError):
        extract_features(dataset, columns)


def test_split_sizes_and_disjoint_ids(dataset, catalogs):
    parts = split_dataset(dataset, catalogs.feature_columns, catalogs.class_names)
    assert set(parts) == {"train", "validation", "test"}
    assert len(parts["train"]) == 1050
    assert len(parts["validation"]) == 225
    assert len(parts["test"]) == 225
    ids = {split: set(part["case_id"]) for split, part in parts.items()}
    assert ids["train"].isdisjoint(ids["validation"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["validation"].isdisjoint(ids["test"])


def test_split_returns_copies(dataset, catalogs):
    parts = split_dataset(dataset, catalogs.feature_columns, catalogs.class_names)
    original = dataset.loc[parts["train"].index[0], "s01_a"]
    parts["train"].loc[parts["train"].index[0], "s01_a"] = 1 - original
    assert dataset.loc[parts["train"].index[0], "s01_a"] == original


def test_prepare_supervised_data_shapes(dataset, catalogs):
    prepared = prepare_supervised_data(dataset, catalogs)
    assert prepared.X_train.shape == (1050, 30)
    assert prepared.X_validation.shape == (225, 30)
    assert prepared.X_test.shape == (225, 30)
    assert len(prepared.y_train) == 1050
    assert len(prepared.y_validation) == 225
    assert len(prepared.y_test) == 225
    assert prepared.feature_names == catalogs.feature_columns
    assert prepared.class_names == catalogs.class_names


def test_prepare_supervised_data_class_sets(dataset, catalogs):
    prepared = prepare_supervised_data(dataset, catalogs)
    expected = set(catalogs.class_names)
    assert set(prepared.y_train) == expected
    assert set(prepared.y_validation) == expected
    assert set(prepared.y_test) == expected


def test_prepare_supervised_data_rejects_invalid(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, "s01_a"] = 2
    with pytest.raises(DatasetValidationError):
        prepare_supervised_data(mutated, catalogs)


def test_binary_roundtrip(dataset, catalogs):
    row = dataset.loc[0, list(catalogs.feature_columns)]
    code = encode_binary_vector(row)
    assert 0 <= code < 2**30
    assert decode_binary_vector(code, catalogs.feature_columns) == tuple(row.tolist())


def test_binary_roundtrip_edges(catalogs):
    zeros = [0] * 30
    ones = [1] * 30
    assert encode_binary_vector(zeros) == 0
    assert encode_binary_vector(ones) == 2**30 - 1
    assert decode_binary_vector(0) == tuple(zeros)
    assert decode_binary_vector(2**30 - 1) == tuple(ones)


def test_binary_rejects_wrong_length():
    with pytest.raises(PreprocessingError):
        encode_binary_vector([0] * 29)


def test_binary_rejects_non_binary():
    values = [0] * 30
    values[0] = 2
    with pytest.raises(PreprocessingError):
        encode_binary_vector(values)


def test_binary_rejects_non_integer():
    with pytest.raises(PreprocessingError):
        encode_binary_vector([0.0] * 30)


def test_decode_rejects_out_of_range():
    with pytest.raises(PreprocessingError):
        decode_binary_vector(-1)
    with pytest.raises(PreprocessingError):
        decode_binary_vector(2**30)


def test_binary_state_space_size():
    assert binary_state_space_size() == 2**30
    assert binary_state_space_size(10) == 1024
    with pytest.raises(PreprocessingError):
        binary_state_space_size(0)


def test_encode_accepts_numpy(catalogs):
    values = np.zeros(30, dtype=np.int8)
    values[0] = 1
    assert encode_binary_vector(values) == 1
