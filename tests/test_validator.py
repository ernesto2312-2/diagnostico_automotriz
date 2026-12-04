"""Pruebas del validador estricto."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.data.catalogs import (
    ID_COLUMN,
    METADATA_COLUMNS,
    SPLIT_COLUMN,
    TARGET_COLUMN,
)
from src.data.validator import (
    DatasetValidationError,
    validate_dataset,
    validate_feature_matrix,
    validate_manifest,
)


def _codes(report) -> set[str]:
    return {issue.code for issue in report.errors}


def test_valid_dataset_passes(dataset, catalogs):
    report = validate_dataset(dataset, catalogs)
    assert report.ok
    assert report.errors == []
    assert len(report.warnings) >= 1


def test_missing_feature_column(dataset, catalogs):
    mutated = dataset.drop(columns=["s01_a"])
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "schema.missing_columns" in _codes(report)


def test_extra_column(dataset, catalogs):
    mutated = dataset.assign(extra_feature=0)
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "schema.extra_columns" in _codes(report)


def test_reordered_columns(dataset, catalogs):
    mutated = dataset[list(reversed(dataset.columns))]
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "schema.column_order" in _codes(report)


def test_feature_null(dataset, catalogs):
    mutated = dataset.copy()
    mutated["s01_a"] = mutated["s01_a"].astype("Int64")
    mutated.loc[0, "s01_a"] = pd.NA
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "data.null" in _codes(report)


def test_feature_non_binary(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, "s01_a"] = 2
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "features.non_binary" in _codes(report)


def test_feature_wrong_dtype(dataset, catalogs):
    mutated = dataset.copy()
    mutated["s01_a"] = mutated["s01_a"].astype(float)
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "dtype.feature" in _codes(report)


def test_duplicate_case_id(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[1, "case_id"] = mutated.loc[0, "case_id"]
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "id.duplicated" in _codes(report)


def test_invalid_case_id_format(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, "case_id"] = "AUTO-1"
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "id.format" in _codes(report)


def test_invalid_split_value(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, SPLIT_COLUMN] = "holdout"
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "split.values" in _codes(report)


def test_wrong_split_counts(dataset, catalogs):
    mutated = dataset.copy()
    first_test = mutated.index[mutated[SPLIT_COLUMN] == "test"][0]
    mutated.loc[first_test, SPLIT_COLUMN] = "train"
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "split.count" in _codes(report)


def test_invalid_origin(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, "data_origin"] = "real"
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "origin.value" in _codes(report)


def test_null_target(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, TARGET_COLUMN] = None
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "data.null" in _codes(report) or "target.null" in _codes(report)


def test_missing_class(dataset, catalogs):
    mutated = dataset.copy()
    source = mutated[TARGET_COLUMN] == catalogs.class_names[0]
    target = catalogs.class_names[1]
    mutated.loc[source, TARGET_COLUMN] = target
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "target.classes" in _codes(report)
    assert "target.balance" in _codes(report)


def test_wrong_row_count(dataset, catalogs):
    mutated = dataset.iloc[:-1].copy()
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert "dataset.rows" in _codes(report)


def test_report_collects_multiple_errors(dataset, catalogs):
    mutated = dataset.copy()
    mutated.loc[0, "s01_a"] = 2
    mutated.loc[0, SPLIT_COLUMN] = "holdout"
    mutated.loc[0, "data_origin"] = "real"
    report = validate_dataset(mutated, catalogs)
    assert not report.ok
    assert len(report.errors) >= 3
    with pytest.raises(DatasetValidationError) as exc_info:
        report.raise_if_errors()
    assert exc_info.value.report is report


def test_feature_matrix_valid(dataset, catalogs):
    X = dataset[list(catalogs.feature_columns)]
    report = validate_feature_matrix(X, catalogs.feature_columns)
    assert report.ok


def test_feature_matrix_rejects_nan(dataset, catalogs):
    X = dataset[list(catalogs.feature_columns)].astype("Int64")
    X.loc[0, "s01_a"] = pd.NA
    report = validate_feature_matrix(X, catalogs.feature_columns)
    assert not report.ok
    assert "features.null" in _codes(report)


def test_feature_matrix_rejects_non_binary(dataset, catalogs):
    X = dataset[list(catalogs.feature_columns)].to_numpy().copy()
    X[0, 0] = 2
    report = validate_feature_matrix(X, catalogs.feature_columns)
    assert not report.ok
    assert "features.non_binary" in _codes(report)


def test_metadata_columns_are_protected(catalogs):
    assert set(METADATA_COLUMNS) == {ID_COLUMN, SPLIT_COLUMN, TARGET_COLUMN, "data_origin"}
    assert set(METADATA_COLUMNS).isdisjoint(catalogs.feature_columns)


def test_manifest_is_valid(manifest, paths, dataset, catalogs):
    report = validate_manifest(manifest, paths=paths, dataset=dataset, catalogs=catalogs)
    assert report.ok, [issue.message for issue in report.errors]


def test_manifest_detects_tampered_hash(manifest, paths, dataset, catalogs):
    tampered = copy.deepcopy(manifest)
    tampered["files"]["originals"][0]["sha256"] = "0" * 64
    report = validate_manifest(tampered, paths=paths, dataset=dataset, catalogs=catalogs)
    assert not report.ok
    assert "manifest.hash" in _codes(report)


def test_manifest_detects_invalid_dataset(manifest, paths, dataset, catalogs):
    tampered = dataset.copy()
    tampered.loc[0, "s01_a"] = 7
    report = validate_manifest(manifest, paths=paths, dataset=tampered, catalogs=catalogs)
    assert not report.ok
    assert "manifest.dataset_invalid" in _codes(report)


def test_manifest_detects_missing_key(manifest, paths):
    tampered = copy.deepcopy(manifest)
    del tampered["classes"]
    report = validate_manifest(tampered, paths=paths)
    assert not report.ok
    assert "manifest.keys" in _codes(report)
