"""Pruebas del cargador de datos."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loader import (
    ProjectPaths,
    load_bundle,
    load_catalog_frames,
    load_catalogs,
    load_raw_dataset,
    read_csv,
)
from src.data.validator import sha256_file


def test_dataset_shape_and_columns(bundle):
    df = bundle.dataset
    assert df.shape == (1500, 34)
    assert len(bundle.feature_columns) == 30
    assert list(bundle.feature_columns[:4]) == ["s01_a", "s01_b", "s02_a", "s02_b"]


def test_dataset_metadata_columns(bundle):
    df = bundle.dataset
    for column in ("case_id", "split", "diagnosis", "data_origin"):
        assert column in df.columns
    assert set(bundle.feature_columns).isdisjoint(
        {"case_id", "split", "diagnosis", "data_origin"}
    )


def test_load_catalogs_has_15_classes_and_30_symptoms(bundle):
    assert bundle.catalogs.class_count == 15
    assert bundle.catalogs.feature_count == 30
    assert len(bundle.catalogs.anchors) == 15


def test_load_catalog_frames(bundle):
    faults, symptoms = load_catalog_frames()
    assert len(faults) == 15
    assert len(symptoms) == 30
    assert faults["diagnosis"].nunique() == 15
    assert symptoms["variable"].nunique() == 30


def test_load_raw_dataset_returns_dataframe(bundle):
    assert isinstance(load_raw_dataset(), pd.DataFrame)
    assert len(load_raw_dataset()) == 1500


def test_load_catalogs_function(bundle):
    catalogs = load_catalogs()
    assert catalogs.class_names == bundle.catalogs.class_names
    assert catalogs.feature_columns == bundle.catalogs.feature_columns


def test_read_csv_utf8_bom(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("\ufeffa,b\n1,2\n", encoding="utf-8")
    df = read_csv(source)
    assert list(df.columns) == ["a", "b"]
    assert df.iloc[0].tolist() == [1, 2]


def test_missing_file_raises(tmp_path):
    empty_paths = ProjectPaths.from_root(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(empty_paths)
    with pytest.raises(FileNotFoundError):
        load_catalogs(empty_paths)


def test_loading_does_not_modify_raw_dataset():
    raw = ProjectPaths().dataset_path
    before = sha256_file(raw)
    load_bundle()
    after = sha256_file(raw)
    assert before == after


def test_bundle_is_read_only_copy():
    loaded = load_bundle()
    original = loaded.dataset.loc[0, "s01_a"]
    loaded.dataset.loc[0, "s01_a"] = 1 - original
    reloaded = load_raw_dataset()
    assert reloaded.loc[0, "s01_a"] == original
