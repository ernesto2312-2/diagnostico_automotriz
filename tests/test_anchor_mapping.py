"""Pruebas del mapeo explícito de averías a síntomas ancla."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.catalogs import (
    CatalogError,
    FeatureSchemaError,
    assert_feature_columns_safe,
    build_anchor_mapping,
    build_catalogs,
)


EXPECTED_ANCHORS = {
    "ABS Wheel Speed Sensor": ("s01_a", "s01_b"),
    "Brake Caliper": ("s02_a", "s02_b"),
    "AC Compressor": ("s03_a", "s03_b"),
    "Heater Core": ("s04_a", "s04_b"),
    "Water Pump": ("s05_a", "s05_b"),
    "Universal Joint": ("s06_a", "s06_b"),
    "Starter Motor": ("s07_a", "s07_b"),
    "Wiper Motor": ("s08_a", "s08_b"),
    "Catalytic Converter": ("s09_a", "s09_b"),
    "Ignition Wire Set": ("s10_a", "s10_b"),
    "Fuel Filter": ("s11_a", "s11_b"),
    "PCV Valve": ("s12_a", "s12_b"),
    "Fuel Pump": ("s13_a", "s13_b"),
    "Transmission Solenoid": ("s14_a", "s14_b"),
    "Wheel Bearing": ("s15_a", "s15_b"),
}


def test_anchor_counts_and_coverage(catalogs):
    assert len(catalogs.anchors) == 15
    used = [variable for pair in catalogs.anchors.values() for variable in pair.variables]
    assert len(used) == 30
    assert len(set(used)) == 30
    assert set(used) == set(catalogs.feature_columns)


def test_expected_anchor_pairs(catalogs):
    actual = catalogs.anchor_variables()
    assert actual == EXPECTED_ANCHORS


def test_each_class_has_two_distinct_anchors(catalogs):
    for diagnosis, pair in catalogs.anchors.items():
        assert len(pair.variables) == 2
        assert pair.variable_1 != pair.variable_2
        assert pair.original_1 != pair.original_2
        assert diagnosis in catalogs.class_names


def test_mapping_is_independent_of_catalog_row_order(catalogs):
    faults_shuffled = catalogs.faults.sample(frac=1, random_state=123).reset_index(drop=True)
    symptoms_shuffled = catalogs.symptoms.sample(frac=1, random_state=456).reset_index(drop=True)
    rebuilt = build_catalogs(faults_shuffled, symptoms_shuffled)
    assert rebuilt.anchor_variables() == catalogs.anchor_variables()
    assert rebuilt.feature_columns == catalogs.feature_columns
    assert rebuilt.class_names == catalogs.class_names


def test_build_anchor_mapping_directly(catalogs):
    anchors = build_anchor_mapping(catalogs.faults, catalogs.symptoms)
    assert {cls: pair.variables for cls, pair in anchors.items()} == EXPECTED_ANCHORS


def test_missing_symptom_raises(catalogs):
    symptoms = catalogs.symptoms.iloc[1:].reset_index(drop=True)
    with pytest.raises(CatalogError):
        build_anchor_mapping(catalogs.faults, symptoms)


def test_duplicate_symptom_row_raises(catalogs):
    symptoms = catalogs.symptoms.copy()
    duplicate = catalogs.symptoms[catalogs.symptoms["variable"] == "s01_b"].copy()
    duplicate["variable"] = "s01_b_duplicado"
    symptoms = pd.concat([symptoms, duplicate], ignore_index=True)
    with pytest.raises(CatalogError):
        build_anchor_mapping(catalogs.faults, symptoms)


def test_unknown_class_in_symptoms_raises(catalogs):
    symptoms = catalogs.symptoms.copy()
    symptoms.loc[0, "fault_class"] = "Avería inexistente"
    with pytest.raises(CatalogError):
        build_anchor_mapping(catalogs.faults, symptoms)


def test_duplicate_variable_raises(catalogs):
    symptoms = catalogs.symptoms.copy()
    symptoms.loc[1, "variable"] = symptoms.loc[0, "variable"]
    with pytest.raises(CatalogError):
        build_anchor_mapping(catalogs.faults, symptoms)


def test_metadata_cannot_be_feature():
    with pytest.raises(FeatureSchemaError):
        assert_feature_columns_safe(["case_id", *[f"s{i:02d}_a" for i in range(1, 30)]])


def test_wrong_feature_count_raises():
    with pytest.raises(FeatureSchemaError):
        assert_feature_columns_safe([f"s{i:02d}_a" for i in range(1, 30)])


def test_invalid_feature_name_raises():
    columns = [f"s{i:02d}_a" for i in range(1, 30)] + ["symptom_extra"]
    with pytest.raises(FeatureSchemaError):
        assert_feature_columns_safe(columns)
