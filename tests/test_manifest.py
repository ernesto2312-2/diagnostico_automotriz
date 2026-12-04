"""Pruebas del manifiesto de integridad."""

from __future__ import annotations

import copy
import json

import pytest

from src.data.manifest import build_manifest, load_manifest, verify_manifest, write_manifest


def test_manifest_has_required_sections(manifest):
    required = {
        "schema_version",
        "project",
        "stage",
        "created_utc",
        "files",
        "dataset",
        "schema",
        "classes",
        "symptoms",
        "anchors",
        "splits",
        "quality",
        "q_learning_state",
        "validation",
    }
    assert required.issubset(manifest)
    assert manifest["stage"] == 2
    assert manifest["dataset"]["rows"] == 1500
    assert manifest["dataset"]["columns"] == 34
    assert manifest["dataset"]["feature_count"] == 30
    assert manifest["dataset"]["class_count"] == 15


def test_manifest_classes_and_symptoms(manifest, catalogs):
    assert {item["name"] for item in manifest["classes"]} == set(catalogs.class_names)
    assert len(manifest["classes"]) == 15
    assert {item["variable"] for item in manifest["symptoms"]} == set(
        catalogs.feature_columns
    )
    assert len(manifest["symptoms"]) == 30
    for item in manifest["classes"]:
        assert item["total"] == 100
        assert item["train"] == 70
        assert item["validation"] == 15
        assert item["test"] == 15


def test_manifest_anchors(manifest, catalogs):
    assert set(manifest["anchors"]) == set(catalogs.class_names)
    for diagnosis, pair in catalogs.anchors.items():
        entry = manifest["anchors"][diagnosis]
        assert entry["variables"] == list(pair.variables)
        assert entry["variable_1"] == pair.variable_1
        assert entry["variable_2"] == pair.variable_2


def test_manifest_splits(manifest):
    assert manifest["splits"]["totals"] == {
        "train": 1050,
        "validation": 225,
        "test": 225,
    }
    assert len(manifest["splits"]["by_class"]) == 15


def test_manifest_quality(manifest):
    quality = manifest["quality"]
    assert quality["unique_symptom_patterns"] == 657
    assert quality["cross_split_patterns"] == 103
    assert quality["conflicting_label_patterns"] == 19


def test_manifest_q_learning_state(manifest):
    state = manifest["q_learning_state"]
    assert state["symptom_states"] == 2**30
    assert state["canonical_test_histories"] == 4091
    assert state["theoretical_state_keys"] == 2**30 * 4091
    assert state["actions"] == 30
    assert state["max_tests"] == 3


def test_manifest_validation_clean(manifest):
    assert manifest["validation"]["error_count"] == 0


def test_manifest_verifies(manifest, paths):
    report = verify_manifest(manifest, paths)
    assert report.ok, [issue.message for issue in report.errors]


def test_manifest_roundtrip(tmp_path, manifest):
    destination = tmp_path / "manifest.json"
    write_manifest(manifest, destination)
    reloaded = load_manifest(destination)
    assert reloaded["dataset"]["sha256"] == manifest["dataset"]["sha256"]
    assert reloaded["classes"] == manifest["classes"]


def test_build_manifest_reproducible():
    first = build_manifest()
    second = build_manifest()
    assert first["dataset"] == second["dataset"]
    assert first["classes"] == second["classes"]
    assert first["symptoms"] == second["symptoms"]
    assert first["anchors"] == second["anchors"]
    assert first["splits"] == second["splits"]
    assert first["q_learning_state"] == second["q_learning_state"]


def test_manifest_detects_tampered_copy(manifest, paths):
    tampered = copy.deepcopy(manifest)
    tampered["files"]["raw_copies"][0]["sha256"] = "0" * 64
    report = verify_manifest(tampered, paths)
    assert not report.ok
    assert any(issue.code == "manifest.hash" for issue in report.errors)


def test_manifest_is_json_serializable(manifest):
    encoded = json.dumps(manifest, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["dataset"]["rows"] == 1500
