"""Protección de los archivos originales y de sus copias."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.data.loader import DATASET_FILENAME, FAULTS_FILENAME, SYMPTOMS_FILENAME, ProjectPaths
from src.data.validator import sha256_file


EXPECTED_ORIGINAL_HASHES = {
    DATASET_FILENAME: "7734f7805027381444cdf2dcc4405b4b88dc8e39c80c0914f3b97d6944cea91b",
    FAULTS_FILENAME: "3b657d86a406263e24f1ed8b6bbea7955a1d42eba25060cc0bb53306550fa493",
    SYMPTOMS_FILENAME: "6a69b103127243be4ee0bc73c4c8954e75fd14e9b516b29ec1b00cb7dd9d0e04",
}

# La ETAPA 5 solo lee los modelos guardados: cualquier reentrenamiento o
# sobrescritura cambiaría estos hashes y haría fallar la suite.
EXPECTED_MODEL_HASHES = {
    "models/random_forest/random_forest.joblib": (
        "6d556219e4637758eb077a314ab7e2a00dc9664fafc0588f2197dc5cfa30b18e"
    ),
    "models/random_forest/metadata.json": (
        "275f89b91bf7ad408a7f0f7804aab2f653ab554fddd52d4b5ff38cd11abe4d61"
    ),
    "models/q_learning/agent.json": (
        "015e3411b4a3b7a0c462bde2865170fdeb22ce1994340359a718a035e2686fbf"
    ),
    "models/q_learning/metadata.json": (
        "567353abf842dd8fe989892b4c778a210bd3d45267746e0efec59c8ff3ab05a8"
    ),
    "models/q_learning/hyperparameters.json": (
        "805ae632346d9dcb7b9f2188ff00c52ae79c32f0b1a77b2d01747003103c4118"
    ),
}


def test_original_files_still_exist(paths):
    for filename in EXPECTED_ORIGINAL_HASHES:
        assert (paths.root / filename).is_file()


def test_original_files_unchanged(paths):
    for filename, expected in EXPECTED_ORIGINAL_HASHES.items():
        assert sha256_file(paths.root / filename) == expected


def test_raw_copies_exist(paths):
    for path in (paths.dataset_path, paths.faults_path, paths.symptoms_path):
        assert path.is_file()


def test_raw_copies_match_originals(paths):
    pairs = (
        (paths.root / DATASET_FILENAME, paths.dataset_path),
        (paths.root / FAULTS_FILENAME, paths.faults_path),
        (paths.root / SYMPTOMS_FILENAME, paths.symptoms_path),
    )
    for original, copy in pairs:
        assert sha256_file(original) == sha256_file(copy)


def test_saved_models_unchanged(paths):
    for relative_path, expected in EXPECTED_MODEL_HASHES.items():
        model_path = paths.root / relative_path
        assert model_path.is_file(), f"No existe el modelo guardado: {relative_path}"
        assert sha256_file(model_path) == expected, f"El modelo guardado cambió: {relative_path}"


def test_manifest_hashes_match_originals(manifest, paths):
    for entry in manifest["files"]["originals"]:
        path = paths.root / entry["path"]
        assert path.is_file()
        assert sha256_file(path) == entry["sha256"]
        assert path.stat().st_size == entry["size_bytes"]


def test_manifest_hashes_match_raw_copies(manifest, paths):
    for entry in manifest["files"]["raw_copies"]:
        path = paths.root / entry["path"]
        assert path.is_file()
        assert sha256_file(path) == entry["sha256"]
        assert path.stat().st_size == entry["size_bytes"]


def test_manifest_original_and_copy_pairs(manifest):
    originals = {entry["role"]: entry for entry in manifest["files"]["originals"]}
    copies = {entry["role"]: entry for entry in manifest["files"]["raw_copies"]}
    assert originals["dataset_original"]["sha256"] == copies["dataset_raw"]["sha256"]
    assert (
        originals["catalogo_averias_original"]["sha256"]
        == copies["catalogo_averias_raw"]["sha256"]
    )
    assert (
        originals["catalogo_sintomas_original"]["sha256"]
        == copies["catalogo_sintomas_raw"]["sha256"]
    )
