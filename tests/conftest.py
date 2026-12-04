"""Fixtures compartidas de la suite de pruebas."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import ProjectPaths, load_bundle  # noqa: E402
from src.data.manifest import load_manifest  # noqa: E402
from src.data.preprocessing import prepare_supervised_data  # noqa: E402


@pytest.fixture(scope="session")
def paths() -> ProjectPaths:
    return ProjectPaths.from_root(PROJECT_ROOT)


@pytest.fixture(scope="session")
def bundle(paths: ProjectPaths):
    return load_bundle(paths)


@pytest.fixture()
def dataset(bundle):
    return bundle.dataset.copy(deep=True)


@pytest.fixture(scope="session")
def catalogs(bundle):
    return bundle.catalogs


@pytest.fixture(scope="session")
def manifest(paths: ProjectPaths):
    return load_manifest(paths.manifest_path)


@pytest.fixture(scope="session")
def prepared_data(bundle):
    """Particiones supervisadas compartidas por las pruebas de modelos."""

    return prepare_supervised_data(bundle.dataset, bundle.catalogs)
