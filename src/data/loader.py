"""Carga de datos desde la estructura organizada del proyecto.

El cargador es deliberadamente de solo lectura. No escribe, no reordena y no
modifica los CSV de ``data/raw``. Las rutas se resuelven a partir de la raíz del
proyecto, de modo que el código funciona aunque se ejecute desde otro directorio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .catalogs import CatalogData, build_catalogs


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILENAME = "dataset_diagnostico_1500.csv"
FAULTS_FILENAME = "catalogo_averias.csv"
SYMPTOMS_FILENAME = "catalogo_sintomas.csv"
MANIFEST_FILENAME = "manifest_integridad.json"


@dataclass(frozen=True)
class ProjectPaths:
    """Rutas canónicas del proyecto."""

    root: Path = PROJECT_ROOT

    @classmethod
    def from_root(cls, root: str | Path) -> "ProjectPaths":
        return cls(root=Path(root).resolve())

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def metadata_dir(self) -> Path:
        return self.data_dir / "metadata"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def dataset_path(self) -> Path:
        return self.raw_dir / DATASET_FILENAME

    @property
    def faults_path(self) -> Path:
        return self.raw_dir / FAULTS_FILENAME

    @property
    def symptoms_path(self) -> Path:
        return self.raw_dir / SYMPTOMS_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.metadata_dir / MANIFEST_FILENAME


@dataclass(frozen=True)
class DatasetBundle:
    """Dataset crudo y catálogos ya vinculados."""

    dataset: pd.DataFrame
    catalogs: CatalogData

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.catalogs.feature_columns

    @property
    def class_names(self) -> tuple[str, ...]:
        return self.catalogs.class_names


def read_csv(path: str | Path) -> pd.DataFrame:
    """Lee un CSV UTF-8 (con o sin BOM) sin modificar el archivo."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe el archivo requerido: {csv_path}")
    if not csv_path.is_file():
        raise IsADirectoryError(f"Se esperaba un archivo y se encontró un directorio: {csv_path}")
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def load_raw_dataset(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Carga el dataset desde ``data/raw``."""

    resolved = paths or ProjectPaths()
    return read_csv(resolved.dataset_path)


def load_catalog_frames(
    paths: ProjectPaths | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga los dos catálogos sin construir todavía el contrato."""

    resolved = paths or ProjectPaths()
    return read_csv(resolved.faults_path), read_csv(resolved.symptoms_path)


def load_catalogs(paths: ProjectPaths | None = None) -> CatalogData:
    """Carga y valida los catálogos."""

    faults, symptoms = load_catalog_frames(paths)
    return build_catalogs(faults, symptoms)


def load_bundle(paths: ProjectPaths | None = None) -> DatasetBundle:
    """Carga dataset y catálogos en un único objeto.

    La validación estricta se hace explícitamente con
    :func:`src.data.validator.validate_dataset`; el cargador no la duplica.
    """

    resolved = paths or ProjectPaths()
    return DatasetBundle(
        dataset=load_raw_dataset(resolved),
        catalogs=load_catalogs(resolved),
    )
