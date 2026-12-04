"""Construcción y verificación del manifiesto de integridad.

El manifiesto es la fuente de verdad para comprobar que los archivos originales
y sus copias en ``data/raw`` no cambiaron. También documenta el esquema, las
clases, los síntomas, las anclas y la distribución de particiones.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .catalogs import (
    ALLOWED_SPLITS,
    GENERATION_SEED,
    ID_COLUMN,
    METADATA_COLUMNS,
    ORIGIN_COLUMN,
    SPLIT_COLUMN,
    TARGET_COLUMN,
    anchor_mapping_as_dict,
)
from .loader import (
    DATASET_FILENAME,
    FAULTS_FILENAME,
    SYMPTOMS_FILENAME,
    DatasetBundle,
    ProjectPaths,
    load_bundle,
    load_raw_dataset,
    load_catalogs,
)
from .validator import (
    ValidationReport,
    load_manifest_file,
    sha256_file,
    summarize_patterns,
    validate_dataset,
    validate_manifest,
)
from ..reinforcement.state_encoder import state_space_summary


MANIFEST_SCHEMA_VERSION = "1.0"
SOURCE_DOI = "10.5281/zenodo.15626055"
SOURCE_NAME = "Automotive Faults Dataset for Diagnostic and Maintenance Systems"
SOURCE_URL = "https://doi.org/10.5281/zenodo.15626055"
DATA_ENCODING = "utf-8-sig"
GENERATOR_FILENAME = "generar_dataset.py"
METHODOLOGY_FILENAME = "metodologia_y_limitaciones.md"


class ManifestError(ValueError):
    """El manifiesto no se puede construir o verificar."""


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ManifestError(f"La ruta {path} no está dentro de {root}") from exc


def _file_entry(path: Path, root: Path, role: str) -> dict[str, Any]:
    if not path.exists():
        raise ManifestError(f"No existe el archivo requerido: {path}")
    return {
        "role": role,
        "path": _relative(path, root),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _class_records(df: pd.DataFrame, class_names: tuple[str, ...]) -> list[dict[str, Any]]:
    crosstab = pd.crosstab(df[TARGET_COLUMN], df[SPLIT_COLUMN])
    records: list[dict[str, Any]] = []
    for class_name in class_names:
        row: dict[str, Any] = {"name": class_name}
        for split in ALLOWED_SPLITS:
            row[split] = int(crosstab.loc[class_name, split]) if (
                class_name in crosstab.index and split in crosstab.columns
            ) else 0
        row["total"] = int(sum(row[split] for split in ALLOWED_SPLITS))
        records.append(row)
    return records


def _schema_records(df: pd.DataFrame, feature_columns: tuple[str, ...]) -> list[dict[str, Any]]:
    feature_set = set(feature_columns)
    records: list[dict[str, Any]] = []
    for column in df.columns:
        if column == ID_COLUMN:
            role = "id"
            allowed: list[Any] | None = None
        elif column == SPLIT_COLUMN:
            role = "split"
            allowed = list(ALLOWED_SPLITS)
        elif column in feature_set:
            role = "feature"
            allowed = [0, 1]
        elif column == TARGET_COLUMN:
            role = "target"
            allowed = None
        elif column == ORIGIN_COLUMN:
            role = "metadata"
            allowed = ["synthetic"]
        else:
            role = "unknown"
            allowed = None
        records.append(
            {
                "name": column,
                "role": role,
                "dtype": str(df[column].dtype),
                "nullable": bool(df[column].isna().any()),
                "allowed_values": allowed,
            }
        )
    return records


def _symptom_records(bundle: DatasetBundle) -> list[dict[str, Any]]:
    symptoms = bundle.catalogs.symptoms
    records: list[dict[str, Any]] = []
    for row in symptoms.sort_values("variable").itertuples(index=False):
        records.append(
            {
                "variable": str(row.variable),
                "symptom_original_zenodo": str(row.symptom_original_zenodo),
                "symptom_es": str(row.symptom_es),
                "fault_class": str(row.fault_class),
                "system": str(row.system),
                "source_note": str(row.source_note),
            }
        )
    return records


def _split_records(df: pd.DataFrame, class_names: tuple[str, ...]) -> dict[str, Any]:
    totals = {split: int((df[SPLIT_COLUMN] == split).sum()) for split in ALLOWED_SPLITS}
    crosstab = pd.crosstab(df[TARGET_COLUMN], df[SPLIT_COLUMN])
    by_class: dict[str, dict[str, int]] = {}
    for class_name in class_names:
        by_class[class_name] = {
            split: int(crosstab.loc[class_name, split])
            if class_name in crosstab.index and split in crosstab.columns
            else 0
            for split in ALLOWED_SPLITS
        }
    return {"totals": totals, "by_class": by_class}


def _dataset_record(bundle: DatasetBundle, paths: ProjectPaths) -> dict[str, Any]:
    dataset = bundle.dataset
    return {
        "path": _relative(paths.dataset_path, paths.root),
        "rows": int(len(dataset)),
        "columns": int(len(dataset.columns)),
        "feature_count": len(bundle.catalogs.feature_columns),
        "class_count": len(bundle.catalogs.class_names),
        "target": TARGET_COLUMN,
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": list(bundle.catalogs.feature_columns),
        "encoding": DATA_ENCODING,
        "size_bytes": paths.dataset_path.stat().st_size,
        "sha256": sha256_file(paths.dataset_path),
    }


def build_manifest(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Construye el manifiesto completo a partir de los archivos actuales."""

    resolved = paths or ProjectPaths()
    bundle = load_bundle(resolved)
    report = validate_dataset(bundle.dataset, bundle.catalogs)
    report.raise_if_errors("dataset para manifiesto")

    root = resolved.root
    originals = [
        _file_entry(root / DATASET_FILENAME, root, "dataset_original"),
        _file_entry(root / FAULTS_FILENAME, root, "catalogo_averias_original"),
        _file_entry(root / SYMPTOMS_FILENAME, root, "catalogo_sintomas_original"),
    ]
    raw_copies = [
        _file_entry(resolved.dataset_path, root, "dataset_raw"),
        _file_entry(resolved.faults_path, root, "catalogo_averias_raw"),
        _file_entry(resolved.symptoms_path, root, "catalogo_sintomas_raw"),
    ]

    originals_by_role = {entry["role"]: entry for entry in originals}
    copies_by_role = {entry["role"]: entry for entry in raw_copies}
    pairs = (
        ("dataset_original", "dataset_raw"),
        ("catalogo_averias_original", "catalogo_averias_raw"),
        ("catalogo_sintomas_original", "catalogo_sintomas_raw"),
    )
    for original_role, copy_role in pairs:
        if originals_by_role[original_role]["sha256"] != copies_by_role[copy_role]["sha256"]:
            raise ManifestError(
                f"La copia {copy_role} no es idéntica al original {original_role}"
            )

    generator_path = root / GENERATOR_FILENAME
    methodology_path = root / METHODOLOGY_FILENAME
    provenance: dict[str, Any] = {
        "source_name": SOURCE_NAME,
        "source_doi": SOURCE_DOI,
        "source_url": SOURCE_URL,
        "generation_seed": GENERATION_SEED,
        "data_origin": "synthetic",
        "notes": [
            "El dataset es sintético; no representa diagnósticos reales.",
            "Los catálogos conservan los nombres originales de Zenodo.",
            "Las traducciones al español son etiquetas de interfaz.",
        ],
    }
    if generator_path.exists():
        provenance["generator"] = _file_entry(generator_path, root, "generador")
    if methodology_path.exists():
        provenance["methodology"] = _file_entry(methodology_path, root, "metodologia")

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project": "Sistema inteligente de diagnóstico automotriz",
        "stage": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "source": {
            "name": SOURCE_NAME,
            "doi": SOURCE_DOI,
            "url": SOURCE_URL,
            "data_origin": "synthetic",
            "generation_seed": GENERATION_SEED,
        },
        "files": {"originals": originals, "raw_copies": raw_copies},
        "provenance": provenance,
        "dataset": _dataset_record(bundle, resolved),
        "schema": _schema_records(bundle.dataset, bundle.catalogs.feature_columns),
        "classes": _class_records(bundle.dataset, bundle.catalogs.class_names),
        "symptoms": _symptom_records(bundle),
        "anchors": anchor_mapping_as_dict(bundle.catalogs),
        "splits": _split_records(bundle.dataset, bundle.catalogs.class_names),
        "quality": summarize_patterns(bundle.dataset, bundle.catalogs),
        "q_learning_state": state_space_summary(),
        "validation": report.summary(),
    }


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Escribe el manifiesto en JSON UTF-8 con formato legible."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")
    return destination


def load_manifest(path: str | Path) -> dict[str, Any]:
    return load_manifest_file(path)


def verify_manifest(
    manifest: Mapping[str, Any],
    paths: ProjectPaths | None = None,
) -> ValidationReport:
    """Verifica hashes, esquema y metadatos contra los archivos actuales."""

    resolved = paths or ProjectPaths()
    return validate_manifest(
        manifest,
        paths=resolved,
        dataset=load_raw_dataset(resolved),
        catalogs=load_catalogs(resolved),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Construye o verifica el manifiesto de integridad del dataset."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verifica el manifiesto existente en lugar de reconstruirlo.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta de salida del manifiesto (por defecto data/metadata/manifest_integridad.json).",
    )
    args = parser.parse_args(argv)

    paths = ProjectPaths()
    if args.check:
        manifest = load_manifest(paths.manifest_path)
        report = verify_manifest(manifest, paths)
        print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
        return 0 if report.ok else 1

    manifest = build_manifest(paths)
    output = args.output or paths.manifest_path
    write_manifest(manifest, output)
    print(f"Manifiesto escrito en: {output}")
    print(
        f"Filas={manifest['dataset']['rows']}, "
        f"features={manifest['dataset']['feature_count']}, "
        f"clases={manifest['dataset']['class_count']}, "
        f"errores={manifest['validation']['error_count']}, "
        f"advertencias={manifest['validation']['warning_count']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
