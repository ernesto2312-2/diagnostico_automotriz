"""Validación estricta del dataset, de la matriz de características y del manifiesto.

El validador acumula todos los problemas encontrados y solo lanza una excepción
cuando se le pide explícitamente. Así se pueden mostrar varios errores a la vez
en lugar de detenerse en el primero.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .catalogs import (
    ALLOWED_SPLITS,
    EXPECTED_CLASS_COUNT,
    EXPECTED_DATA_ORIGIN,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_PER_CLASS_SPLIT_COUNTS,
    EXPECTED_ROWS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_PER_CLASS,
    ID_COLUMN,
    METADATA_COLUMNS,
    ORIGIN_COLUMN,
    PROTECTED_COLUMNS,
    SPLIT_COLUMN,
    TARGET_COLUMN,
    CatalogData,
    FeatureSchemaError,
    assert_feature_columns_safe,
)
from .loader import ProjectPaths, load_catalogs, load_raw_dataset


CASE_ID_PATTERN = re.compile(r"^CASE-\d{2}-\d{3}$")


class DatasetValidationError(ValueError):
    """El dataset o el manifiesto no cumplen el contrato."""

    def __init__(self, message: str, report: "ValidationReport") -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"
    column: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
        }
        if self.column is not None:
            result["column"] = self.column
        return result


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(
        self,
        code: str,
        message: str,
        *,
        severity: str = "error",
        column: str | None = None,
    ) -> None:
        if severity not in {"error", "warning"}:
            raise ValueError(f"Severidad inválida: {severity!r}")
        self.issues.append(
            ValidationIssue(code=code, message=message, severity=severity, column=column)
        )

    def error(self, code: str, message: str, *, column: str | None = None) -> None:
        self.add(code, message, severity="error", column=column)

    def warning(self, code: str, message: str, *, column: str | None = None) -> None:
        self.add(code, message, severity="warning", column=column)

    def raise_if_errors(self, context: str = "dataset") -> None:
        if self.errors:
            details = "\n".join(
                f"- [{issue.code}] {issue.message}" for issue in self.errors
            )
            raise DatasetValidationError(
                f"Validación fallida para {context}. Errores:\n{details}", self
            )

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [issue.as_dict() for issue in self.errors],
            "warnings": [issue.as_dict() for issue in self.warnings],
        }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_string_series(series: pd.Series) -> bool:
    return bool(pd.api.types.is_string_dtype(series.dtype))


def _expected_schema(feature_columns: Iterable[str]) -> list[str]:
    return [ID_COLUMN, SPLIT_COLUMN, *feature_columns, TARGET_COLUMN, ORIGIN_COLUMN]


def _check_schema(
    df: pd.DataFrame,
    catalogs: CatalogData,
    report: ValidationReport,
) -> bool:
    expected = _expected_schema(catalogs.feature_columns)
    actual = list(df.columns)
    missing = [column for column in expected if column not in actual]
    extra = [column for column in actual if column not in expected]

    if missing:
        report.error("schema.missing_columns", f"Faltan columnas: {missing}")
    if extra:
        report.error("schema.extra_columns", f"Columnas inesperadas: {extra}")
    if not missing and not extra and actual != expected:
        report.error(
            "schema.column_order",
            "El orden de columnas no coincide con el esquema canónico. "
            f"Esperado={expected}, actual={actual}",
        )
    return not missing and not extra


def _check_dtypes(df: pd.DataFrame, catalogs: CatalogData, report: ValidationReport) -> None:
    for column in (ID_COLUMN, SPLIT_COLUMN, TARGET_COLUMN, ORIGIN_COLUMN):
        if column in df.columns and not _is_string_series(df[column]):
            report.error(
                "dtype.metadata",
                f"La columna {column!r} debe ser textual y es {df[column].dtype}",
                column=column,
            )

    for column in catalogs.feature_columns:
        if column not in df.columns:
            continue
        series = df[column]
        if not pd.api.types.is_integer_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
            report.error(
                "dtype.feature",
                f"La característica {column!r} debe ser entera binaria y es {series.dtype}",
                column=column,
            )


def _check_nulls(df: pd.DataFrame, report: ValidationReport) -> None:
    null_counts = df.isna().sum()
    for column, count in null_counts.items():
        if int(count) > 0:
            report.error(
                "data.null",
                f"La columna {column!r} tiene {int(count)} valores nulos",
                column=str(column),
            )


def _check_features(df: pd.DataFrame, catalogs: CatalogData, report: ValidationReport) -> None:
    try:
        assert_feature_columns_safe(catalogs.feature_columns)
    except FeatureSchemaError as exc:
        report.error("features.schema", str(exc))
        return

    if len(catalogs.feature_columns) != EXPECTED_FEATURE_COUNT:
        report.error(
            "features.count",
            f"Se esperaban {EXPECTED_FEATURE_COUNT} características y hay "
            f"{len(catalogs.feature_columns)}",
        )

    protected = sorted(set(catalogs.feature_columns) & set(PROTECTED_COLUMNS))
    if protected:
        report.error(
            "features.metadata_leak",
            f"Columnas de metadatos dentro de las características: {protected}",
        )

    for column in catalogs.feature_columns:
        if column not in df.columns:
            continue
        series = df[column]
        invalid_mask = ~series.isin([0, 1])
        if invalid_mask.any():
            invalid = sorted(pd.unique(series[invalid_mask].dropna()).tolist())
            report.error(
                "features.non_binary",
                f"La característica {column!r} contiene valores fuera de {{0,1}}: {invalid}",
                column=column,
            )


def _check_identifiers(df: pd.DataFrame, report: ValidationReport) -> None:
    if ID_COLUMN not in df.columns:
        return
    series = df[ID_COLUMN]
    if series.isna().any():
        report.error("id.null", "case_id contiene valores nulos", column=ID_COLUMN)
    if series.duplicated().any():
        duplicated = series[series.duplicated()].astype(str).head(10).tolist()
        report.error(
            "id.duplicated",
            f"case_id debe ser único; ejemplos duplicados: {duplicated}",
            column=ID_COLUMN,
        )
    invalid = series[~series.astype(str).str.match(CASE_ID_PATTERN)]
    if len(invalid) > 0:
        report.error(
            "id.format",
            f"case_id no sigue el formato CASE-XX-NNN; ejemplos: {invalid.astype(str).head(5).tolist()}",
            column=ID_COLUMN,
        )
    report.warning(
        "id.class_hint",
        "case_id incluye un prefijo que codifica la clase; es un identificador, "
        "no una característica predictora.",
        column=ID_COLUMN,
    )


def _check_target(df: pd.DataFrame, catalogs: CatalogData, report: ValidationReport) -> None:
    if TARGET_COLUMN not in df.columns:
        return
    series = df[TARGET_COLUMN]
    if series.isna().any():
        report.error("target.null", "diagnosis contiene valores nulos", column=TARGET_COLUMN)
    observed = set(series.dropna().astype(str))
    expected = set(catalogs.class_names)
    if observed != expected:
        report.error(
            "target.classes",
            "Las clases del dataset no coinciden con el catálogo. "
            f"Faltan={sorted(expected - observed)}, sobran={sorted(observed - expected)}",
            column=TARGET_COLUMN,
        )
    if len(observed) != EXPECTED_CLASS_COUNT:
        report.error(
            "target.class_count",
            f"Se esperaban {EXPECTED_CLASS_COUNT} clases y hay {len(observed)}",
            column=TARGET_COLUMN,
        )


def _check_class_counts(df: pd.DataFrame, report: ValidationReport) -> None:
    if TARGET_COLUMN not in df.columns:
        return
    counts = df[TARGET_COLUMN].value_counts()
    bad = {
        str(cls): int(count)
        for cls, count in counts.items()
        if int(count) != EXPECTED_TOTAL_PER_CLASS
    }
    if bad:
        report.error(
            "target.balance",
            f"Cada clase debe tener {EXPECTED_TOTAL_PER_CLASS} casos; conteos incorrectos={bad}",
            column=TARGET_COLUMN,
        )


def _check_splits(df: pd.DataFrame, report: ValidationReport) -> None:
    if SPLIT_COLUMN not in df.columns:
        return
    series = df[SPLIT_COLUMN]
    if series.isna().any():
        report.error("split.null", "split contiene valores nulos", column=SPLIT_COLUMN)

    observed_values = set(series.dropna().astype(str))
    invalid = sorted(observed_values - set(ALLOWED_SPLITS))
    if invalid:
        report.error(
            "split.values",
            f"Valores de split no permitidos: {invalid}. Permitidos={list(ALLOWED_SPLITS)}",
            column=SPLIT_COLUMN,
        )

    counts = series.value_counts().to_dict()
    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        actual = int(counts.get(split, 0))
        if actual != expected:
            report.error(
                "split.count",
                f"El split {split!r} debe tener {expected} filas y tiene {actual}",
                column=SPLIT_COLUMN,
            )

    if TARGET_COLUMN in df.columns:
        crosstab = pd.crosstab(df[TARGET_COLUMN], df[SPLIT_COLUMN])
        for split, expected in EXPECTED_PER_CLASS_SPLIT_COUNTS.items():
            if split not in crosstab.columns:
                report.error(
                    "split.class_count",
                    f"No existe el split {split!r} en la tabla por clase",
                    column=SPLIT_COLUMN,
                )
                continue
            bad = {
                str(cls): int(value)
                for cls, value in crosstab[split].items()
                if int(value) != expected
            }
            if bad:
                report.error(
                    "split.class_count",
                    f"Cada clase debe tener {expected} casos en {split!r}; incorrectos={bad}",
                    column=SPLIT_COLUMN,
                )

        if ID_COLUMN in df.columns:
            split_ids = {
                split: set(df.loc[df[SPLIT_COLUMN] == split, ID_COLUMN].astype(str))
                for split in ALLOWED_SPLITS
            }
            for i, first in enumerate(ALLOWED_SPLITS):
                for second in ALLOWED_SPLITS[i + 1 :]:
                    overlap = split_ids[first] & split_ids[second]
                    if overlap:
                        report.error(
                            "split.overlap",
                            f"Hay {len(overlap)} case_id compartidos entre {first!r} y {second!r}",
                            column=ID_COLUMN,
                        )


def _check_origin(df: pd.DataFrame, report: ValidationReport) -> None:
    if ORIGIN_COLUMN not in df.columns:
        return
    values = set(df[ORIGIN_COLUMN].dropna().astype(str))
    if values != {EXPECTED_DATA_ORIGIN}:
        report.error(
            "origin.value",
            f"data_origin debe ser siempre {EXPECTED_DATA_ORIGIN!r}; encontrado={sorted(values)}",
            column=ORIGIN_COLUMN,
        )


def _check_anchors(catalogs: CatalogData, report: ValidationReport) -> None:
    if len(catalogs.anchors) != EXPECTED_CLASS_COUNT:
        report.error(
            "anchors.class_count",
            f"Se esperaban {EXPECTED_CLASS_COUNT} clases con anclas y hay {len(catalogs.anchors)}",
        )
    used: list[str] = []
    for diagnosis, pair in catalogs.anchors.items():
        if len(pair.variables) != 2 or pair.variable_1 == pair.variable_2:
            report.error(
                "anchors.pair",
                f"La clase {diagnosis!r} no tiene exactamente dos anclas distintas: {pair.variables}",
            )
        used.extend(pair.variables)
    if len(used) != len(set(used)):
        duplicates = sorted({variable for variable in used if used.count(variable) > 1})
        report.error("anchors.shared", f"Anclas compartidas entre clases: {duplicates}")
    missing = sorted(set(catalogs.feature_columns) - set(used))
    if missing:
        report.error("anchors.coverage", f"Síntomas sin ancla asignada: {missing}")


def summarize_patterns(df: pd.DataFrame, catalogs: CatalogData) -> dict[str, int]:
    """Resume duplicados de patrón sin lanzar errores (útil también para el manifiesto)."""

    features = list(catalogs.feature_columns)
    if any(column not in df.columns for column in features):
        return {}

    pattern = pd.Series(
        [tuple(row) for row in df[features].to_numpy().tolist()],
        index=df.index,
        dtype=object,
    )
    summary = {
        "unique_symptom_patterns": int(pattern.nunique(dropna=False)),
        "duplicate_pattern_rows": int(pattern.duplicated(keep="first").sum()),
        "full_duplicate_rows": int(df.duplicated().sum()),
        "cross_split_patterns": 0,
        "conflicting_label_patterns": 0,
    }
    if SPLIT_COLUMN in df.columns:
        frame = df.assign(_pattern=pattern)
        pattern_splits = frame.groupby("_pattern")[SPLIT_COLUMN].nunique()
        summary["cross_split_patterns"] = int((pattern_splits > 1).sum())
    if TARGET_COLUMN in df.columns:
        frame = df.assign(_pattern=pattern)
        pattern_classes = frame.groupby("_pattern")[TARGET_COLUMN].nunique()
        summary["conflicting_label_patterns"] = int((pattern_classes > 1).sum())
    return summary


def _check_duplicates(df: pd.DataFrame, catalogs: CatalogData, report: ValidationReport) -> None:
    summary = summarize_patterns(df, catalogs)
    if not summary:
        return

    report.warning(
        "duplicates.patterns",
        f"Hay {summary['unique_symptom_patterns']} patrones únicos de síntomas; "
        f"{summary['duplicate_pattern_rows']} filas repiten un patrón anterior.",
    )
    if summary["cross_split_patterns"]:
        report.warning(
            "duplicates.cross_split",
            f"{summary['cross_split_patterns']} patrones de síntomas aparecen en más de un split; "
            "el test no es completamente independiente a nivel de patrón.",
        )
    if summary["conflicting_label_patterns"]:
        report.warning(
            "duplicates.conflicting_labels",
            f"{summary['conflicting_label_patterns']} patrones de síntomas aparecen asociados a más de una clase.",
        )
    if summary["full_duplicate_rows"]:
        report.warning(
            "duplicates.full_rows",
            f"Hay {summary['full_duplicate_rows']} filas duplicadas exactas (todas las columnas).",
        )


def validate_dataset(
    df: pd.DataFrame,
    catalogs: CatalogData,
    *,
    expected_rows: int = EXPECTED_ROWS,
) -> ValidationReport:
    """Valida esquema, tipos, valores, clases, identificadores y particiones."""

    report = ValidationReport()
    if not isinstance(df, pd.DataFrame):
        report.error("dataset.type", f"Se esperaba un DataFrame y se recibió {type(df)!r}")
        return report

    if int(len(df)) != expected_rows:
        report.error(
            "dataset.rows",
            f"Se esperaban {expected_rows} filas y hay {len(df)}",
        )

    duplicated_columns = df.columns[df.columns.duplicated()].tolist()
    if duplicated_columns:
        report.error("schema.duplicate_columns", f"Columnas duplicadas: {duplicated_columns}")
        return report

    complete_schema = _check_schema(df, catalogs, report)
    _check_dtypes(df, catalogs, report)
    _check_nulls(df, report)
    _check_features(df, catalogs, report)
    _check_identifiers(df, report)
    _check_target(df, catalogs, report)
    _check_class_counts(df, report)
    _check_splits(df, report)
    _check_origin(df, report)
    _check_anchors(catalogs, report)
    _check_duplicates(df, catalogs, report)

    if not complete_schema:
        report.warning(
            "schema.incomplete",
            "Algunas comprobaciones dependen de columnas ausentes; revise los errores de esquema.",
        )
    return report


def validate_feature_matrix(
    X: pd.DataFrame | np.ndarray,
    feature_columns: Iterable[str],
) -> ValidationReport:
    """Valida que una matriz contenga solo las 30 características binarias."""

    report = ValidationReport()
    columns = list(feature_columns)
    try:
        assert_feature_columns_safe(columns)
    except FeatureSchemaError as exc:
        report.error("features.schema", str(exc))
        return report

    if isinstance(X, pd.DataFrame):
        if list(X.columns) != columns:
            report.error(
                "features.columns",
                f"Las columnas de X no coinciden con el contrato. Esperado={columns}, actual={list(X.columns)}",
            )
        if X.isna().any().any():
            report.error("features.null", "X contiene valores nulos")
        array = X.to_numpy()
    else:
        array = np.asarray(X)
        if array.ndim != 2:
            report.error("features.shape", f"X debe ser 2D y tiene {array.ndim} dimensiones")
            return report
        if array.shape[1] != len(columns):
            report.error(
                "features.shape",
                f"X debe tener {len(columns)} columnas y tiene {array.shape[1]}",
            )

    if array.size and not np.issubdtype(array.dtype, np.number):
        report.error("features.dtype", f"X debe ser numérico y es {array.dtype}")
    elif array.size:
        if np.isnan(array.astype(float)).any():
            report.error("features.null", "X contiene valores nulos")
        unique_values = set(np.unique(array).tolist())
        if not unique_values.issubset({0, 1}):
            report.error(
                "features.non_binary",
                f"X contiene valores fuera de {{0,1}}: {sorted(unique_values)}",
            )
    return report


def _file_entry_check(
    entry: Mapping[str, Any],
    *,
    root: Path,
    report: ValidationReport,
    label: str,
) -> None:
    path_value = entry.get("path")
    if not path_value:
        report.error("manifest.file_path", f"Entrada sin ruta en {label}: {entry!r}")
        return
    path = root / str(path_value)
    if not path.exists():
        report.error("manifest.file_missing", f"No existe el archivo {path} ({label})")
        return
    expected_hash = entry.get("sha256")
    actual_hash = sha256_file(path)
    if expected_hash != actual_hash:
        report.error(
            "manifest.hash",
            f"Hash incorrecto para {path} ({label}). Esperado={expected_hash}, actual={actual_hash}",
        )
    expected_size = entry.get("size_bytes")
    if expected_size is not None and int(expected_size) != path.stat().st_size:
        report.error(
            "manifest.size",
            f"Tamaño incorrecto para {path} ({label}). "
            f"Esperado={expected_size}, actual={path.stat().st_size}",
        )


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    paths: ProjectPaths | None = None,
    dataset: pd.DataFrame | None = None,
    catalogs: CatalogData | None = None,
) -> ValidationReport:
    """Comprueba hashes, esquema, clases, síntomas y particiones del manifiesto."""

    report = ValidationReport()
    required_keys = {
        "schema_version",
        "project",
        "stage",
        "created_utc",
        "files",
        "dataset",
        "classes",
        "symptoms",
        "anchors",
        "splits",
        "quality",
        "q_learning_state",
        "validation",
    }
    missing_keys = sorted(required_keys - set(manifest))
    if missing_keys:
        report.error("manifest.keys", f"Faltan claves en el manifiesto: {missing_keys}")
        return report

    resolved_paths = paths or ProjectPaths()
    root = resolved_paths.root

    files = manifest.get("files", {})
    for group in ("originals", "raw_copies"):
        entries = files.get(group, [])
        if not isinstance(entries, list) or not entries:
            report.error("manifest.files", f"El grupo {group!r} está vacío o no es una lista")
            continue
        for entry in entries:
            _file_entry_check(entry, root=root, report=report, label=group)

    dataset_info = manifest["dataset"]
    actual_dataset = dataset if dataset is not None else load_raw_dataset(resolved_paths)
    actual_catalogs = catalogs if catalogs is not None else load_catalogs(resolved_paths)

    dataset_report = validate_dataset(actual_dataset, actual_catalogs)
    for issue in dataset_report.errors:
        report.error("manifest.dataset_invalid", f"Dataset inválido: {issue.message}")

    actual_hash = sha256_file(resolved_paths.dataset_path)
    if dataset_info.get("sha256") != actual_hash:
        report.error(
            "manifest.dataset_hash",
            "El hash del dataset no coincide con el manifiesto. "
            f"Esperado={dataset_info.get('sha256')}, actual={actual_hash}",
        )
    for key, actual in (
        ("rows", len(actual_dataset)),
        ("columns", len(actual_dataset.columns)),
        ("feature_count", len(actual_catalogs.feature_columns)),
        ("class_count", len(actual_catalogs.class_names)),
    ):
        if int(dataset_info.get(key, -1)) != int(actual):
            report.error(
                "manifest.dataset_shape",
                f"dataset.{key} no coincide. Manifiesto={dataset_info.get(key)}, actual={actual}",
            )

    manifest_classes = {item.get("name") for item in manifest.get("classes", [])}
    if manifest_classes != set(actual_catalogs.class_names):
        report.error(
            "manifest.classes",
            "Las clases del manifiesto no coinciden con el catálogo. "
            f"Faltan={sorted(set(actual_catalogs.class_names) - manifest_classes)}, "
            f"sobran={sorted(manifest_classes - set(actual_catalogs.class_names))}",
        )

    manifest_symptoms = {item.get("variable") for item in manifest.get("symptoms", [])}
    if manifest_symptoms != set(actual_catalogs.feature_columns):
        report.error(
            "manifest.symptoms",
            "Las variables del manifiesto no coinciden con el catálogo de síntomas.",
        )

    manifest_anchors = manifest.get("anchors", {})
    if set(manifest_anchors) != set(actual_catalogs.class_names):
        report.error("manifest.anchors", "Las clases con anclas no coinciden con el catálogo.")
    else:
        for diagnosis, pair in actual_catalogs.anchors.items():
            entry = manifest_anchors.get(diagnosis, {})
            if set(entry.get("variables", [])) != set(pair.variables):
                report.error(
                    "manifest.anchors",
                    f"Anclas incorrectas para {diagnosis!r}. "
                    f"Manifiesto={entry}, catálogo={pair.variables}",
                )

    actual_totals = actual_dataset[SPLIT_COLUMN].value_counts().to_dict()
    manifest_totals = manifest.get("splits", {}).get("totals", {})
    for split, expected in actual_totals.items():
        if int(manifest_totals.get(split, -1)) != int(expected):
            report.error(
                "manifest.splits",
                f"Total del split {split!r} incorrecto. "
                f"Manifiesto={manifest_totals.get(split)}, actual={expected}",
            )

    q_state = manifest.get("q_learning_state", {})
    if int(q_state.get("symptom_states", -1)) != 2**EXPECTED_FEATURE_COUNT:
        report.error(
            "manifest.q_state",
            "El manifiesto debe declarar 2^30 estados de síntomas para Q-Learning.",
        )
    if int(q_state.get("max_tests", -1)) != 3:
        report.error("manifest.q_state", "El manifiesto debe declarar un máximo de 3 pruebas.")
    if int(q_state.get("actions", -1)) != 30:
        report.error("manifest.q_state", "El manifiesto debe declarar 30 acciones.")

    if manifest.get("validation", {}).get("error_count", 0) != 0:
        report.error("manifest.validation", "El manifiesto declara errores de validación.")
    return report


def load_manifest_file(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"No existe el manifiesto: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("El manifiesto debe ser un objeto JSON")
    return data
