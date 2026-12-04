"""Catálogos y contrato de datos del proyecto.

Este módulo no lee archivos: recibe los DataFrames de los catálogos y construye
un contrato explícito e independiente del orden de las filas. La lectura de CSV
vive en :mod:`src.data.loader`.

Decisiones clave:
- Las 30 variables de síntoma se ordenan de forma determinista por su nombre.
- El mapeo avería -> síntomas ancla se construye por contenido (clase + nombre
  original del síntoma), nunca por posición de fila.
- ``case_id``, ``split``, ``diagnosis`` y ``data_origin`` son metadatos y no
  pueden formar parte de la matriz de características.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd


ID_COLUMN = "case_id"
SPLIT_COLUMN = "split"
TARGET_COLUMN = "diagnosis"
ORIGIN_COLUMN = "data_origin"

METADATA_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    SPLIT_COLUMN,
    TARGET_COLUMN,
    ORIGIN_COLUMN,
)
PROTECTED_COLUMNS: tuple[str, ...] = METADATA_COLUMNS

ALLOWED_SPLITS: tuple[str, ...] = ("train", "validation", "test")
EXPECTED_DATA_ORIGIN = "synthetic"
GENERATION_SEED = 20261122

EXPECTED_ROWS = 1_500
EXPECTED_CLASS_COUNT = 15
EXPECTED_FEATURE_COUNT = 30
EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 1_050,
    "validation": 225,
    "test": 225,
}
EXPECTED_PER_CLASS_SPLIT_COUNTS: dict[str, int] = {
    "train": 70,
    "validation": 15,
    "test": 15,
}
EXPECTED_TOTAL_PER_CLASS = 100

FEATURE_NAME_PATTERN = re.compile(r"^s(?P<number>\d{2})_(?P<suffix>[ab])$")

FAULT_CATALOG_COLUMNS: tuple[str, ...] = (
    "diagnosis",
    "system",
    "symptom_1_original",
    "symptom_2_original",
    "zenodo_subcategory",
)
SYMPTOM_CATALOG_COLUMNS: tuple[str, ...] = (
    "variable",
    "symptom_original_zenodo",
    "symptom_es",
    "fault_class",
    "system",
    "source_note",
)


class CatalogError(ValueError):
    """Los catálogos no cumplen el contrato esperado."""


class FeatureSchemaError(ValueError):
    """La lista de características no es segura o no tiene el esquema esperado."""


@dataclass(frozen=True)
class AnchorPair:
    """Par de síntomas ancla de una avería."""

    diagnosis: str
    variable_1: str
    original_1: str
    variable_2: str
    original_2: str

    @property
    def variables(self) -> tuple[str, str]:
        return (self.variable_1, self.variable_2)

    @property
    def originals(self) -> tuple[str, str]:
        return (self.original_1, self.original_2)

    def as_dict(self) -> dict[str, object]:
        return {
            "diagnosis": self.diagnosis,
            "variable_1": self.variable_1,
            "original_1": self.original_1,
            "variable_2": self.variable_2,
            "original_2": self.original_2,
            "variables": list(self.variables),
        }


@dataclass(frozen=True)
class CatalogData:
    """Contrato derivado de los dos catálogos."""

    faults: pd.DataFrame
    symptoms: pd.DataFrame
    feature_columns: tuple[str, ...]
    class_names: tuple[str, ...]
    anchors: Mapping[str, AnchorPair]

    @property
    def feature_count(self) -> int:
        return len(self.feature_columns)

    @property
    def class_count(self) -> int:
        return len(self.class_names)

    def anchor_for(self, diagnosis: str) -> AnchorPair:
        try:
            return self.anchors[diagnosis]
        except KeyError as exc:
            raise CatalogError(f"No hay anclas para la clase {diagnosis!r}") from exc

    def anchor_variables(self) -> dict[str, tuple[str, str]]:
        return {cls: pair.variables for cls, pair in self.anchors.items()}


def _require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise CatalogError(f"Faltan columnas en {name}: {missing}")


def _require_no_nulls(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    null_columns = [column for column in columns if frame[column].isna().any()]
    if null_columns:
        raise CatalogError(f"Valores nulos en {name}: {null_columns}")


def build_anchor_mapping(
    faults: pd.DataFrame,
    symptoms: pd.DataFrame,
) -> dict[str, AnchorPair]:
    """Construye el mapeo avería -> anclas por contenido, no por posición.

    Para cada avería se usan ``symptom_1_original`` y ``symptom_2_original``
    del catálogo de averías y se buscan las filas del catálogo de síntomas que
    coinciden en ``fault_class`` y ``symptom_original_zenodo``. Así, reordenar
    cualquiera de los dos catálogos no cambia el resultado.
    """

    _require_columns(faults, FAULT_CATALOG_COLUMNS, "catalogo_averias")
    _require_columns(symptoms, SYMPTOM_CATALOG_COLUMNS, "catalogo_sintomas")
    _require_no_nulls(faults, FAULT_CATALOG_COLUMNS, "catalogo_averias")
    _require_no_nulls(symptoms, SYMPTOM_CATALOG_COLUMNS, "catalogo_sintomas")

    if faults[TARGET_COLUMN].duplicated().any():
        duplicated = faults.loc[faults[TARGET_COLUMN].duplicated(), TARGET_COLUMN].tolist()
        raise CatalogError(f"Clases duplicadas en catalogo_averias: {duplicated}")

    if symptoms["variable"].duplicated().any():
        duplicated = symptoms.loc[symptoms["variable"].duplicated(), "variable"].tolist()
        raise CatalogError(f"Variables duplicadas en catalogo_sintomas: {duplicated}")

    class_names = tuple(sorted(faults[TARGET_COLUMN].astype(str).tolist()))
    known_classes = set(class_names)
    symptom_classes = set(symptoms["fault_class"].astype(str))
    unknown = sorted(symptom_classes - known_classes)
    if unknown:
        raise CatalogError(f"Síntomas asociados a clases desconocidas: {unknown}")

    per_class = symptoms.groupby("fault_class", sort=False).size()
    bad_counts = {
        str(cls): int(count)
        for cls, count in per_class.items()
        if int(count) != 2
    }
    missing_classes = sorted(known_classes - set(per_class.index.astype(str)))
    if bad_counts or missing_classes:
        raise CatalogError(
            "Cada avería debe tener exactamente dos síntomas en el catálogo. "
            f"Conteos incorrectos={bad_counts}, clases sin síntomas={missing_classes}"
        )

    anchors: dict[str, AnchorPair] = {}
    used_variables: list[str] = []
    for diagnosis in class_names:
        fault_rows = faults[faults[TARGET_COLUMN].astype(str) == diagnosis]
        if len(fault_rows) != 1:
            raise CatalogError(f"La clase {diagnosis!r} no aparece exactamente una vez")
        fault_row = fault_rows.iloc[0]
        class_symptoms = symptoms[symptoms["fault_class"].astype(str) == diagnosis]

        resolved: list[tuple[str, str]] = []
        for original in (fault_row["symptom_1_original"], fault_row["symptom_2_original"]):
            matches = class_symptoms[
                class_symptoms["symptom_original_zenodo"].astype(str) == str(original)
            ]
            if len(matches) != 1:
                raise CatalogError(
                    f"No se pudo resolver el síntoma {original!r} de la clase "
                    f"{diagnosis!r}: coincidencias={len(matches)}"
                )
            resolved.append(
                (str(matches.iloc[0]["variable"]), str(matches.iloc[0]["symptom_original_zenodo"]))
            )

        variable_1, original_1 = resolved[0]
        variable_2, original_2 = resolved[1]
        if variable_1 == variable_2:
            raise CatalogError(f"La clase {diagnosis!r} tiene el mismo ancla dos veces")
        used_variables.extend([variable_1, variable_2])
        anchors[diagnosis] = AnchorPair(
            diagnosis=diagnosis,
            variable_1=variable_1,
            original_1=original_1,
            variable_2=variable_2,
            original_2=original_2,
        )

    if len(used_variables) != len(set(used_variables)):
        duplicates = sorted({v for v in used_variables if used_variables.count(v) > 1})
        raise CatalogError(f"Un síntoma ancla pertenece a más de una clase: {duplicates}")

    return anchors


def build_catalogs(faults: pd.DataFrame, symptoms: pd.DataFrame) -> CatalogData:
    """Valida y empaqueta los catálogos en un contrato inmutable."""

    anchors = build_anchor_mapping(faults, symptoms)

    feature_columns = tuple(sorted(symptoms["variable"].astype(str).tolist()))
    assert_feature_columns_safe(feature_columns)

    class_names = tuple(sorted(faults[TARGET_COLUMN].astype(str).tolist()))
    if len(class_names) != EXPECTED_CLASS_COUNT:
        raise CatalogError(
            f"Se esperaban {EXPECTED_CLASS_COUNT} clases y hay {len(class_names)}"
        )

    anchor_variables = {variable for pair in anchors.values() for variable in pair.variables}
    missing_anchors = sorted(set(feature_columns) - anchor_variables)
    extra_anchors = sorted(anchor_variables - set(feature_columns))
    if missing_anchors or extra_anchors:
        raise CatalogError(
            "El mapeo de anclas no cubre exactamente las 30 variables. "
            f"Sin ancla={missing_anchors}, anclas desconocidas={extra_anchors}"
        )

    return CatalogData(
        faults=faults.copy().reset_index(drop=True),
        symptoms=symptoms.copy().reset_index(drop=True),
        feature_columns=feature_columns,
        class_names=class_names,
        anchors=anchors,
    )


def assert_feature_columns_safe(feature_columns: Iterable[str]) -> None:
    """Impide que metadatos o nombres inválidos entren como características."""

    columns = list(feature_columns)
    if len(columns) != len(set(columns)):
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        raise FeatureSchemaError(f"Columnas de características duplicadas: {duplicates}")

    protected = sorted(set(columns) & set(PROTECTED_COLUMNS))
    if protected:
        raise FeatureSchemaError(
            "Las columnas de metadatos no pueden usarse como características: "
            f"{protected}"
        )

    if len(columns) != EXPECTED_FEATURE_COUNT:
        raise FeatureSchemaError(
            f"Se esperaban {EXPECTED_FEATURE_COUNT} características y hay {len(columns)}"
        )

    invalid = [column for column in columns if not FEATURE_NAME_PATTERN.fullmatch(str(column))]
    if invalid:
        raise FeatureSchemaError(f"Nombres de característica inválidos: {invalid}")


def anchor_mapping_as_dict(catalogs: CatalogData) -> dict[str, dict[str, str]]:
    return {cls: catalogs.anchors[cls].as_dict() for cls in catalogs.class_names}
