"""Preprocesamiento y extracción segura de características.

Reglas del proyecto:
- Random Forest usa exactamente las 30 variables binarias originales.
- ``case_id``, ``split``, ``diagnosis`` y ``data_origin`` nunca son features.
- Las particiones se toman de la columna ``split``; no se recalculan.
- No se modifica el DataFrame original: se devuelven copias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .catalogs import (
    ALLOWED_SPLITS,
    EXPECTED_FEATURE_COUNT,
    ID_COLUMN,
    SPLIT_COLUMN,
    TARGET_COLUMN,
    CatalogData,
    FeatureSchemaError,
    assert_feature_columns_safe,
)
from .validator import validate_dataset, validate_feature_matrix


class PreprocessingError(ValueError):
    """Los datos no se pueden preparar respetando el contrato."""


@dataclass(frozen=True)
class SupervisedData:
    """Particiones listas para un modelo supervisado.

    ``X`` son DataFrames con nombres de columna para conservar la trazabilidad
    de las 30 características. ``y`` son Series con la etiqueta ``diagnosis``.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_validation: pd.DataFrame
    y_validation: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]

    def summary(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "class_names": list(self.class_names),
            "train": len(self.X_train),
            "validation": len(self.X_validation),
            "test": len(self.X_test),
        }


def extract_features(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    """Extrae exclusivamente las 30 características permitidas."""

    columns = list(feature_columns)
    try:
        assert_feature_columns_safe(columns)
    except FeatureSchemaError as exc:
        raise PreprocessingError(str(exc)) from exc

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise PreprocessingError(f"Faltan características en el DataFrame: {missing}")

    X = df.loc[:, columns].copy()
    report = validate_feature_matrix(X, columns)
    report.raise_if_errors("matriz de características")
    return X


def split_dataset(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
    class_names: Iterable[str],
) -> dict[str, pd.DataFrame]:
    """Separa el dataset usando la columna ``split`` existente.

    No reasigna filas ni recalcula la partición. Comprueba que no haya
    identificadores compartidos entre particiones.
    """

    if SPLIT_COLUMN not in df.columns:
        raise PreprocessingError(f"Falta la columna {SPLIT_COLUMN!r}")
    if ID_COLUMN not in df.columns:
        raise PreprocessingError(f"Falta la columna {ID_COLUMN!r}")
    if TARGET_COLUMN not in df.columns:
        raise PreprocessingError(f"Falta la columna {TARGET_COLUMN!r}")

    values = set(df[SPLIT_COLUMN].dropna().astype(str))
    invalid = sorted(values - set(ALLOWED_SPLITS))
    if invalid:
        raise PreprocessingError(f"Valores de split no permitidos: {invalid}")

    parts: dict[str, pd.DataFrame] = {}
    for split in ALLOWED_SPLITS:
        part = df.loc[df[SPLIT_COLUMN].astype(str) == split].copy()
        if part.empty:
            raise PreprocessingError(f"El split {split!r} está vacío")
        parts[split] = part

    ids = {split: set(part[ID_COLUMN].astype(str)) for split, part in parts.items()}
    for i, first in enumerate(ALLOWED_SPLITS):
        for second in ALLOWED_SPLITS[i + 1 :]:
            overlap = ids[first] & ids[second]
            if overlap:
                raise PreprocessingError(
                    f"Hay {len(overlap)} identificadores compartidos entre {first!r} y {second!r}"
                )

    expected_classes = set(map(str, class_names))
    for split, part in parts.items():
        observed = set(part[TARGET_COLUMN].astype(str))
        if observed != expected_classes:
            raise PreprocessingError(
                f"El split {split!r} no contiene todas las clases. "
                f"Faltan={sorted(expected_classes - observed)}"
            )

    # Comprobación explícita de que las features existen antes de continuar.
    for split, part in parts.items():
        missing = [column for column in feature_columns if column not in part.columns]
        if missing:
            raise PreprocessingError(f"Faltan features en {split!r}: {missing}")
    return parts


def prepare_supervised_data(
    df: pd.DataFrame,
    catalogs: CatalogData,
) -> SupervisedData:
    """Valida el dataset y devuelve las tres particiones supervisadas."""

    report = validate_dataset(df, catalogs)
    report.raise_if_errors("dataset supervisado")

    parts = split_dataset(df, catalogs.feature_columns, catalogs.class_names)
    X_train = extract_features(parts["train"], catalogs.feature_columns)
    X_validation = extract_features(parts["validation"], catalogs.feature_columns)
    X_test = extract_features(parts["test"], catalogs.feature_columns)

    y_train = parts["train"][TARGET_COLUMN].copy()
    y_validation = parts["validation"][TARGET_COLUMN].copy()
    y_test = parts["test"][TARGET_COLUMN].copy()

    return SupervisedData(
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
        feature_names=tuple(catalogs.feature_columns),
        class_names=tuple(catalogs.class_names),
    )


def encode_binary_vector(
    values: Sequence[int] | pd.Series | np.ndarray | pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> int:
    """Codifica un vector binario de 30 síntomas como un entero de 30 bits.

    El primer síntoma ocupa el bit menos significativo. Esta representación es
    la base del estado compacto de Q-Learning: conserva los 30 síntomas, sin
    agruparlos en cinco sistemas.
    """

    if isinstance(values, pd.DataFrame):
        if len(values) != 1:
            raise PreprocessingError("encode_binary_vector espera una sola fila")
        array = values.iloc[0].to_numpy()
    elif isinstance(values, pd.Series):
        array = values.to_numpy()
    else:
        array = np.asarray(values)

    if array.ndim != 1:
        raise PreprocessingError("encode_binary_vector espera un vector 1D")

    expected = len(list(feature_columns)) if feature_columns is not None else EXPECTED_FEATURE_COUNT
    if len(array) != expected:
        raise PreprocessingError(
            f"Se esperaban {expected} valores binarios y se recibieron {len(array)}"
        )

    if not np.issubdtype(array.dtype, np.integer):
        raise PreprocessingError(f"El vector debe ser entero y es {array.dtype}")
    if not set(np.unique(array).tolist()).issubset({0, 1}):
        raise PreprocessingError("El vector debe contener solo 0 y 1")

    code = 0
    for position, bit in enumerate(array.tolist()):
        code |= int(bit) << position
    return code


def decode_binary_vector(
    code: int,
    feature_columns: Iterable[str] | None = None,
) -> tuple[int, ...]:
    """Invierte :func:`encode_binary_vector`."""

    columns = list(feature_columns) if feature_columns is not None else None
    expected = len(columns) if columns is not None else EXPECTED_FEATURE_COUNT
    if not isinstance(code, (int, np.integer)) or isinstance(code, bool):
        raise PreprocessingError(f"El código debe ser entero y es {type(code)!r}")
    code = int(code)
    if code < 0 or code >= (1 << expected):
        raise PreprocessingError(
            f"El código {code} está fuera del rango [0, {1 << expected})"
        )
    return tuple((code >> position) & 1 for position in range(expected))


def binary_state_space_size(feature_count: int = EXPECTED_FEATURE_COUNT) -> int:
    """Número de estados binarios posibles para ``feature_count`` síntomas."""

    if feature_count <= 0:
        raise PreprocessingError("feature_count debe ser positivo")
    return 1 << feature_count
