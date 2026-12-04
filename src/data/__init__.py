"""Carga, validación y preprocesamiento de datos."""

from .catalogs import CatalogData, CatalogError, FeatureSchemaError
from .loader import DatasetBundle, ProjectPaths, load_bundle, load_catalogs, load_raw_dataset
from .preprocessing import (
    PreprocessingError,
    SupervisedData,
    binary_state_space_size,
    decode_binary_vector,
    encode_binary_vector,
    extract_features,
    prepare_supervised_data,
    split_dataset,
)
from .validator import (
    DatasetValidationError,
    ValidationIssue,
    ValidationReport,
    sha256_file,
    validate_dataset,
    validate_feature_matrix,
    validate_manifest,
)

__all__ = [
    "CatalogData",
    "CatalogError",
    "DatasetBundle",
    "DatasetValidationError",
    "FeatureSchemaError",
    "PreprocessingError",
    "ProjectPaths",
    "SupervisedData",
    "ValidationIssue",
    "ValidationReport",
    "binary_state_space_size",
    "decode_binary_vector",
    "encode_binary_vector",
    "extract_features",
    "load_bundle",
    "load_catalogs",
    "load_raw_dataset",
    "prepare_supervised_data",
    "sha256_file",
    "split_dataset",
    "validate_dataset",
    "validate_feature_matrix",
    "validate_manifest",
]
