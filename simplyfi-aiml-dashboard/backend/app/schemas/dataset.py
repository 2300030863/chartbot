from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: Literal["numeric", "categorical"]
    missing_count: int
    unique_count: int


class DatasetMetadata(BaseModel):
    id: str
    name: str
    original_filename: str
    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    is_preprocessed: bool
    parent_dataset_id: Optional[str] = None
    preprocessing_summary: Optional[Dict[str, Any]] = None
    created_at: datetime


class DatasetPreviewResponse(BaseModel):
    metadata: DatasetMetadata
    column_profiles: List[ColumnProfile]
    statistical_summary: Dict[str, Dict[str, Any]]
    preview_rows: List[Dict[str, Any]]
    outliers: Dict[str, int] = {}
    correlation_matrix: Dict[str, Dict[str, Optional[float]]] = {}


class PreprocessRequest(BaseModel):
    missing_strategy: Literal["none", "drop_rows", "mean", "median", "mode"] = "none"
    remove_duplicates: bool = False
    scaling: Literal["none", "standard", "minmax"] = "none"
    encoding: Literal["none", "label", "onehot"] = "none"
    target_column: Optional[str] = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=99999)
    columns_to_scale: Optional[List[str]] = None
    columns_to_encode: Optional[List[str]] = None


class DatasetSnapshot(BaseModel):
    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    sample_rows: List[Dict[str, Any]]


class PreprocessResponse(BaseModel):
    new_dataset: DatasetMetadata
    before: DatasetSnapshot
    after: DatasetSnapshot
    split_info: Dict[str, int]
    applied_steps: List[str]
