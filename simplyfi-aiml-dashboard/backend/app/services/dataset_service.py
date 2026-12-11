import json
import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sqlalchemy.orm import Session

from app.config import settings
from app.models.dataset_record import DatasetRecord
from app.schemas.dataset import (
    ColumnProfile,
    DatasetMetadata,
    DatasetPreviewResponse,
    DatasetSnapshot,
    PreprocessRequest,
    PreprocessResponse,
)


def _safe_value(val: Any) -> Any:
    """Convert numpy/pandas values into JSON-serializable Python primitives."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return round(float(val), 6)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return None
    return str(val) if not isinstance(val, str) else val


def _df_to_records(df: pd.DataFrame, limit: int = 50) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.head(limit).to_dict(orient="records"):
        records.append({str(k): _safe_value(v) for k, v in row.items()})
    return records


def _classify_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    return numeric_cols, categorical_cols


def _resolve_dataset_path(file_path_str: str) -> Path:
    path = Path(file_path_str).resolve()
    datasets_root = settings.datasets_dir.resolve()
    if datasets_root not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid dataset file path.")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found on disk.")
    return path


def load_dataframe(record: DatasetRecord) -> pd.DataFrame:
    path = _resolve_dataset_path(record.file_path)
    return pd.read_csv(path)


def record_to_metadata(record: DatasetRecord) -> DatasetMetadata:
    return DatasetMetadata(
        id=record.id,
        name=record.name,
        original_filename=record.original_filename,
        rows=record.rows,
        columns=record.columns,
        missing_values=record.missing_values,
        duplicate_rows=record.duplicate_rows,
        numeric_columns=json.loads(record.numeric_columns_json),
        categorical_columns=json.loads(record.categorical_columns_json),
        is_preprocessed=record.is_preprocessed,
        parent_dataset_id=record.parent_dataset_id,
        preprocessing_summary=(
            json.loads(record.preprocessing_summary_json)
            if record.preprocessing_summary_json
            else None
        ),
        created_at=record.created_at,
    )


async def save_uploaded_dataset(db: Session, file: UploadFile) -> DatasetMetadata:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    clean_name = Path(file.filename).name
    if not clean_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV (.csv) files are supported. Uploaded file was rejected.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    dataset_id = str(uuid.uuid4())
    dest_path = (settings.datasets_dir / f"{dataset_id}.csv").resolve()
    dest_path.write_bytes(raw_bytes)

    try:
        df = pd.read_csv(dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="CSV contains no rows or columns.")

    numeric_cols, categorical_cols = _classify_columns(df)
    record = DatasetRecord(
        id=dataset_id,
        name=Path(clean_name).stem,
        original_filename=clean_name,
        file_path=str(dest_path),
        rows=int(len(df)),
        columns=int(len(df.columns)),
        missing_values=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        numeric_columns_json=json.dumps(numeric_cols),
        categorical_columns_json=json.dumps(categorical_cols),
        is_preprocessed=False,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record_to_metadata(record)


def load_sample_dataset(db: Session, sample_filename: str) -> DatasetMetadata:
    sample_dir = (settings.storage_dir.parent.parent / "sample_datasets").resolve()
    sample_path = (sample_dir / Path(sample_filename).name).resolve()
    if sample_dir not in sample_path.parents or not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample dataset not found.")

    df = pd.read_csv(sample_path)
    dataset_id = str(uuid.uuid4())
    dest_path = (settings.datasets_dir / f"{dataset_id}.csv").resolve()
    df.to_csv(dest_path, index=False)

    numeric_cols, categorical_cols = _classify_columns(df)
    record = DatasetRecord(
        id=dataset_id,
        name=sample_path.stem,
        original_filename=sample_path.name,
        file_path=str(dest_path),
        rows=int(len(df)),
        columns=int(len(df.columns)),
        missing_values=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        numeric_columns_json=json.dumps(numeric_cols),
        categorical_columns_json=json.dumps(categorical_cols),
        is_preprocessed=False,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record_to_metadata(record)


def get_dataset_record(db: Session, dataset_id: str) -> DatasetRecord:
    record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return record


def get_dataset_preview(db: Session, dataset_id: str) -> DatasetPreviewResponse:
    record = get_dataset_record(db, dataset_id)
    df = load_dataframe(record)
    numeric_cols, categorical_cols = _classify_columns(df)

    profiles: List[ColumnProfile] = []
    for col in df.columns:
        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(df[col].dtype),
                kind="numeric" if col in numeric_cols else "categorical",
                missing_count=int(df[col].isna().sum()),
                unique_count=int(df[col].nunique(dropna=True)),
            )
        )

    summary_raw = df.describe(include="all").to_dict()
    statistical_summary: Dict[str, Dict[str, Any]] = {}
    for col, stats in summary_raw.items():
        statistical_summary[str(col)] = {
            str(stat_name): _safe_value(stat_val) for stat_name, stat_val in stats.items()
        }

    # IQR Outlier Detection for numeric columns
    outliers: Dict[str, int] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) >= 4:
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers[str(col)] = int(((series < lower) | (series > upper)).sum())
            else:
                outliers[str(col)] = 0

    # Pearson Correlation Matrix for numeric columns (up to 12 columns)
    correlation_matrix: Dict[str, Dict[str, Any]] = {}
    if len(numeric_cols) >= 2:
        corr_df = df[numeric_cols[:12]].corr(method="pearson")
        for r_col in corr_df.columns:
            correlation_matrix[str(r_col)] = {
                str(c_col): _safe_value(corr_df.loc[r_col, c_col])
                for c_col in corr_df.columns
            }

    return DatasetPreviewResponse(
        metadata=record_to_metadata(record),
        column_profiles=profiles,
        statistical_summary=statistical_summary,
        preview_rows=_df_to_records(df, limit=50),
        outliers=outliers,
        correlation_matrix=correlation_matrix,
    )


def _snapshot(df: pd.DataFrame) -> DatasetSnapshot:
    numeric_cols, categorical_cols = _classify_columns(df)
    return DatasetSnapshot(
        rows=int(len(df)),
        columns=int(len(df.columns)),
        missing_values=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        sample_rows=_df_to_records(df, limit=10),
    )


def preprocess_dataset(
    db: Session, dataset_id: str, req: PreprocessRequest
) -> PreprocessResponse:
    record = get_dataset_record(db, dataset_id)
    df = load_dataframe(record)
    before_snap = _snapshot(df)
    applied_steps: List[str] = []

    work_df = df.copy()

    if req.remove_duplicates:
        dup_count = int(work_df.duplicated().sum())
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        applied_steps.append(f"Removed {dup_count} duplicate row(s)")

    if req.missing_strategy != "none":
        missing_before = int(work_df.isna().sum().sum())
        if req.missing_strategy == "drop_rows":
            work_df = work_df.dropna().reset_index(drop=True)
            applied_steps.append(f"Dropped rows with missing values ({missing_before} missing cells cleared)")
        elif req.missing_strategy in ("mean", "median"):
            num_cols, cat_cols = _classify_columns(work_df)
            for col in num_cols:
                if work_df[col].isna().any():
                    fill_val = work_df[col].mean() if req.missing_strategy == "mean" else work_df[col].median()
                    work_df[col] = work_df[col].fillna(fill_val)
            for col in cat_cols:
                if work_df[col].isna().any() and not work_df[col].mode().empty:
                    work_df[col] = work_df[col].fillna(work_df[col].mode().iloc[0])
            applied_steps.append(
                f"Imputed numeric columns with {req.missing_strategy} (and categorical with mode)"
            )
        elif req.missing_strategy == "mode":
            for col in work_df.columns:
                if work_df[col].isna().any() and not work_df[col].mode().empty:
                    work_df[col] = work_df[col].fillna(work_df[col].mode().iloc[0])
            applied_steps.append("Imputed all columns with mode")

    if len(work_df) < 4:
        raise HTTPException(
            status_code=400,
            detail="Dataset has fewer than 4 rows after cleaning; cannot continue preprocessing.",
        )

    if req.encoding != "none":
        _, cat_cols = _classify_columns(work_df)
        cols_to_encode = (
            [c for c in req.columns_to_encode if c in work_df.columns]
            if req.columns_to_encode
            else [c for c in cat_cols if c != req.target_column]
        )
        if cols_to_encode:
            if req.encoding == "label":
                for col in cols_to_encode:
                    le = LabelEncoder()
                    work_df[col] = le.fit_transform(work_df[col].astype(str))
                applied_steps.append(f"Applied Label Encoding to: {', '.join(cols_to_encode)}")
            elif req.encoding == "onehot":
                work_df = pd.get_dummies(work_df, columns=cols_to_encode, dtype=int)
                applied_steps.append(f"Applied One-Hot Encoding to: {', '.join(cols_to_encode)}")

    if req.scaling != "none":
        num_cols, _ = _classify_columns(work_df)
        cols_to_scale = (
            [c for c in req.columns_to_scale if c in num_cols]
            if req.columns_to_scale
            else [c for c in num_cols if c != req.target_column]
        )
        if cols_to_scale:
            scaler = StandardScaler() if req.scaling == "standard" else MinMaxScaler()
            if work_df[cols_to_scale].isna().any().any():
                raise HTTPException(
                    status_code=400,
                    detail="Cannot scale columns that still contain missing values. Apply missing value handling first.",
                )
            work_df[cols_to_scale] = scaler.fit_transform(work_df[cols_to_scale])
            scaler_name = "StandardScaler" if req.scaling == "standard" else "MinMaxScaler"
            applied_steps.append(f"Applied {scaler_name} to: {', '.join(cols_to_scale)}")

    train_idx, test_idx = train_test_split(
        work_df.index, test_size=req.test_size, random_state=req.random_state
    )
    split_info = {
        "total_rows": int(len(work_df)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
    }
    applied_steps.append(
        f"Verified train/test split ({split_info['train_rows']} train / {split_info['test_rows']} test, test_size={req.test_size})"
    )

    new_id = str(uuid.uuid4())
    dest_path = (settings.datasets_dir / f"{new_id}.csv").resolve()
    work_df.to_csv(dest_path, index=False)

    num_cols_after, cat_cols_after = _classify_columns(work_df)
    summary_payload = {
        "steps": applied_steps,
        "split_info": split_info,
    }
    new_record = DatasetRecord(
        id=new_id,
        name=f"{record.name}_preprocessed",
        original_filename=f"{record.name}_preprocessed.csv",
        file_path=str(dest_path),
        rows=int(len(work_df)),
        columns=int(len(work_df.columns)),
        missing_values=int(work_df.isna().sum().sum()),
        duplicate_rows=int(work_df.duplicated().sum()),
        numeric_columns_json=json.dumps(num_cols_after),
        categorical_columns_json=json.dumps(cat_cols_after),
        is_preprocessed=True,
        parent_dataset_id=record.id,
        preprocessing_summary_json=json.dumps(summary_payload),
    )
    db.add(new_record)
    db.commit()
    db.refresh(new_record)

    return PreprocessResponse(
        new_dataset=record_to_metadata(new_record),
        before=before_snap,
        after=_snapshot(work_df),
        split_info=split_info,
        applied_steps=applied_steps,
    )
