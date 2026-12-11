from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.dataset_record import DatasetRecord
from app.schemas.dataset import (
    DatasetMetadata,
    DatasetPreviewResponse,
    PreprocessRequest,
    PreprocessResponse,
)
from app.services.dataset_service import (
    get_dataset_preview,
    get_dataset_record,
    load_sample_dataset,
    preprocess_dataset,
    record_to_metadata,
    save_uploaded_dataset,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetMetadata)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    return await save_uploaded_dataset(db, file)


@router.post("/sample/{sample_filename}", response_model=DatasetMetadata)
def load_sample(sample_filename: str, db: Session = Depends(get_db)):
    return load_sample_dataset(db, sample_filename)


@router.get("", response_model=List[DatasetMetadata])
def list_datasets(db: Session = Depends(get_db)):
    records = db.query(DatasetRecord).order_by(DatasetRecord.created_at.desc()).all()
    return [record_to_metadata(r) for r in records]


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(dataset_id: str, db: Session = Depends(get_db)):
    return get_dataset_preview(db, dataset_id)


@router.get("/{dataset_id}/download")
def download_dataset(dataset_id: str, db: Session = Depends(get_db)):
    record = get_dataset_record(db, dataset_id)
    file_path = Path(record.file_path).resolve()
    return FileResponse(
        path=str(file_path),
        media_type="text/csv",
        filename=record.original_filename,
    )


@router.post("/{dataset_id}/preprocess", response_model=PreprocessResponse)
def preprocess(
    dataset_id: str,
    req: PreprocessRequest,
    db: Session = Depends(get_db),
):
    return preprocess_dataset(db, dataset_id, req)
