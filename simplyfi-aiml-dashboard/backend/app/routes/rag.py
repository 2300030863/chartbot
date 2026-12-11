from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.rag.rag_service import rag_service, save_rag_upload
from app.schemas.dataset import DatasetMetadata
from app.schemas.rag import RAGQueryRequest, RAGQueryResponse
from app.services.dataset_service import get_dataset_record, load_dataframe

router = APIRouter(prefix="/rag", tags=["RAG Chatbot"])


@router.post("/upload", response_model=DatasetMetadata)
async def upload_rag_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    return await save_rag_upload(db, file)


@router.post("/index/{dataset_id}")
def build_rag_index(dataset_id: str, db: Session = Depends(get_db)):
    record = get_dataset_record(db, dataset_id)
    df = load_dataframe(record)
    _, _, prepared = rag_service.ensure_index(record.id, df)
    categories = (
        sorted(prepared["category"].astype(str).unique().tolist())
        if "category" in prepared.columns
        else []
    )
    programmes = (
        sorted(prepared["programme_applicability"].astype(str).unique().tolist())
        if "programme_applicability" in prepared.columns
        else []
    )
    return {
        "dataset_id": record.id,
        "dataset_name": record.name,
        "indexed_rows": len(prepared),
        "categories": categories,
        "programmes": programmes,
    }


@router.post("/query", response_model=RAGQueryResponse)
def query_rag(req: RAGQueryRequest, db: Session = Depends(get_db)):
    return rag_service.query(db, req)
