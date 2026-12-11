import hashlib
import json
import uuid
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from groq import Groq
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from app.config import settings
from app.models.dataset_record import DatasetRecord
from app.schemas.dataset import DatasetMetadata
from app.schemas.rag import RAGQueryRequest, RAGQueryResponse, RAGRetrievedChunk
from app.services.dataset_service import (
    _classify_columns,
    get_dataset_record,
    load_dataframe,
    record_to_metadata,
)


DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
ABSTENTION_MESSAGE = "I could not find this information in the provided dataset."

STRICT_SYSTEM_PROMPT = (
    "Answer using only the retrieved context. "
    "Pay strict attention to Programme Applicability, Verification Status (Interim vs. Verified), and Notes. "
    'If the context does not contain the answer, say: "I could not find this information in the provided dataset." '
    "Do not invent facts."
)

KLU_CHUNK_FIELDS = [
    ("Category", "category"),
    ("Programme", "programme_applicability"),
    ("Verification", "verification_status"),
    ("Question", "question"),
    ("Alternate Phrasings", "paraphrased_questions"),
    ("Keywords", "keywords"),
    ("Answer", "answer"),
    ("Note", "notes"),
]


def _build_chunk(row: pd.Series, columns: List[str]) -> str:
    if "searchable_chunk" in columns and str(row.get("searchable_chunk", "")).strip():
        return str(row["searchable_chunk"]).strip()
    if {"question", "answer"}.issubset(set(columns)):
        parts = [
            f"{label}: {str(row[col]).strip()}"
            for label, col in KLU_CHUNK_FIELDS
            if col in columns and str(row.get(col, "")).strip()
        ]
        if parts:
            return " | ".join(parts)
    return " | ".join(
        f"{col}: {str(row[col]).strip()}"
        for col in columns
        if str(row[col]).strip()
    )


def prepare_rag_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned = cleaned.dropna(how="all").fillna("")
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cols = list(cleaned.columns)
    cleaned["searchable_chunk"] = [_build_chunk(row, cols) for _, row in cleaned.iterrows()]
    cleaned = cleaned[cleaned["searchable_chunk"].str.len() > 0].reset_index(drop=True)
    if cleaned.empty:
        raise HTTPException(status_code=400, detail="Dataset contains no searchable text rows.")
    return cleaned


class RAGService:
    """FAISS + SentenceTransformers + Groq RAG engine with dataset-scoped index caching."""

    def __init__(self) -> None:
        self._embedder: Optional[SentenceTransformer] = None
        self._cache: Dict[str, Tuple[str, faiss.IndexFlatIP, np.ndarray, pd.DataFrame]] = {}

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(DEFAULT_EMBED_MODEL)
        return self._embedder

    @staticmethod
    def _sig(df: pd.DataFrame) -> str:
        sample = "|".join(df["searchable_chunk"].head(5).tolist())
        return hashlib.sha256(f"{len(df)}:{list(df.columns)}:{sample}".encode()).hexdigest()[:16]

    def ensure_index(
        self, dataset_id: str, df: pd.DataFrame
    ) -> Tuple[faiss.IndexFlatIP, np.ndarray, pd.DataFrame]:
        prepared = prepare_rag_dataframe(df)
        sig = self._sig(prepared)
        cached = self._cache.get(dataset_id)
        if cached and cached[0] == sig:
            return cached[1], cached[2], cached[3]

        texts = prepared["searchable_chunk"].tolist()
        embeddings = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        emb_np = np.asarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(emb_np.shape[1])
        index.add(emb_np)
        self._cache[dataset_id] = (sig, index, emb_np, prepared)
        return index, emb_np, prepared

    def retrieve(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        question: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
        programme_filter: Optional[str] = None,
    ) -> List[RAGRetrievedChunk]:
        index, emb_np, prepared = self.ensure_index(dataset_id, df)
        q_vec = self.embedder.encode(
            [question.strip()], normalize_embeddings=True, show_progress_bar=False
        )
        q_np = np.asarray(q_vec, dtype=np.float32)

        mask = pd.Series(True, index=prepared.index)
        if category_filter and category_filter != "All" and "category" in prepared.columns:
            mask &= prepared["category"].astype(str) == category_filter
        if (
            programme_filter
            and programme_filter != "All"
            and "programme_applicability" in prepared.columns
        ):
            mask &= prepared["programme_applicability"].astype(str).isin(
                [programme_filter, "All Programmes"]
            )

        valid_idx = prepared.index[mask].to_numpy()
        if len(valid_idx) == 0:
            return []

        if len(valid_idx) == len(prepared):
            k = min(top_k, len(prepared))
            scores, indices = index.search(q_np, k)
            ranked = list(zip(scores[0].tolist(), indices[0].tolist()))
        else:
            sub_embs = emb_np[valid_idx]
            sims = (sub_embs @ q_np.T).ravel()
            k = min(top_k, len(valid_idx))
            top_local = np.argsort(-sims)[:k]
            ranked = [(float(sims[i]), int(valid_idx[i])) for i in top_local]

        chunks: List[RAGRetrievedChunk] = []
        for rank_i, (score, row_i) in enumerate(ranked, start=1):
            if row_i < 0 or row_i >= len(prepared):
                continue
            row = prepared.iloc[row_i]
            chunks.append(
                RAGRetrievedChunk(
                    rank=rank_i,
                    score=round(float(score), 4),
                    row_id=str(row.get("id", f"ROW_{row_i}")),
                    category=str(row.get("category", "General")),
                    programme_applicability=str(row.get("programme_applicability", "All")),
                    verification_status=str(row.get("verification_status", "Unverified")),
                    question=str(row.get("question", "")),
                    answer=str(row.get("answer", row.get("searchable_chunk", ""))),
                    source_name=str(row.get("source_name", "")),
                    source_url=str(row.get("source_url", "")),
                    notes=str(row.get("notes", "")),
                    chunk_text=str(row.get("searchable_chunk", "")),
                )
            )
        return chunks

    def query(self, db: Session, req: RAGQueryRequest) -> RAGQueryResponse:
        record = get_dataset_record(db, req.dataset_id)
        df = load_dataframe(record)
        retrieved = self.retrieve(
            dataset_id=record.id,
            df=df,
            question=req.question,
            top_k=req.top_k,
            category_filter=req.category_filter,
            programme_filter=req.programme_filter,
        )
        top_score = retrieved[0].score if retrieved else 0.0

        # Stage 1: Similarity Gate
        if not retrieved or top_score < req.similarity_threshold:
            return RAGQueryResponse(
                dataset_id=record.id,
                dataset_name=record.name,
                configured=bool(settings.groq_api_key.strip()),
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                abstention_reason=(
                    f"Top-1 cosine similarity ({top_score:.4f}) is below threshold ({req.similarity_threshold:.2f})."
                ),
                top_score=top_score,
                model_used=None,
                retrieved=retrieved,
            )

        api_key = settings.groq_api_key.strip()
        if not api_key:
            return RAGQueryResponse(
                dataset_id=record.id,
                dataset_name=record.name,
                configured=False,
                answer=(
                    "Groq API key is not configured on the backend. "
                    "Set GROQ_API_KEY in .env to generate grounded LLM answers from the retrieved context below."
                ),
                abstained=False,
                top_score=top_score,
                model_used=None,
                retrieved=retrieved,
            )

        context_blocks = [
            f"[Record {r.rank} | ID: {r.row_id} | Similarity: {r.score:.4f}]\n"
            f"Category: {r.category}\n"
            f"Programme Applicability: {r.programme_applicability}\n"
            f"Verification Status: {r.verification_status}\n"
            f"Question: {r.question}\n"
            f"Answer: {r.answer}\n"
            f"Notes: {r.notes}\n"
            f"Source: {r.source_name} ({r.source_url})"
            for r in retrieved
        ]
        user_prompt = (
            "Retrieved Context:\n" + "\n\n---\n\n".join(context_blocks) + "\n\n"
            f"User Question: {req.question}\n\n"
            "Provide a concise, strictly grounded answer."
        )
        llm_model = req.model or settings.groq_model
        try:
            client = Groq(api_key=api_key)
            completion = client.chat.completions.create(
                model=llm_model,
                temperature=0.0,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            reply = (completion.choices[0].message.content or "").strip() or ABSTENTION_MESSAGE
            abstained = ABSTENTION_MESSAGE.lower() in reply.lower()
            return RAGQueryResponse(
                dataset_id=record.id,
                dataset_name=record.name,
                configured=True,
                answer=reply,
                abstained=abstained,
                abstention_reason="Model abstained based on strict context prompt." if abstained else None,
                top_score=top_score,
                model_used=llm_model,
                retrieved=retrieved,
            )
        except Exception as exc:
            return RAGQueryResponse(
                dataset_id=record.id,
                dataset_name=record.name,
                configured=True,
                answer="",
                abstained=False,
                top_score=top_score,
                model_used=llm_model,
                retrieved=retrieved,
                error=f"Groq API error: {exc}",
            )


rag_service = RAGService()


async def save_rag_upload(db: Session, file: UploadFile) -> DatasetMetadata:
    """Accept CSV or JSON dataset upload, clean it, save to SQLite, and build FAISS index."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    clean_name = Path(file.filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in (".csv", ".json"):
        raise HTTPException(status_code=400, detail="Only CSV (.csv) or JSON (.json) files are supported.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    dataset_id = str(uuid.uuid4())
    dest_path = (settings.datasets_dir / f"{dataset_id}.csv").resolve()
    try:
        if ext == ".csv":
            df = pd.read_csv(BytesIO(raw_bytes))
        else:
            df = pd.read_json(BytesIO(raw_bytes))
        prepared = prepare_rag_dataframe(df)
        prepared.to_csv(dest_path, index=False)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {ext.upper()} dataset: {exc}") from exc

    rag_service.ensure_index(dataset_id, prepared)
    numeric_cols, categorical_cols = _classify_columns(prepared)
    record = DatasetRecord(
        id=dataset_id,
        name=Path(clean_name).stem,
        original_filename=clean_name,
        file_path=str(dest_path),
        rows=int(len(prepared)),
        columns=int(len(prepared.columns)),
        missing_values=int(prepared.isna().sum().sum()),
        duplicate_rows=int(prepared.duplicated().sum()),
        numeric_columns_json=json.dumps(numeric_cols),
        categorical_columns_json=json.dumps(categorical_cols),
        is_preprocessed=False,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record_to_metadata(record)
