import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional

import faiss
import numpy as np
import pandas as pd
from groq import Groq
from sentence_transformers import SentenceTransformer


DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
AVAILABLE_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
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


@dataclass
class RetrievalResult:
    rank: int
    score: float
    row_id: str
    category: str
    programme_applicability: str
    verification_status: str
    question: str
    answer: str
    source_name: str
    source_url: str
    notes: str
    chunk_text: str


@dataclass
class RAGResponse:
    answer: str
    abstained: bool
    abstention_reason: Optional[str]
    top_score: float
    retrieved: List[RetrievalResult]
    model_used: Optional[str] = None


def _build_chunk_for_row(row: pd.Series, columns: List[str]) -> str:
    if "searchable_chunk" in columns and str(row.get("searchable_chunk", "")).strip():
        return str(row["searchable_chunk"]).strip()

    if {"question", "answer"}.issubset(set(columns)):
        parts: List[str] = []
        for label, col in KLU_CHUNK_FIELDS:
            if col in columns and str(row.get(col, "")).strip():
                parts.append(f"{label}: {str(row[col]).strip()}")
        if parts:
            return " | ".join(parts)

    generic_parts = [
        f"{col}: {str(row[col]).strip()}"
        for col in columns
        if str(row.get(col, "")).strip()
    ]
    return " | ".join(generic_parts)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, remove duplicates, and ensure searchable_chunk exists."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned = cleaned.dropna(how="all").fillna("")
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    cols = list(cleaned.columns)
    cleaned["searchable_chunk"] = [
        _build_chunk_for_row(row, cols) for _, row in cleaned.iterrows()
    ]
    cleaned = cleaned[cleaned["searchable_chunk"].str.len() > 0].reset_index(drop=True)
    return cleaned


def load_dataset_from_path(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    if file_path.suffix.lower() == ".json":
        df = pd.read_json(file_path)
    else:
        df = pd.read_csv(file_path)
    return preprocess_dataframe(df)


def load_dataset_from_upload(file_obj: BinaryIO, filename: str) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(file_obj)
    elif ext == ".json":
        df = pd.read_json(file_obj)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .json file.")
    return preprocess_dataframe(df)


class KLURagEngine:
    """FAISS + SentenceTransformers + Groq RAG pipeline with two-stage abstention."""

    def __init__(self, embed_model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self.embed_model_name = embed_model_name
        self._embedder: Optional[SentenceTransformer] = None
        self._index_cache: Dict[str, tuple[faiss.IndexFlatIP, np.ndarray, pd.DataFrame]] = {}
        self.active_key: Optional[str] = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    @staticmethod
    def _dataset_signature(df: pd.DataFrame, name: str) -> str:
        sample = "|".join(df["searchable_chunk"].head(5).tolist())
        raw = f"{name}:{len(df)}:{list(df.columns)}:{sample}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def load_dataframe(self, df: pd.DataFrame, dataset_name: str = "dataset") -> str:
        processed = preprocess_dataframe(df)
        sig = self._dataset_signature(processed, dataset_name)
        if sig not in self._index_cache:
            texts = processed["searchable_chunk"].tolist()
            embeddings = self.embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
            self._index_cache[sig] = (index, embeddings, processed)
        self.active_key = sig
        return sig

    @property
    def active_df(self) -> pd.DataFrame:
        if not self.active_key or self.active_key not in self._index_cache:
            raise RuntimeError("No dataset is currently loaded in the RAG engine.")
        return self._index_cache[self.active_key][2]

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
        programme_filter: Optional[str] = None,
    ) -> List[RetrievalResult]:
        if not self.active_key or self.active_key not in self._index_cache:
            raise RuntimeError("No dataset is currently loaded in the RAG engine.")

        index, embeddings, df = self._index_cache[self.active_key]
        if not query.strip():
            return []

        q_vec = self.embedder.encode(
            [query.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32)

        # Apply optional metadata filtering cleanly
        mask = pd.Series(True, index=df.index)
        if category_filter and category_filter != "All" and "category" in df.columns:
            mask &= df["category"].astype(str) == category_filter
        if programme_filter and programme_filter != "All" and "programme_applicability" in df.columns:
            mask &= df["programme_applicability"].astype(str).isin(
                [programme_filter, "All Programmes"]
            )

        valid_indices = df.index[mask].to_numpy()
        if len(valid_indices) == 0:
            return []

        if len(valid_indices) == len(df):
            k = min(top_k, len(df))
            scores, indices = index.search(q_vec, k)
            ranked = list(zip(scores[0].tolist(), indices[0].tolist()))
        else:
            sub_embs = embeddings[valid_indices]
            sims = (sub_embs @ q_vec.T).ravel()
            k = min(top_k, len(valid_indices))
            top_local = np.argsort(-sims)[:k]
            ranked = [(float(sims[i]), int(valid_indices[i])) for i in top_local]

        results: List[RetrievalResult] = []
        for rank_idx, (score, row_idx) in enumerate(ranked, start=1):
            if row_idx < 0 or row_idx >= len(df):
                continue
            row = df.iloc[row_idx]
            results.append(
                RetrievalResult(
                    rank=rank_idx,
                    score=round(float(score), 4),
                    row_id=str(row.get("id", f"ROW_{row_idx}")),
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
        return results

    @staticmethod
    def _format_context(results: List[RetrievalResult]) -> str:
        blocks: List[str] = []
        for r in results:
            blocks.append(
                f"[Record {r.rank} | ID: {r.row_id} | Similarity: {r.score:.4f}]\n"
                f"Category: {r.category}\n"
                f"Programme Applicability: {r.programme_applicability}\n"
                f"Verification Status: {r.verification_status}\n"
                f"Question: {r.question}\n"
                f"Answer: {r.answer}\n"
                f"Notes: {r.notes}\n"
                f"Source: {r.source_name} ({r.source_url})"
            )
        return "\n\n---\n\n".join(blocks)

    def answer_query(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = 0.50,
        groq_api_key: Optional[str] = None,
        llm_model: str = DEFAULT_LLM_MODEL,
        category_filter: Optional[str] = None,
        programme_filter: Optional[str] = None,
    ) -> RAGResponse:
        retrieved = self.retrieve(
            query=query,
            top_k=top_k,
            category_filter=category_filter,
            programme_filter=programme_filter,
        )
        top_score = retrieved[0].score if retrieved else 0.0

        # Stage 1: Similarity Gate
        if not retrieved or top_score < similarity_threshold:
            return RAGResponse(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                abstention_reason=f"Top-1 similarity ({top_score:.4f}) is below threshold ({similarity_threshold:.2f}).",
                top_score=top_score,
                retrieved=retrieved,
                model_used=None,
            )

        # Stage 2: Strict Grounded LLM Generation via Groq
        api_key = (groq_api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Enter it in the sidebar or set the GROQ_API_KEY environment variable."
            )

        context_text = self._format_context(retrieved)
        user_prompt = (
            f"Retrieved Context:\n{context_text}\n\n"
            f"User Question: {query}\n\n"
            "Provide a concise, strictly grounded answer."
        )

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
        reply = (completion.choices[0].message.content or "").strip()
        abstained = ABSTENTION_MESSAGE.lower() in reply.lower()
        return RAGResponse(
            answer=reply if reply else ABSTENTION_MESSAGE,
            abstained=abstained,
            abstention_reason="Model abstained based on strict context check." if abstained else None,
            top_score=top_score,
            retrieved=retrieved,
            model_used=llm_model,
        )
