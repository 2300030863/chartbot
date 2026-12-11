from typing import List, Optional
from pydantic import BaseModel, Field


class RAGRetrievedChunk(BaseModel):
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


class RAGQueryRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)
    similarity_threshold: float = Field(default=0.50, ge=0.0, le=0.95)
    category_filter: Optional[str] = None
    programme_filter: Optional[str] = None
    model: Optional[str] = None


class RAGQueryResponse(BaseModel):
    dataset_id: str
    dataset_name: str
    configured: bool
    answer: str
    abstained: bool
    abstention_reason: Optional[str] = None
    top_score: float
    model_used: Optional[str] = None
    retrieved: List[RAGRetrievedChunk]
    error: Optional[str] = None
