from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=6000)
    history: List[ChatMessage] = Field(default_factory=list)
    experiment_id: Optional[str] = None


class ChatResponse(BaseModel):
    configured: bool
    reply: str
    model: Optional[str] = None
    error: Optional[str] = None
