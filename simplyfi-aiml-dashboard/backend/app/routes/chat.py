from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import generate_chat_reply

router = APIRouter(prefix="/chat", tags=["AI Chat"])


@router.get("/status")
def chat_status():
    configured = bool(settings.groq_api_key and settings.groq_api_key.strip())
    return {
        "configured": configured,
        "model": settings.groq_model if configured else None,
    }


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest, db: Session = Depends(get_db)):
    return await generate_chat_reply(db, req)
