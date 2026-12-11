import json
from typing import List, Optional

import httpx
from sqlalchemy.orm import Session

from app.config import settings
from app.models.experiment import Experiment
from app.schemas.chat import ChatRequest, ChatResponse


SYSTEM_PROMPT = """You are the SimplyFI AI/ML Intelligence Assistant, a senior AI/ML engineer and educator.
You help users understand Machine Learning concepts, algorithms (Linear/Logistic Regression, Decision Trees, Random Forests, KNN, SVM, K-Means), Python, NumPy, Pandas, Scikit-learn, Statistics, Data Preprocessing, Model Optimization, Deep Learning, Neural Networks, NLP, and Generative AI.
When providing code examples, use clean, well-commented Python code inside fenced ```python code blocks.
Be concise, accurate, and practical."""


def _format_experiment_context(exp: Experiment) -> str:
    metrics = json.loads(exp.metrics_json)
    summary_metrics = {
        k: v
        for k, v in metrics.items()
        if k not in ("actual_vs_predicted", "cluster_scatter", "classification_report")
    }
    return (
        f"\n\n[Active Experiment Context]\n"
        f"- Experiment ID: {exp.id}\n"
        f"- Dataset: {exp.dataset_name}\n"
        f"- Problem Type: {exp.problem_type}\n"
        f"- Algorithm: {exp.algorithm}\n"
        f"- Target Column: {exp.target_column or 'N/A (Unsupervised)'}\n"
        f"- Features: {', '.join(json.loads(exp.feature_columns_json))}\n"
        f"- Training Duration: {exp.training_duration_ms} ms\n"
        f"- Metrics: {json.dumps(summary_metrics)}\n"
    )


async def generate_chat_reply(db: Session, req: ChatRequest) -> ChatResponse:
    if not settings.groq_api_key or not settings.groq_api_key.strip():
        return ChatResponse(
            configured=False,
            model=None,
            reply=(
                "Groq API credentials are not configured on the backend.\n\n"
                "To enable live AI/ML Chat Assistant responses:\n"
                "1. Create or edit `.env` in `simplyfi-aiml-dashboard/`.\n"
                "2. Set `GROQ_API_KEY=your_groq_api_key_here`.\n"
                "3. Restart the FastAPI backend server.\n\n"
                "All other platform features (Dataset Explorer, Preprocessing, ML Model Lab, "
                "Model Evaluation, and Experiment History) operate locally without an API key."
            ),
        )

    system_content = SYSTEM_PROMPT
    if req.experiment_id:
        exp: Optional[Experiment] = (
            db.query(Experiment).filter(Experiment.id == req.experiment_id).first()
        )
        if exp:
            system_content += _format_experiment_context(exp)

    messages: List[dict] = [{"role": "system", "content": system_content}]
    for msg in req.history[-12:]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": req.message})

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.groq_api_key.strip()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.groq_model,
                    "messages": messages,
                    "temperature": 0.4,
                    "max_tokens": 1200,
                },
            )
        if resp.status_code != 200:
            return ChatResponse(
                configured=True,
                model=settings.groq_model,
                reply="",
                error=f"Groq API returned status {resp.status_code}: {resp.text[:300]}",
            )
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return ChatResponse(configured=True, model=settings.groq_model, reply=content)
    except Exception as exc:
        return ChatResponse(
            configured=True,
            model=settings.groq_model,
            reply="",
            error=f"Failed to reach Groq API: {exc}",
        )
