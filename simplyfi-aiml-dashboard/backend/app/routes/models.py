from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.ml.trainer import train_and_evaluate
from app.schemas.ml import EvaluationResponse, TrainModelRequest, TrainModelResponse
from app.services.experiment_service import get_experiment_detail

router = APIRouter(prefix="/models", tags=["ML Models"])


@router.post("/train", response_model=TrainModelResponse)
def train_model(req: TrainModelRequest, db: Session = Depends(get_db)):
    return train_and_evaluate(db, req)


@router.get("/{experiment_id}/evaluate", response_model=EvaluationResponse)
def evaluate_model(experiment_id: str, db: Session = Depends(get_db)):
    detail = get_experiment_detail(db, experiment_id)
    return EvaluationResponse(
        experiment_id=detail.id,
        dataset_name=detail.dataset_name,
        problem_type=detail.problem_type,  # type: ignore[arg-type]
        algorithm=detail.algorithm,  # type: ignore[arg-type]
        target_column=detail.target_column,
        feature_columns=detail.feature_columns,
        metrics=detail.metrics,
        primary_metric_name=detail.primary_metric_name,
        primary_score=detail.primary_score,
        training_duration_ms=detail.training_duration_ms,
    )
