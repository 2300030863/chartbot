from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ExperimentSummary(BaseModel):
    id: str
    dataset_id: str
    dataset_name: str
    problem_type: str
    algorithm: str
    target_column: Optional[str]
    primary_metric_name: Optional[str]
    primary_score: Optional[float]
    training_duration_ms: float
    created_at: datetime


class ExperimentDetail(ExperimentSummary):
    feature_columns: List[str]
    test_size: float
    random_state: int
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, Any]


class OverviewStatsResponse(BaseModel):
    total_datasets: int
    total_experiments: int
    best_model_accuracy: Optional[float]
    best_model_name: Optional[str]
    avg_training_duration_ms: Optional[float]
    recent_experiments: List[ExperimentSummary]
    dataset_activity: List[Dict[str, Any]]
    model_comparison: List[Dict[str, Any]]
