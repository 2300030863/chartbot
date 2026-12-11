from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ProblemType = Literal["classification", "regression", "clustering"]
AlgorithmType = Literal[
    "linear_regression",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "knn",
    "svm",
    "kmeans",
]


class TrainModelRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    problem_type: ProblemType
    algorithm: AlgorithmType
    target_column: Optional[str] = None
    feature_columns: List[str] = Field(..., min_length=1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=99999)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    enable_cv: bool = True
    enable_tuning: bool = False
    feature_selection_k: Optional[int] = Field(default=None, ge=1, le=500)


class TrainModelResponse(BaseModel):
    experiment_id: str
    dataset_id: str
    dataset_name: str
    problem_type: ProblemType
    algorithm: AlgorithmType
    target_column: Optional[str]
    feature_columns: List[str]
    metrics: Dict[str, Any]
    primary_metric_name: str
    primary_score: Optional[float]
    training_duration_ms: float
    train_samples: int
    test_samples: int


class EvaluationResponse(BaseModel):
    experiment_id: str
    dataset_name: str
    problem_type: ProblemType
    algorithm: AlgorithmType
    target_column: Optional[str]
    feature_columns: List[str]
    metrics: Dict[str, Any]
    primary_metric_name: Optional[str]
    primary_score: Optional[float]
    training_duration_ms: float
