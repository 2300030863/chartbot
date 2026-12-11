import json
from collections import defaultdict
from typing import Any, Dict, List

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models.dataset_record import DatasetRecord
from app.models.experiment import Experiment
from app.schemas.experiment import (
    ExperimentDetail,
    ExperimentSummary,
    OverviewStatsResponse,
)


def _to_summary(exp: Experiment) -> ExperimentSummary:
    return ExperimentSummary(
        id=exp.id,
        dataset_id=exp.dataset_id,
        dataset_name=exp.dataset_name,
        problem_type=exp.problem_type,
        algorithm=exp.algorithm,
        target_column=exp.target_column,
        primary_metric_name=exp.primary_metric_name,
        primary_score=exp.primary_score,
        training_duration_ms=exp.training_duration_ms,
        created_at=exp.created_at,
    )


def list_experiments(db: Session) -> List[ExperimentSummary]:
    rows = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    return [_to_summary(r) for r in rows]


def get_experiment_detail(db: Session, experiment_id: str) -> ExperimentDetail:
    exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return ExperimentDetail(
        id=exp.id,
        dataset_id=exp.dataset_id,
        dataset_name=exp.dataset_name,
        problem_type=exp.problem_type,
        algorithm=exp.algorithm,
        target_column=exp.target_column,
        primary_metric_name=exp.primary_metric_name,
        primary_score=exp.primary_score,
        training_duration_ms=exp.training_duration_ms,
        created_at=exp.created_at,
        feature_columns=json.loads(exp.feature_columns_json),
        test_size=exp.test_size,
        random_state=exp.random_state,
        hyperparameters=json.loads(exp.hyperparameters_json),
        metrics=json.loads(exp.metrics_json),
    )


def get_overview_stats(db: Session) -> OverviewStatsResponse:
    datasets = db.query(DatasetRecord).order_by(DatasetRecord.created_at.asc()).all()
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).all()

    total_datasets = len(datasets)
    total_experiments = len(experiments)

    classification_exps = [
        e for e in experiments if e.problem_type == "classification" and e.primary_score is not None
    ]
    best_model_accuracy = None
    best_model_name = None
    if classification_exps:
        best = max(classification_exps, key=lambda e: e.primary_score or 0.0)
        best_model_accuracy = best.primary_score
        best_model_name = f"{best.algorithm} ({best.dataset_name})"

    avg_duration = (
        round(sum(e.training_duration_ms for e in experiments) / total_experiments, 2)
        if total_experiments > 0
        else None
    )

    # Dataset activity grouped by date
    activity_map: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"date": "", "datasets": 0, "experiments": 0}
    )
    for d in datasets:
        day = d.created_at.strftime("%Y-%m-%d") if d.created_at else "Unknown"
        activity_map[day]["date"] = day
        activity_map[day]["datasets"] += 1
    for e in experiments:
        day = e.created_at.strftime("%Y-%m-%d") if e.created_at else "Unknown"
        activity_map[day]["date"] = day
        activity_map[day]["experiments"] += 1

    dataset_activity = sorted(activity_map.values(), key=lambda x: x["date"])

    # Model performance comparison grouped by algorithm + problem_type
    algo_scores: Dict[str, List[float]] = defaultdict(list)
    for e in experiments:
        if e.primary_score is not None:
            label = f"{e.algorithm} ({e.primary_metric_name})"
            algo_scores[label].append(float(e.primary_score))

    model_comparison = [
        {
            "model": label,
            "avg_score": round(sum(vals) / len(vals), 4),
            "runs": len(vals),
        }
        for label, vals in algo_scores.items()
    ]

    return OverviewStatsResponse(
        total_datasets=total_datasets,
        total_experiments=total_experiments,
        best_model_accuracy=best_model_accuracy,
        best_model_name=best_model_name,
        avg_training_duration_ms=avg_duration,
        recent_experiments=[_to_summary(e) for e in experiments[:5]],
        dataset_activity=dataset_activity,
        model_comparison=model_comparison,
    )
