from typing import List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.experiment import (
    ExperimentDetail,
    ExperimentSummary,
    OverviewStatsResponse,
)
from app.services.experiment_service import (
    get_experiment_detail,
    get_overview_stats,
    list_experiments,
)

router = APIRouter(tags=["Experiments"])


@router.get("/overview", response_model=OverviewStatsResponse)
def overview(db: Session = Depends(get_db)):
    return get_overview_stats(db)


@router.get("/experiments", response_model=List[ExperimentSummary])
def get_experiments(db: Session = Depends(get_db)):
    return list_experiments(db)


@router.get("/experiments/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    return get_experiment_detail(db, experiment_id)
