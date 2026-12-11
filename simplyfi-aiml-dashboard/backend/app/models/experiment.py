from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class Experiment(Base):
    """Database model storing ML training runs and evaluation metrics."""

    __tablename__ = "experiments"

    id = Column(String(36), primary_key=True, index=True)
    dataset_id = Column(String(36), nullable=False, index=True)
    dataset_name = Column(String(255), nullable=False)
    problem_type = Column(String(50), nullable=False)  # classification | regression | clustering
    algorithm = Column(String(100), nullable=False)
    target_column = Column(String(255), nullable=True)
    feature_columns_json = Column(Text, nullable=False)
    test_size = Column(Float, nullable=False, default=0.2)
    random_state = Column(Integer, nullable=False, default=42)
    hyperparameters_json = Column(Text, nullable=False, default="{}")
    metrics_json = Column(Text, nullable=False, default="{}")
    primary_score = Column(Float, nullable=True)
    primary_metric_name = Column(String(50), nullable=True)
    training_duration_ms = Column(Float, nullable=False)
    model_path = Column(String(500), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
