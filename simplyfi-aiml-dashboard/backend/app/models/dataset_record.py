from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text

from app.database import Base


class DatasetRecord(Base):
    """Database model storing metadata for uploaded and preprocessed datasets."""

    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    rows = Column(Integer, nullable=False)
    columns = Column(Integer, nullable=False)
    missing_values = Column(Integer, nullable=False, default=0)
    duplicate_rows = Column(Integer, nullable=False, default=0)
    numeric_columns_json = Column(Text, nullable=False, default="[]")
    categorical_columns_json = Column(Text, nullable=False, default="[]")
    is_preprocessed = Column(Boolean, nullable=False, default=False)
    parent_dataset_id = Column(String(36), nullable=True)
    preprocessing_summary_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
