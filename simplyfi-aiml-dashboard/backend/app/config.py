from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "SimplyFI AI/ML Intelligence Dashboard"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = f"sqlite:///{(BASE_DIR / 'simplyfi_experiments.db').as_posix()}"
    max_upload_size_mb: int = 10

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    storage_dir: Path = BASE_DIR / "storage"
    datasets_dir: Path = BASE_DIR / "storage" / "datasets"
    models_dir: Path = BASE_DIR / "storage" / "models"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


settings = Settings()
settings.datasets_dir.mkdir(parents=True, exist_ok=True)
settings.models_dir.mkdir(parents=True, exist_ok=True)
