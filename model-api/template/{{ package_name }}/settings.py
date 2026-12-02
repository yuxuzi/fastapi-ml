"""Settings from MODEL_API_* environment variables or a local .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Unknown variables are ignored."""

    model_config = SettingsConfigDict(env_prefix="MODEL_API_", env_file=".env", extra="ignore")

    model_path: Path = Path("models/model.joblib")
    title: str = "Model API"
