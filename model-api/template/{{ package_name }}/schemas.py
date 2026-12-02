"""Request and response schemas (Pydantic v2). Each one forbids unknown fields."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .dataset import FEATURE_NAMES

Reading = Annotated[float, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    """One row of sensor readings, in the order of ``FEATURE_NAMES``."""

    model_config = ConfigDict(extra="forbid")

    features: list[Reading] = Field(
        min_length=len(FEATURE_NAMES),
        max_length=len(FEATURE_NAMES),
        description=f"Readings in order: {', '.join(FEATURE_NAMES)}.",
        examples=[[21.5, 101.3, 0.4, 3.0]],
    )


class PredictResponse(BaseModel):
    """The predicted label, the probability of that label, and the model version used."""

    model_config = ConfigDict(extra="forbid")

    label: int = Field(ge=0)
    probability: float = Field(ge=0.0, le=1.0)
    model_version: str


class HealthResponse(BaseModel):
    """Liveness: the service is up and its model was loaded at startup."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]


class ModelInfoResponse(BaseModel):
    """Metadata about the loaded model."""

    model_config = ConfigDict(extra="forbid")

    model_type: str
    model_version: str
    feature_names: list[str]
    label_names: list[str]
    trained_at: datetime
    train_rows: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
