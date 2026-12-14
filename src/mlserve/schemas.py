from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(min_length=1, max_length=1024)


class PredictResponse(BaseModel):
    request_id: str
    model_uri: str
    model_version: str | None
    predictions: list[Any]
    latency_ms: float


class ReconfigureRequest(BaseModel):
    model_uri: str = Field(pattern=r"^(models|runs):/.+")
