
from typing import Any, Optional, Literal

from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=10000,
        description="List of sensor records"
    )


class PredictionResult(BaseModel):

    prediction: int

    prediction_label: Literal[
        "Failure",
        "No Failure"
    ]

    failure_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1
    )

    risk_level: Literal[
        "Low",
        "Medium",
        "High",
        "Unavailable"
    ]


class PredictionResponse(BaseModel):

    status: str

    total_records: int

    results: list[PredictionResult]


class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    transformer_loaded: bool

    total_features: int


class FeatureResponse(BaseModel):

    features: list[str]

    total_features: int
