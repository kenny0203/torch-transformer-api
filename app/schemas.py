"""Request and response models for the prediction API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_ids: list[int] = Field(
        ...,
        min_length=1,
        description="Token ids. Shorter sequences are padded, longer ones rejected.",
        examples=[[1, 7, 11, 42, 9]],
    )


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequences: list[list[int]] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Up to 256 token-id sequences scored in a single forward pass.",
    )


class Prediction(BaseModel):
    predicted_class: int
    probabilities: list[float]


class PredictResponse(Prediction):
    seq_len: int
    vocab_size: int


class BatchPredictResponse(BaseModel):
    predictions: list[Prediction]
    seq_len: int
    vocab_size: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ModelInfoResponse(BaseModel):
    config: dict
    n_params: int
    device: str
