"""FastAPI application exposing the classifier."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app import __version__
from app.inference import (
    CheckpointError,
    InferenceEngine,
    SequenceTooLongError,
)
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

CKPT_PATH = os.environ.get("CKPT_PATH", "artifacts/model.pt")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup.

    Replaces the deprecated ``@app.on_event("startup")`` hook, which is slated
    for removal in a future FastAPI release.
    """
    try:
        app.state.engine = InferenceEngine(CKPT_PATH)
    except CheckpointError:
        logger.exception("startup failed: checkpoint unavailable at %s", CKPT_PATH)
        raise
    yield
    app.state.engine = None


app = FastAPI(
    title="Torch Transformer Encoder API",
    description="Sequence classification with a from-scratch transformer encoder.",
    version=__version__,
    lifespan=lifespan,
)


def _engine(request: Request) -> InferenceEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model not loaded",
        )
    return engine


@app.exception_handler(SequenceTooLongError)
async def _too_long(_: Request, exc: SequenceTooLongError) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _bad_value(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    loaded = getattr(request.app.state, "engine", None) is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        version=__version__,
    )


@app.get("/model", response_model=ModelInfoResponse, tags=["ops"])
def model_info(request: Request) -> ModelInfoResponse:
    engine = _engine(request)
    return ModelInfoResponse(
        config=engine.config.to_dict(),
        n_params=engine.model.n_params,
        device=str(engine.device),
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    engine = _engine(request)
    predicted, probs = engine.predict(req.input_ids)
    return PredictResponse(
        predicted_class=predicted,
        probabilities=probs,
        seq_len=engine.seq_len,
        vocab_size=engine.vocab_size,
    )


@app.post(
    "/predict/batch", response_model=BatchPredictResponse, tags=["inference"]
)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    engine = _engine(request)
    results = engine.predict_batch(req.sequences)
    return BatchPredictResponse(
        predictions=[
            Prediction(predicted_class=c, probabilities=p) for c, p in results
        ],
        seq_len=engine.seq_len,
        vocab_size=engine.vocab_size,
    )
