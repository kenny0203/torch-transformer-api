import os
from fastapi import FastAPI, HTTPException
from app.schemas import PredictRequest, PredictResponse
from app.inference import InferenceEngine

app = FastAPI(title="Torch Transformer Encoder API", version="1.0.0")

CKPT_PATH = os.environ.get("CKPT_PATH", "artifacts/model.pt")
engine: InferenceEngine | None = None


@app.on_event("startup")
def startup():
    global engine
    if not os.path.exists(CKPT_PATH):
        raise RuntimeError(f"Missing {CKPT_PATH}. Run: python train.py")
    engine = InferenceEngine(CKPT_PATH)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if engine is None:
        raise HTTPException(status_code=500, detail="Engine not initialized")

    if len(req.input_ids) == 0:
        raise HTTPException(status_code=400, detail="input_ids must be non-empty")

    if any((t < 0 or t >= engine.vocab_size) for t in req.input_ids):
        raise HTTPException(status_code=400, detail=f"token ids must be in [0, {engine.vocab_size-1}]")

    pred, probs = engine.predict(req.input_ids)
    return PredictResponse(
        predicted_class=pred,
        probabilities=probs,
        seq_len=engine.seq_len,
        vocab_size=engine.vocab_size,
    )
