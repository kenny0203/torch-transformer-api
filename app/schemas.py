from pydantic import BaseModel, Field
from typing import List


class PredictRequest(BaseModel):
    input_ids: List[int] = Field(..., description="Token ids (padded/truncated to seq_len).")


class PredictResponse(BaseModel):
    predicted_class: int
    probabilities: List[float]
    seq_len: int
    vocab_size: int
