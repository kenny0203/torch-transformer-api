from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.config import ModelConfig
from app.inference import CHECKPOINT_FORMAT, InferenceEngine
from app.model import TransformerEncoderClassifier


@pytest.fixture(scope="session")
def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=32, seq_len=16, d_model=32, n_heads=4, n_layers=2, d_ff=64,
        n_classes=2, dropout=0.0,
    )


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory, tiny_config) -> Path:
    torch.manual_seed(0)
    model = TransformerEncoderClassifier(tiny_config)
    path = tmp_path_factory.mktemp("ckpt") / "model.pt"
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT,
            "config": tiny_config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


@pytest.fixture(scope="session")
def engine(checkpoint) -> InferenceEngine:
    return InferenceEngine(checkpoint, device="cpu")


@pytest.fixture()
def client(checkpoint, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CKPT_PATH", str(checkpoint))
    import importlib

    import app.api as api_module

    importlib.reload(api_module)
    with TestClient(api_module.app) as c:
        yield c
