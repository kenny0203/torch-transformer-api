import pytest
import torch

from app.config import ModelConfig
from app.inference import CheckpointError, InferenceEngine, SequenceTooLongError


def test_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        InferenceEngine(tmp_path / "nope.pt")


def test_rejects_foreign_format(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"model_state_dict": {}, "vocab_size": 8, "seq_len": 4}, path)
    with pytest.raises(CheckpointError, match="format"):
        InferenceEngine(path)


def test_config_comes_from_checkpoint(engine, tiny_config):
    """Guards the bug where inference hard-coded hyper-parameters."""
    assert engine.config == tiny_config


def test_probabilities_sum_to_one(engine):
    _, probs = engine.predict([1, 4, 9])
    assert pytest.approx(sum(probs), abs=1e-5) == 1.0


def test_predicted_class_matches_argmax(engine):
    cls, probs = engine.predict([1, 4, 9])
    assert cls == max(range(len(probs)), key=probs.__getitem__)


def test_batch_matches_single(engine):
    seqs = [[1, 4, 9], [1, 7, 7, 7], [1, 2]]
    batched = engine.predict_batch(seqs)
    for seq, (cls, probs) in zip(seqs, batched):
        single_cls, single_probs = engine.predict(seq)
        assert cls == single_cls
        assert probs == pytest.approx(single_probs, abs=1e-5)


def test_rejects_out_of_range_token(engine):
    with pytest.raises(ValueError, match="outside"):
        engine.predict([1, engine.vocab_size])


def test_rejects_negative_token(engine):
    with pytest.raises(ValueError, match="outside"):
        engine.predict([1, -3])


def test_rejects_too_long(engine):
    with pytest.raises(SequenceTooLongError):
        engine.predict([1] * (engine.seq_len + 1))


def test_rejects_empty(engine):
    with pytest.raises(ValueError):
        engine.predict([])
