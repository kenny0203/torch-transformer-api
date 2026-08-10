import pytest

from app.config import ModelConfig


def test_rejects_indivisible_head_split():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=100, n_heads=7)


def test_rejects_tiny_vocab():
    with pytest.raises(ValueError, match="vocab_size"):
        ModelConfig(vocab_size=2)


def test_rejects_bad_dropout():
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.0)


def test_roundtrip():
    cfg = ModelConfig(seq_len=8, vocab_size=16)
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg


def test_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        ModelConfig.from_dict({"vocab_size": 16, "nonsense": 1})
