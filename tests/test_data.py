import torch

from app.config import CLS_ID, N_SPECIAL, PAD_ID
from app.data import ToyDataset


def test_shapes_and_determinism():
    a = ToyDataset(n=32, seq_len=16, vocab_size=32)
    b = ToyDataset(n=32, seq_len=16, vocab_size=32)
    assert a.x.shape == (32, 16)
    assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y)


def test_cls_token_first():
    ds = ToyDataset(n=16, seq_len=16, vocab_size=32)
    assert (ds.x[:, 0] == CLS_ID).all()


def test_body_tokens_avoid_special_ids():
    ds = ToyDataset(n=64, seq_len=16, vocab_size=32)
    body = ds.x[:, 1:]
    non_pad = body[body != PAD_ID]
    assert (non_pad >= N_SPECIAL).all()


def test_labels_are_balanced_enough():
    ds = ToyDataset(n=2000, seq_len=32, vocab_size=64)
    frac = ds.y.float().mean().item()
    assert 0.2 < frac < 0.8, f"labels degenerate: {frac}"


def test_padding_is_present():
    ds = ToyDataset(n=256, seq_len=32, vocab_size=64)
    assert (ds.x == PAD_ID).any(), "variable-length sampling produced no padding"
