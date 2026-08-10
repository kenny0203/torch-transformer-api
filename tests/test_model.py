import torch

from app.config import CLS_ID, PAD_ID
from app.model import TransformerEncoderClassifier


def test_output_shape(tiny_config):
    model = TransformerEncoderClassifier(tiny_config).eval()
    x = torch.randint(2, tiny_config.vocab_size, (4, tiny_config.seq_len))
    assert model(x).shape == (4, tiny_config.n_classes)


def test_padding_does_not_change_output(tiny_config):
    """The core regression test: trailing PAD must be invisible to the model.

    The original implementation had no attention mask, so appending padding
    silently altered predictions.
    """
    model = TransformerEncoderClassifier(tiny_config).eval()
    real = [CLS_ID, 5, 9, 13, 20]
    short = torch.tensor([real])
    padded = torch.tensor([real + [PAD_ID] * (tiny_config.seq_len - len(real))])

    with torch.no_grad():
        a, b = model(short), model(padded)

    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_all_pad_row_is_finite(tiny_config):
    """A fully padded row must not produce NaNs."""
    model = TransformerEncoderClassifier(tiny_config).eval()
    x = torch.full((1, tiny_config.seq_len), PAD_ID, dtype=torch.long)
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all()


def test_rejects_oversized_sequence(tiny_config):
    import pytest

    model = TransformerEncoderClassifier(tiny_config).eval()
    x = torch.zeros((1, tiny_config.seq_len + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds seq_len"):
        model(x)


def test_gradients_flow(tiny_config):
    model = TransformerEncoderClassifier(tiny_config)
    x = torch.randint(2, tiny_config.vocab_size, (2, tiny_config.seq_len))
    model(x).sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_pad_embedding_stays_zero(tiny_config):
    model = TransformerEncoderClassifier(tiny_config)
    assert torch.equal(model.tok.weight[PAD_ID], torch.zeros(tiny_config.d_model))
