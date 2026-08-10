"""Model configuration.

The config is serialised into every checkpoint so that inference can rebuild
the exact architecture that was trained. Hard-coding hyper-parameters in the
inference path (as the original version did) silently produces a corrupt model
the moment training parameters change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

# Reserved token ids. Real vocabulary starts at ``N_SPECIAL``.
PAD_ID = 0
CLS_ID = 1
N_SPECIAL = 2


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    seq_len: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 256
    n_classes: int = 2
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size <= N_SPECIAL:
            raise ValueError(f"vocab_size must exceed {N_SPECIAL}")
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if self.n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)
