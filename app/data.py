"""Synthetic dataset used to exercise the training and serving paths.

The label compares the FIRST real token with the LAST real token of each
sequence. That is deliberate: the multiset of tokens carries no signal, so a
bag-of-words model sits at chance, while attention can solve it by learning to
look at two positions. Because the last position depends on where padding
starts, the padding mask is exercised during training rather than only in
production.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from app.config import CLS_ID, N_SPECIAL, PAD_ID


class ToyDataset(Dataset):
    """Sequences labelled by whether the first real token exceeds the last one."""

    def __init__(
        self,
        n: int,
        seq_len: int,
        vocab_size: int,
        seed: int = 1234,
        min_len: int | None = None,
    ) -> None:
        if seq_len < 4:
            raise ValueError("seq_len must be at least 4")
        if vocab_size <= N_SPECIAL:
            raise ValueError(f"vocab_size must exceed {N_SPECIAL}")

        g = torch.Generator().manual_seed(seed)
        min_len = min_len if min_len is not None else max(4, seq_len // 2)

        body = torch.randint(
            N_SPECIAL, vocab_size, (n, seq_len - 1), generator=g
        )
        lengths = torch.randint(min_len, seq_len, (n,), generator=g)

        # Mask out everything past each row's sampled length.
        positions = torch.arange(seq_len - 1).unsqueeze(0)
        valid = positions < (lengths.unsqueeze(1) - 1)
        body = torch.where(valid, body, torch.full_like(body, PAD_ID))

        self.x = torch.cat(
            [torch.full((n, 1), CLS_ID, dtype=torch.long), body], dim=1
        )

        # Label: is the first real token greater than the last real token?
        first = body[:, 0]
        last_idx = (lengths - 2).clamp(min=0)
        last = body.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        self.y = (first > last).long()

        self.lengths = lengths

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
