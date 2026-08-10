"""Pre-norm transformer encoder classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import PAD_ID, ModelConfig


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention backed by ``scaled_dot_product_attention``.

    Using the fused kernel rather than a hand-rolled softmax gets us Flash /
    memory-efficient attention where the hardware supports it, and correct
    numerics (no NaNs from fully-masked rows) where it does not.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``x``: ``[B, T, D]``. ``attn_mask``: ``[B, 1, 1, T]`` bool, True = attend."""
        b, t, d = x.shape

        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.d_head)
        # [3, B, H, T, Dh]
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.resid_drop(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class EncoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.ff(self.ln2(x))
        return x


class TransformerEncoderClassifier(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.n_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``input_ids``: ``[B, T]`` long tensor. Returns logits ``[B, n_classes]``."""
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B, T] input, got shape {tuple(input_ids.shape)}")

        b, t = input_ids.shape
        if t > self.cfg.seq_len:
            raise ValueError(f"sequence length {t} exceeds seq_len {self.cfg.seq_len}")

        # True where the token is real, False where it is padding. Position 0 is
        # always kept so a fully-padded row still has one valid key and cannot
        # produce a NaN row in the attention softmax.
        keep = input_ids != PAD_ID
        keep[:, 0] = True
        attn_mask = keep[:, None, None, :]

        pos_ids = torch.arange(t, device=input_ids.device)
        x = self.tok(input_ids) + self.pos(pos_ids)[None, :, :]
        x = self.drop(x)

        for block in self.blocks:
            x = block(x, attn_mask)

        x = self.ln_f(x)
        return self.head(x[:, 0, :])  # CLS-style pooling

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
