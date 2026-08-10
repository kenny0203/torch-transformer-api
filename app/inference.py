"""Checkpoint loading and batched inference."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from app.config import PAD_ID, ModelConfig
from app.model import TransformerEncoderClassifier

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = 2


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, malformed, or of a foreign format."""


class SequenceTooLongError(ValueError):
    """Raised when a caller submits more tokens than the model can accept."""


class InferenceEngine:
    """Loads a checkpoint and scores token sequences.

    The architecture is rebuilt from the config stored *inside* the checkpoint,
    so a model trained with different hyper-parameters still loads correctly.
    """

    def __init__(self, ckpt_path: str | Path, device: str | None = None) -> None:
        path = Path(ckpt_path)
        if not path.is_file():
            raise CheckpointError(
                f"checkpoint not found at {path} - train one with: python train.py"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # weights_only=True refuses to unpickle arbitrary objects. Without it a
        # malicious checkpoint executes code at load time.
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001 - surfaced as a clean error
            raise CheckpointError(f"could not read checkpoint {path}: {exc}") from exc

        fmt = ckpt.get("format_version")
        if fmt != CHECKPOINT_FORMAT:
            raise CheckpointError(
                f"checkpoint format {fmt!r} is not supported "
                f"(expected {CHECKPOINT_FORMAT}); retrain with the current code"
            )

        try:
            self.config = ModelConfig.from_dict(ckpt["config"])
        except KeyError as exc:
            raise CheckpointError("checkpoint is missing its 'config' entry") from exc

        self.model = TransformerEncoderClassifier(self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

        logger.info(
            "loaded checkpoint path=%s params=%d device=%s",
            path,
            self.model.n_params,
            self.device,
        )

    @property
    def seq_len(self) -> int:
        return self.config.seq_len

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    def _encode(self, sequences: list[list[int]]) -> torch.Tensor:
        """Validate and right-pad a batch of token-id sequences."""
        if not sequences:
            raise ValueError("no sequences supplied")

        for seq in sequences:
            if not seq:
                raise ValueError("sequences must be non-empty")
            if len(seq) > self.seq_len:
                raise SequenceTooLongError(
                    f"sequence of length {len(seq)} exceeds seq_len {self.seq_len}"
                )
            for token in seq:
                if not 0 <= token < self.vocab_size:
                    raise ValueError(
                        f"token id {token} outside [0, {self.vocab_size - 1}]"
                    )

        width = max(len(s) for s in sequences)
        padded = [s + [PAD_ID] * (width - len(s)) for s in sequences]
        return torch.tensor(padded, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def predict_batch(
        self, sequences: list[list[int]]
    ) -> list[tuple[int, list[float]]]:
        x = self._encode(sequences)
        probs = torch.softmax(self.model(x), dim=-1)
        classes = probs.argmax(dim=-1)
        return [
            (int(c), [float(p) for p in row])
            for c, row in zip(classes.tolist(), probs.cpu())
        ]

    def predict(self, input_ids: list[int]) -> tuple[int, list[float]]:
        return self.predict_batch([input_ids])[0]
