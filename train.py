"""Train the encoder classifier and write a self-describing checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from app.config import ModelConfig
from app.data import ToyDataset
from app.inference import CHECKPOINT_FORMAT
from app.model import TransformerEncoderClassifier

logger = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-train", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", type=Path, default=Path("artifacts/model.pt"))
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * xb.size(0)
        correct += (logits.argmax(dim=-1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    set_seed(args.seed)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        n_classes=2,
        dropout=args.dropout,
    )

    ds = ToyDataset(n=args.n_train, seq_len=cfg.seq_len, vocab_size=cfg.vocab_size)
    n_val = max(1, int(len(ds) * args.val_frac))
    train_ds, val_ds = random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = TransformerEncoderClassifier(cfg).to(device)
    logger.info("model has %d parameters on %s", model.n_params, device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            # Transformers are prone to loss spikes without this.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            run_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=-1) == yb).sum().item()
            total += xb.size(0)
        sched.step()

        val_loss, val_acc = evaluate(model, val_dl, loss_fn, device)
        logger.info(
            "epoch %2d | train loss %.4f acc %.4f | val loss %.4f acc %.4f",
            epoch,
            run_loss / total,
            correct / total,
            val_loss,
            val_acc,
        )

        # Checkpoint on validation accuracy, not on the last epoch.
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "format_version": CHECKPOINT_FORMAT,
                    "config": cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": val_acc,
                    "epoch": epoch,
                },
                args.out,
            )

    logger.info("best val accuracy %.4f -> %s", best_acc, args.out)
    print(json.dumps({"best_val_accuracy": best_acc, "checkpoint": str(args.out)}))


if __name__ == "__main__":
    main()
