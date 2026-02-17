import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import ToyDataset
from app.model import TransformerEncoderClassifier


def main():
    vocab_size = 512
    seq_len = 64
    n_train = 3000
    batch_size = 128
    epochs = 30
    lr = 3e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ToyDataset(n=n_train, seq_len=seq_len, vocab_size=vocab_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = TransformerEncoderClassifier(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=256,
        n_classes=2,
        dropout=0.1,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=-1) == yb).sum().item()
            total += xb.size(0)

        print(f"epoch {ep}: loss={total_loss/total:.4f} acc={correct/total:.4f}")

    os.makedirs("artifacts", exist_ok=True)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "seq_len": seq_len,
    }
    torch.save(ckpt, "artifacts/model.pt")
    print("saved artifacts/model.pt")


if __name__ == "__main__":
    main()
