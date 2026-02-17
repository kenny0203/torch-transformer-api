import torch
from app.model import TransformerEncoderClassifier


class InferenceEngine:
    def __init__(self, ckpt_path: str):
        self.device = torch.device("cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu")

        self.vocab_size = int(ckpt["vocab_size"])
        self.seq_len = int(ckpt["seq_len"])

        self.model = TransformerEncoderClassifier(
            vocab_size=self.vocab_size,
            seq_len=self.seq_len,
            d_model=128,
            n_heads=4,
            n_layers=4,
            d_ff=256,
            n_classes=2,
            dropout=0.0,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, input_ids: list[int]) -> tuple[int, list[float]]:
        ids = input_ids[: self.seq_len]
        if len(ids) < self.seq_len:
            ids = ids + [0] * (self.seq_len - len(ids))

        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)  # [1, T]
        logits = self.model(x).squeeze(0)
        probs = torch.softmax(logits, dim=-1).tolist()
        pred = int(torch.argmax(torch.tensor(probs)).item())
        return pred, probs
