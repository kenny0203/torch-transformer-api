import torch
from torch.utils.data import Dataset


class ToyDataset(Dataset):
    """
    Random token sequences; label = 1 if sum(tokens) > threshold else 0
    """
    def __init__(self, n: int, seq_len: int, vocab_size: int, seed: int = 1234):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(0, vocab_size, (n, seq_len), generator=g)
        self.x[:, 0] = 1  # CLS token
        threshold = int(seq_len * (vocab_size // 2))
        self.y = (self.x.sum(dim=1) > threshold).long()

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
