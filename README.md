# torch-transformer-api

A transformer encoder classifier written from scratch in PyTorch and served
over FastAPI. No `nn.TransformerEncoder`, no HuggingFace — the attention,
feed-forward and residual blocks are all here to be read.

[![CI](https://github.com/abyyworld/torch-transformer-api/actions/workflows/ci.yml/badge.svg)](https://github.com/abyyworld/torch-transformer-api/actions/workflows/ci.yml)

## Quickstart

```bash
pip install -r requirements-dev.txt
python train.py            # writes artifacts/model.pt
uvicorn app.api:app --port 8000
curl -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"input_ids": [1, 5, 7, 9, 11]}'
```

On Windows PowerShell, create the environment first:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
```

> If `import torch` fails on Windows with `[WinError 126] ... fbgemm.dll`,
> install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
> and restart the shell. This is a PyTorch packaging issue, not a bug here.

Or with Docker — the image trains during build, so it is self-contained:

```bash
docker build -t torch-transformer-api .
docker run --rm -p 8000:8000 torch-transformer-api
```

## API

Interactive docs at `/docs` once running.

| Method | Path             | Description                                  |
| ------ | ---------------- | -------------------------------------------- |
| GET    | `/health`        | Liveness plus whether the model is loaded     |
| GET    | `/model`         | Architecture config, parameter count, device  |
| POST   | `/predict`       | Classify one sequence                         |
| POST   | `/predict/batch` | Classify up to 256 sequences in one pass      |

```jsonc
// POST /predict
{ "input_ids": [1, 5, 7, 9, 11] }

// 200 OK
{
  "predicted_class": 1,
  "probabilities": [0.18, 0.82],
  "seq_len": 64,
  "vocab_size": 512
}
```

Errors are explicit: `400` for out-of-range token ids, `413` for sequences
longer than `seq_len`, `422` for malformed bodies, `503` if the model is not
loaded.

## Architecture

A pre-norm encoder — `x + Attn(LN(x))`, then `x + FF(LN(x))` — which trains
more stably than post-norm at depth without a warmup schedule.

- **Attention** — fused `F.scaled_dot_product_attention`, so Flash /
  memory-efficient kernels are used where the hardware allows.
- **Padding mask** — `PAD` tokens are masked out of attention. Position 0 is
  always unmasked so a fully padded row cannot produce a NaN row in the softmax.
- **Pooling** — the `CLS` token at position 0 feeds the classification head.
- **Token ids** — `0` is `PAD`, `1` is `CLS`, real vocabulary starts at `2`.
  The `PAD` embedding is pinned to zero via `padding_idx`.

Defaults: 4 layers, `d_model=128`, 4 heads, `d_ff=256`, `seq_len=64` —
about 0.9M parameters, trainable on a laptop CPU in a couple of minutes.

## Checkpoints

Checkpoints carry their own config:

```python
{"format_version": 2, "config": {...}, "model_state_dict": {...},
 "val_accuracy": 0.97, "epoch": 12}
```

Inference rebuilds the architecture from that config rather than assuming
hyper-parameters, so retraining with different settings can never silently
load weights into a mismatched model. Checkpoints load with
`weights_only=True`, so an untrusted file cannot execute code.

## The task

`ToyDataset` generates variable-length token sequences labelled by whether the
**first** real token exceeds the **last** real token.

This is chosen so the multiset of tokens carries no signal — a bag-of-words
model sits at chance — while attention can solve it by learning to look at two
positions. Because "last" depends on where padding begins, the padding mask is
exercised during training, not just in production.

It is a synthetic probe of the architecture, not a benchmark. Expect roughly
75-85% validation accuracy with default settings; the model can memorise a few
hundred examples to 100%, so the gap is generalisation, not capacity.

## Development

```bash
make test    # pytest
make lint    # ruff
make fmt     # auto-format
```

35 tests cover config validation, the padding-mask invariant, gradient flow,
checkpoint round-trips, batch/single agreement, and every API error path. CI
runs them on Python 3.10–3.12 plus a train-and-serve smoke test.

## Training

```bash
python train.py --epochs 30 --d-model 256 --n-layers 6 --lr 1e-4
python train.py --help
```

Uses AdamW with cosine decay, gradient clipping at 1.0, a held-out validation
split, and checkpoints on best validation accuracy rather than last epoch.

## License

MIT
