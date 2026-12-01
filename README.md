# Dual Embeddings

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**Two fully independent neural networks** for building embeddings:

| Network | Input | Pipeline | Output |
|---------|-------|----------|--------|
| **TextEmbeddingModel** | text (Persian / English / …) | BPE tokenize → Transformer → pooling → projection | `L2`-normalized vector |
| **ImageEmbeddingModel** | image | preprocess → Vision Transformer (ViT) → CLS → projection | `L2`-normalized vector |

Weights, tokenizer, and ViT are **not shared** — train, save, and publish each one separately.

---

## Why this project?

Popular stacks ([Sentence-Transformers](https://github.com/huggingface/sentence-transformers), [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers), [ViT](https://arxiv.org/abs/2010.11929), [CLIP](https://arxiv.org/abs/2103.00020)) are excellent — but they are large ecosystems.

**Dual Embeddings** is a small, readable, from-scratch PyTorch library you can put on GitHub, study line-by-line, fine-tune, or extend. Architecture choices are documented in [`REFERENCES.md`](REFERENCES.md).

```
Text path (independent)
───────────────────────
raw text ──► Byte-level BPE ──► Token + Pos Embed ──► Transformer×N
                                                         │
                                                    mean / cls pool
                                                         │
                                                    Linear + L2 norm
                                                         ▼
                                                   text embedding

Image path (independent)
────────────────────────
image ──► resize/normalize ──► Patch Embed (Conv) ──► [CLS]+pos
                                                         │
                                                    ViT blocks×N
                                                         │
                                                    LN([CLS]) → Linear + L2
                                                         ▼
                                                   image embedding
```

---

## Install

```bash
git clone https://github.com/fatishhalizade-coder/enbedding-text-and-image.git
cd enbedding-text-and-image

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

Dependencies: `torch`, `Pillow`, `numpy` (optional `regex` for richer Unicode tokenization).

---

## Quickstart — Text

```python
from dual_embeddings.text.model import build_text_stack

corpus = [
    "Neural networks embed text into vectors.",
    "Cats and dogs are common household pets.",
    "The weather today is sunny and warm.",
    "Subword tokenization splits text into reusable units.",
]

tokenizer, model = build_text_stack(corpus, preset="tiny", vocab_size=2000)
embeddings = model.embed(["text embeddings", "image embeddings"])
print(embeddings.shape)  # (2, 128)

model.save_pretrained("artifacts/text_tiny")
```

Train only the tokenizer from a file:

```bash
train-text-tokenizer --corpus data/corpus.txt --out artifacts/tokenizer --vocab-size 8000
```

### Text presets

| Preset | Hidden | Layers | Heads | Embed dim | Use case |
|--------|--------|--------|-------|-----------|----------|
| `tiny` | 128 | 2 | 4 | 128 | demos / CI / CPU |
| `small` | 256 | 4 | 4 | 256 | small datasets |
| `base` | 512 | 6 | 8 | 512 | serious training |

---

## Quickstart — Image

```python
from PIL import Image
from dual_embeddings.image import ImageEmbeddingModel

model = ImageEmbeddingModel.create_tiny()   # 32×32, fast on CPU
# model = ImageEmbeddingModel.create_small()  # 224×224 ViT-S style
# model = ImageEmbeddingModel.create_base()   # ViT-B/16 scale

emb = model.embed(["photo.jpg", Image.new("RGB", (64, 64), "red")])
print(emb.shape)  # (2, 128)

model.save_pretrained("artifacts/image_tiny")
```

### Devices

`embed(..., device=...)` moves the encoded inputs, not the model. Move the
model first and pass the same device, otherwise the call raises a clear error
instead of failing deep inside a matmul. A bare `"cuda"` means the *current*
CUDA device, so a model on `cuda:1` with `cuda:0` active is rejected rather than
silently sending the inputs to the wrong GPU:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
emb = model.embed(["a sentence"], device=device)
```

### Image presets

| Preset | Image | Patch | Hidden | Layers | Embed dim |
|--------|-------|-------|--------|--------|-----------|
| `tiny` | 32 | 8 | 128 | 2 | 128 |
| `small` | 224 | 16 | 384 | 6 | 256 |
| `base` | 224 | 16 | 768 | 12 | 512 |

---

## Examples

```bash
python examples/embed_text.py
python examples/embed_image.py
python examples/embed_both.py
```

---

## Tests

```bash
pytest -q
```

---

## Project layout

```
dual_embeddings/
  common/           # shared Transformer blocks (Attention, FFN, Pre-LN)
  text/
    tokenizer.py    # byte-level BPE (train / encode / decode / save)
    model.py        # bidirectional Transformer text embedder
  image/
    preprocess.py   # resize + ImageNet normalize
    model.py        # Vision Transformer image embedder
  similarity.py     # cosine / top-k helpers
examples/
tests/
REFERENCES.md       # papers + GitHub sources we studied
```

---

## Design principles (for OSS quality)

1. **Separate networks** — text and image never share weights or token spaces.
2. **From scratch** — no runtime dependency on `transformers` / `timm`.
3. **Unicode-ready tokenizer** — byte-level BPE handles Persian, Arabic and other scripts without a custom vocabulary.
4. **HF-style save/load** — `save_pretrained` / `from_pretrained` for both models.
5. **L2-normalized embeddings** — cosine similarity is a simple dot product.
6. **MIT license** — permissive for research and commercial use.

> Models ship **untrained** (random init). They define the architecture and APIs.
> Train on your corpus / image dataset for real semantic quality (contrastive loss,
> classification, distillation from a teacher, etc.).

---

## Citation / prior art

If you use this code, please also cite the original papers listed in [`REFERENCES.md`](REFERENCES.md).

---

## Contributing

Issues and pull requests are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup and guidelines.
By participating you agree to the [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

---

## License

[MIT](LICENSE) © 2026 Dual Embeddings Contributors
