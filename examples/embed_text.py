"""Example: train a tiny tokenizer + text embedding net, then embed sentences."""

from __future__ import annotations

import sys

import torch

from dual_embeddings.similarity import cosine_similarity
from dual_embeddings.text.model import build_text_stack


def main() -> None:
    # Windows consoles default to a legacy code page that cannot print
    # Persian text or symbols such as "≈" / "→".
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    corpus = [
        "Neural networks learn dense vector representations of text.",
        "Vision transformers embed images into the same kind of vectors.",
        "شبکه‌های عصبی متن را به بردارهای عددی تبدیل می‌کنند.",
        "مدل بینایی ماشین تصویر را به فضای امبدینگ نگاشت می‌کند.",
        "Cats and dogs are common pet animals.",
        "گربه و سگ حیوانات خانگی رایجی هستند.",
        "The weather is sunny and warm today.",
        "هوا امروز آفتابی و گرم است.",
    ]

    tokenizer, model = build_text_stack(corpus, preset="tiny", vocab_size=1000)
    model.eval()

    queries = [
        "text embeddings with neural networks",
        "امبدینگ متن با شبکه عصبی",
        "cats and dogs",
    ]
    emb = model.embed(queries)
    print("Embedding shape:", tuple(emb.shape))
    print("L2 norms (≈1.0):", emb.norm(dim=-1).tolist())

    all_emb = model.embed(corpus)
    sims = cosine_similarity(emb[0], all_emb)
    ranking = torch.argsort(sims.squeeze(0), descending=True)
    print("\nNearest corpus sentences for query[0]:")
    for idx in ranking[:3].tolist():
        print(f"  {sims[0, idx]:.3f}  {corpus[idx]}")

    # Round-trip save / load
    out = "artifacts/text_tiny"
    model.save_pretrained(out)
    print(f"\nSaved model + tokenizer → {out}")


if __name__ == "__main__":
    main()
