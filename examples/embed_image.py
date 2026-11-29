"""Example: build a tiny ViT image embedder and embed synthetic / real images."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

from dual_embeddings.image import ImageEmbeddingModel
from dual_embeddings.similarity import cosine_similarity


def _make_demo_images(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    colors = [(220, 40, 40), (40, 180, 60), (40, 80, 220), (220, 40, 40)]
    for i, color in enumerate(colors):
        img = Image.new("RGB", (64, 64), color=color)
        # Add a simple pattern so embeddings are not identical for same color
        for x in range(0, 64, 8):
            for y in range(0, 64, 8):
                if (x + y + i) % 16 == 0:
                    img.putpixel((x, y), (255, 255, 255))
        path = folder / f"demo_{i}.png"
        img.save(path)
        paths.append(path)
    return paths


def main() -> None:
    # Windows consoles default to a legacy code page that cannot print "≈".
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model = ImageEmbeddingModel.create_tiny()
    model.eval()
    print(f"Image model parameters: {model.num_parameters():,}")

    paths = _make_demo_images(Path("artifacts/demo_images"))
    emb = model.embed(paths)
    print("Embedding shape:", tuple(emb.shape))
    print("L2 norms (≈1.0):", emb.norm(dim=-1).tolist())

    sims = cosine_similarity(emb, emb)
    print("\nPairwise cosine similarity:")
    print(sims)

    # The weights are randomly initialized and untrained, so these similarities
    # are arbitrary: they show the API output, not learned color similarity.
    print(f"\nsim(demo_0, demo_3) = {sims[0, 3]:.3f}")
    print(f"sim(demo_0, demo_1) = {sims[0, 1]:.3f}")

    out = "artifacts/image_tiny"
    model.save_pretrained(out)
    print(f"\nSaved model → {out}")

    # Also works with raw tensors
    noise = torch.rand(2, 3, 32, 32)
    print("Tensor batch shape:", tuple(model.embed(noise).shape))


if __name__ == "__main__":
    main()
