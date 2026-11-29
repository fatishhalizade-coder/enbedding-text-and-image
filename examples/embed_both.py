"""Side-by-side demo of the two independent embedding networks."""

from __future__ import annotations

import torch
from PIL import Image

from dual_embeddings.image import ImageEmbeddingModel
from dual_embeddings.similarity import cosine_similarity
from dual_embeddings.text.model import build_text_stack


def main() -> None:
    # ---- Text network (independent) ----
    corpus = [
        "a red square",
        "a green square",
        "a blue square",
        "a bright red circle",
        "a dark green rectangle",
        "a pale blue triangle",
    ]
    text_tok, text_model = build_text_stack(corpus, preset="tiny", vocab_size=800)
    text_emb = text_model.embed(["red square", "green square"])
    print("Text embeddings:", tuple(text_emb.shape))
    print("Text cosine(red, green):", float(cosine_similarity(text_emb[0], text_emb[1])))

    # ---- Image network (independent) ----
    image_model = ImageEmbeddingModel.create_tiny()
    images = [
        Image.new("RGB", (32, 32), color=(220, 30, 30)),
        Image.new("RGB", (32, 32), color=(30, 180, 50)),
        Image.new("RGB", (32, 32), color=(30, 60, 220)),
    ]
    image_emb = image_model.embed(images)
    print("Image embeddings:", tuple(image_emb.shape))
    print(
        "Image cosine(red, green):",
        float(cosine_similarity(image_emb[0], image_emb[1])),
    )

    print("\nNetworks are separate:")
    print(f"  text params  = {text_model.num_parameters():,}")
    print(f"  image params = {image_model.num_parameters():,}")
    print(f"  text dim     = {text_emb.shape[-1]}")
    print(f"  image dim    = {image_emb.shape[-1]}")
    print("  (dims can differ; they do not share weights)")


if __name__ == "__main__":
    main()
