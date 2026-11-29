"""Unit tests for the image preprocessor + Vision Transformer embedder."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from dual_embeddings.image import ImageEmbeddingModel, ImagePreprocessor
from dual_embeddings.image.model import ImageEmbeddingConfig


def test_preprocessor_shapes(tmp_path):
    prep = ImagePreprocessor(image_size=32)
    img = Image.new("RGB", (80, 40), color=(10, 20, 30))
    path = tmp_path / "a.png"
    img.save(path)

    t = prep(path)
    assert t.shape == (3, 32, 32)
    assert t.dtype == torch.float32

    batch = prep.batch([path, img])
    assert batch.shape == (2, 3, 32, 32)


def test_image_embedding_forward():
    model = ImageEmbeddingModel.create_tiny()
    model.eval()
    x = torch.rand(4, 3, 32, 32)
    emb = model(x)
    assert emb.shape == (4, model.config.embedding_dim)
    norms = emb.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_image_embed_from_pil_and_save(tmp_path):
    model = ImageEmbeddingModel.create_tiny()
    images = [
        Image.new("RGB", (32, 32), color=(200, 20, 20)),
        Image.new("RGB", (48, 48), color=(20, 180, 40)),
    ]
    emb = model.embed(images)
    assert emb.shape == (2, 128)

    model.save_pretrained(tmp_path / "image")
    loaded = ImageEmbeddingModel.from_pretrained(tmp_path / "image")
    emb2 = loaded.embed(images)
    assert torch.allclose(emb, emb2, atol=1e-5)


def test_embed_accepts_tensors():
    model = ImageEmbeddingModel.create_tiny()
    batch = torch.rand(2, 3, 32, 32)
    assert model.embed(batch).shape == (2, 128)
    assert model.embed(batch[0]).shape == (1, 128)

    with pytest.raises(ValueError):
        model.embed(torch.rand(1, 2, 3, 32, 32))


def test_tensor_batch_matches_single_image_preprocessing():
    """A (B, C, H, W) tensor must be preprocessed like the same single images."""
    model = ImageEmbeddingModel.create_tiny()
    batch = torch.rand(2, 3, 32, 32) * 255.0  # raw pixel range, needs scaling

    from_batch = model.embed(batch)
    single = model.embed(batch[0])

    assert torch.allclose(single[0], from_batch[0], atol=1e-5)
    assert torch.allclose(model.embed(batch[1])[0], from_batch[1], atol=1e-5)


def test_patch_count():
    cfg = ImageEmbeddingConfig(image_size=224, patch_size=16, hidden_size=192, num_attention_heads=3)
    assert cfg.num_patches == 196
