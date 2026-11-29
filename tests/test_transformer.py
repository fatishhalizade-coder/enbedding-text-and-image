"""Tests for shared Transformer blocks."""

from __future__ import annotations

import torch

from dual_embeddings.common.transformer import (
    TransformerEncoderBlock,
    sinusoidal_position_encoding,
)


def test_sinusoidal_shape():
    pe = sinusoidal_position_encoding(128, 64)
    assert pe.shape == (128, 64)


def test_encoder_block_with_padding_mask():
    block = TransformerEncoderBlock(dim=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[:, 7:] = 0
    y = block(x, attention_mask=mask)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
