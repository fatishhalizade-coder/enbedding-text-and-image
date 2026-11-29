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


def test_sinusoidal_odd_dims():
    for dim in (1, 3, 5, 7):
        pe = sinusoidal_position_encoding(12, dim)
        assert pe.shape == (12, dim)
        assert torch.isfinite(pe).all()
        # Position 0 is sin(0) = 0 in even columns and cos(0) = 1 in odd ones.
        assert torch.allclose(pe[0, 0::2], torch.zeros(pe[0, 0::2].shape))
        if dim > 1:
            assert torch.allclose(pe[0, 1::2], torch.ones(pe[0, 1::2].shape))


def test_encoder_block_with_padding_mask():
    block = TransformerEncoderBlock(dim=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[:, 7:] = 0
    y = block(x, attention_mask=mask)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
