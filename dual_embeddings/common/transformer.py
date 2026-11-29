"""Shared Transformer blocks (Vaswani et al., 2017) with Pre-LN residuals.

Used by both the text encoder and the Vision Transformer image encoder so the
two networks stay architecturally consistent while remaining independently
trainable and publishable.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_position_encoding(max_len: int, dim: int) -> torch.Tensor:
    """Classic sinusoidal positional encodings from Attention Is All You Need.

    Supports even and odd ``dim``: with an odd width the last column keeps only
    the sine term, so ``cos`` uses the first ``dim // 2`` frequencies.
    """
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    if dim > 1:
        cos_term = div_term[:-1] if dim % 2 else div_term
        pe[:, 1::2] = torch.cos(position * cos_term)
    return pe


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional padding / causal mask."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: ``(B, T, D)``
            attention_mask: ``(B, T)`` with ``1`` = keep, ``0`` = pad.
                Broadcast to ``(B, 1, 1, T)`` so pads never attend.
        """
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, Hd)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, T, T)

        if attention_mask is not None:
            # True where we must block attention
            key_padding = attention_mask == 0  # (B, T)
            attn = attn.masked_fill(key_padding[:, None, None, :], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        # Rows that were entirely -inf (all-pad keys) become NaN; zero them.
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, self.dim)
        out = self.proj_drop(self.proj(out))
        return out


class FeedForward(nn.Module):
    """Position-wise MLP with GELU (as in BERT / ViT)."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block (Wang et al. / ViT / modern BERT)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=attn_dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.drop_path = nn.Identity()  # hook for stochastic depth if needed

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), attention_mask=attention_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
