"""Cosine similarity helpers shared by text and image embeddings."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Pairwise cosine similarity.

    * If ``a`` is ``(D,)`` and ``b`` is ``(D,)`` → scalar (0-dim tensor)
    * If ``a`` is ``(N, D)`` and ``b`` is ``(M, D)`` → ``(N, M)`` matrix
    * If exactly one input is 1-D, it is treated as a batch of one
      (``(D,)`` vs ``(M, D)`` → ``(1, M)``)
    """
    both_vectors = a.ndim == 1 and b.ndim == 1
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    a = F.normalize(a, p=2, dim=-1, eps=eps)
    b = F.normalize(b, p=2, dim=-1, eps=eps)
    sims = a @ b.transpose(0, 1)
    return sims.squeeze() if both_vectors else sims


def top_k_similar(
    query: torch.Tensor,
    gallery: torch.Tensor,
    k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(scores, indices)`` of the top-k gallery items for each query."""
    sims = cosine_similarity(query, gallery)
    k = min(k, sims.shape[-1])
    return torch.topk(sims, k=k, dim=-1)
