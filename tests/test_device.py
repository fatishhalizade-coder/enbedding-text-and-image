"""Tests for ``embed(device=...)`` resolution, including multi-GPU indices."""

from __future__ import annotations

import pytest
import torch

from dual_embeddings.common.device import resolve_embed_device


def test_omitted_device_uses_model_device() -> None:
    assert resolve_embed_device(None, torch.device("cpu")) == torch.device("cpu")


def test_matching_cpu_is_accepted() -> None:
    model_device = torch.device("cpu")
    assert resolve_embed_device("cpu", model_device) == model_device
    assert resolve_embed_device(torch.device("cpu"), model_device) == model_device


def test_different_device_type_is_rejected() -> None:
    with pytest.raises(RuntimeError, match=r"Call model\.to\(device\)"):
        resolve_embed_device("cuda", torch.device("cpu"), payload="texts")


def test_bare_cuda_resolves_to_the_current_device(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert resolve_embed_device("cuda", torch.device("cuda:0")) == torch.device("cuda:0")


def test_bare_cuda_rejects_a_model_on_another_gpu(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="cuda:1"):
        resolve_embed_device("cuda", torch.device("cuda:1"))


def test_mismatched_explicit_index_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="cuda:1"):
        resolve_embed_device("cuda:0", torch.device("cuda:1"))


def test_matching_explicit_index_is_accepted() -> None:
    assert resolve_embed_device("cuda:1", torch.device("cuda:1")) == torch.device("cuda:1")
