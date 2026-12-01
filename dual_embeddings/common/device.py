"""Device resolution shared by the text and image embedding models."""

from __future__ import annotations

from typing import Optional, Union

import torch

#: Device types where an omitted index means "the current device", not "index 0".
_INDEXED_TYPES = ("cuda", "xpu")


def _current_index(device_type: str) -> int:
    """Index that a bare ``torch.device("<type>")`` actually resolves to."""
    current_device = getattr(getattr(torch, device_type, None), "current_device", None)
    if callable(current_device):
        try:
            return int(current_device())
        except Exception:  # pragma: no cover - backend without a live device
            pass
    return 0


def _device_index(device: torch.device) -> Optional[int]:
    if device.type in _INDEXED_TYPES:
        return device.index if device.index is not None else _current_index(device.type)
    return device.index


def resolve_embed_device(
    device: Optional[Union[str, torch.device]],
    model_device: torch.device,
    *,
    payload: str = "inputs",
) -> torch.device:
    """Return the concrete device ``payload`` should be moved to.

    ``torch.device("cuda")`` carries ``index=None`` and means *the current CUDA
    device*, so comparing ``torch.device`` objects directly would accept a model
    on ``cuda:1`` together with a payload on the current ``cuda:0``. The index is
    therefore resolved before comparing, and the returned device always names an
    explicit index when the backend has one.

    Raises ``RuntimeError`` when ``device`` targets anything other than the
    device the model weights are on.
    """
    if device is None:
        return model_device

    target = torch.device(device)
    target_index = _device_index(target)
    model_index = _device_index(model_device)
    if (target.type, target_index) != (model_device.type, model_index):
        raise RuntimeError(
            f"Model weights are on {model_device} but embed(device={target}) "
            f"would move the {payload} elsewhere. Call model.to(device) before "
            "embedding, or omit the device argument."
        )
    if target.index is None and target_index is not None:
        return torch.device(target.type, target_index)
    return target
