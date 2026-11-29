"""Image loading and normalization for the Vision Transformer encoder.

Keeps the ImageNet / ViT conventions that matter for the embedding maths
(``[0, 1]`` float RGB, channel-wise mean / std) but resizes differently: the
image is stretched directly to ``image_size`` x ``image_size``, so the aspect
ratio is **not** preserved and nothing is cropped.

* resize to a square ``image_size`` x ``image_size`` (squash, no crop)
* convert to RGB float tensor in ``[0, 1]``
* channel-wise normalize with ImageNet mean / std (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

PathLike = Union[str, Path]
ImageInput = Union[PathLike, "Image.Image", torch.Tensor]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def is_pil_image(obj: object) -> bool:
    """Return ``True`` only for ``PIL.Image.Image`` instances.

    Do **not** use ``hasattr(obj, "mode")`` as a PIL test: ``torch.Tensor``
    also exposes a ``mode`` method, so tensors would be mistaken for images.
    """
    from PIL import Image

    return isinstance(obj, Image.Image)


class ImagePreprocessor:
    """Deterministic image → ``(C, H, W)`` float tensor transform."""

    def __init__(
        self,
        image_size: int = 224,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        normalize: bool = True,
    ) -> None:
        self.image_size = image_size
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.normalize = normalize

    def _load_pil(self, source: ImageInput):
        from PIL import Image

        if is_pil_image(source):
            return source.convert("RGB")
        if isinstance(source, (str, Path)):
            return Image.open(source).convert("RGB")
        if isinstance(source, torch.Tensor):
            raise TypeError("Use preprocess_tensor for torch.Tensor inputs")
        raise TypeError(f"Unsupported image input type: {type(source)}")

    def _pil_to_tensor(self, image) -> torch.Tensor:
        import numpy as np

        arr = np.asarray(image, dtype="float32") / 255.0  # H, W, C
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # C, H, W
        return tensor

    def resize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Bilinear resize a ``(C, H, W)`` or ``(B, C, H, W)`` tensor."""
        squeezed = False
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
            squeezed = True
        out = F.interpolate(
            tensor.float(),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return out.squeeze(0) if squeezed else out

    def normalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.normalize:
            return tensor
        # Shape mean/std for (C,H,W) or (B,C,H,W)
        view_shape = (1, -1, 1, 1) if tensor.ndim == 4 else (-1, 1, 1)
        mean = torch.tensor(self.mean, dtype=tensor.dtype, device=tensor.device).view(
            *view_shape
        )
        std = torch.tensor(self.std, dtype=tensor.dtype, device=tensor.device).view(
            *view_shape
        )
        return (tensor - mean) / std

    def preprocess_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Accept ``(C,H,W)`` or ``(B,C,H,W)`` in ``[0,1]`` or ``[0,255]``."""
        if tensor.dtype == torch.uint8:
            tensor = tensor.float() / 255.0
        else:
            tensor = tensor.float()
            if tensor.max() > 1.5:
                tensor = tensor / 255.0
        tensor = self.resize(tensor)
        return self.normalize_tensor(tensor)

    def __call__(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            return self.preprocess_tensor(image)
        pil = self._load_pil(image)
        # Pillow resize first (higher quality LANCZOS), then tensor path.
        pil = pil.resize((self.image_size, self.image_size))
        tensor = self._pil_to_tensor(pil)
        return self.normalize_tensor(tensor)

    def batch(
        self,
        images: Sequence[ImageInput],
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        tensors = [self(img) for img in images]
        batch = torch.stack(tensors, dim=0)
        if device is not None:
            batch = batch.to(device)
        return batch

    def state_dict(self) -> dict:
        return {
            "image_size": self.image_size,
            "mean": list(self.mean),
            "std": list(self.std),
            "normalize": self.normalize,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ImagePreprocessor":
        return cls(
            image_size=state["image_size"],
            mean=tuple(state["mean"]),
            std=tuple(state["std"]),
            normalize=state.get("normalize", True),
        )
