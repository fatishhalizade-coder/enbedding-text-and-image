"""Vision Transformer image embedding network.

Pipeline (Dosovitskiy et al., 2020 + CLIP-style projection):

    image → patchify (Conv2d) → +[CLS] → +pos → N× Pre-LN Transformer
          → LN([CLS]) → linear projection → L2 normalize

References
----------
* Dosovitskiy et al., An Image is Worth 16x16 Words (ICLR 2021)
* Radford et al., CLIP (ICML 2021)
* huggingface/transformers modeling_vit.py
* HarryChen1995/Vision-Encoder (from-scratch ViT / CLIP)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from dual_embeddings.common.transformer import TransformerEncoderBlock
from dual_embeddings.image.preprocess import (
    ImageInput,
    ImagePreprocessor,
    is_pil_image,
)


@dataclass
class ImageEmbeddingConfig:
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    hidden_size: int = 384
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    intermediate_size_ratio: float = 4.0
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    embedding_dim: int = 256
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size})"
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )

    @property
    def num_patches(self) -> int:
        side = self.image_size // self.patch_size
        return side * side


class PatchEmbedding(nn.Module):
    """Split image into non-overlapping patches and project to ``hidden_size``.

    Implemented as ``Conv2d(kernel=stride=patch_size)`` — equivalent to flatten
    + linear, matching the ViT paper and Hugging Face ViT.
    """

    def __init__(
        self,
        image_size: int,
        patch_size: int,
        in_channels: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.projection = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) → (B, D, Gh, Gw) → (B, N, D)
        x = self.projection(pixel_values)
        return x.flatten(2).transpose(1, 2)


class ImageEmbeddingModel(nn.Module):
    """Vision Transformer that maps images → dense L2-normalized embeddings."""

    def __init__(
        self,
        config: Optional[ImageEmbeddingConfig] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        super().__init__()
        self.config = config or ImageEmbeddingConfig()
        cfg = self.config

        self.preprocessor = preprocessor or ImagePreprocessor(image_size=cfg.image_size)

        self.patch_embed = PatchEmbedding(
            image_size=cfg.image_size,
            patch_size=cfg.patch_size,
            in_channels=cfg.in_channels,
            hidden_size=cfg.hidden_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, cfg.num_patches + 1, cfg.hidden_size)
        )
        self.pos_drop = nn.Dropout(cfg.hidden_dropout_prob)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    dim=cfg.hidden_size,
                    num_heads=cfg.num_attention_heads,
                    mlp_ratio=cfg.intermediate_size_ratio,
                    dropout=cfg.hidden_dropout_prob,
                    attn_dropout=cfg.attention_probs_dropout_prob,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.projection = nn.Linear(cfg.hidden_size, cfg.embedding_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                # Fan-out init as in ViT implementations
                fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return full token sequence ``(B, 1+N, D)`` after the final LayerNorm."""
        bsz = pixel_values.shape[0]
        x = self.patch_embed(pixel_values)
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x, attention_mask=None)
        return self.norm(x)

    def encode_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``(B, C, H, W)`` → ``(B, embedding_dim)``."""
        tokens = self.forward_features(pixel_values)
        cls = tokens[:, 0]
        emb = self.projection(cls)
        if self.config.normalize:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.encode_pixels(pixel_values)

    @torch.inference_mode()
    def embed(
        self,
        images: Union[ImageInput, Sequence[ImageInput]],
        batch_size: int = 16,
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """High-level API: path / PIL / tensor → ``(N, D)`` embeddings.

        Accepts a single ``(C, H, W)`` tensor or a ``(B, C, H, W)`` batch. Every
        input — tensor or not — goes through the same preprocessing (resize to
        ``image_size`` + optional ImageNet normalization), so a batch tensor and
        its individual images produce identical embeddings. Tensors may hold
        values in ``[0, 1]`` or ``[0, 255]`` (``uint8`` is scaled automatically).

        ``device`` only places the preprocessed pixel batch; the model keeps
        whatever device it is already on. Call ``model.to(device)`` first, then
        pass the same ``device`` here, otherwise pixels and weights end up on
        different devices.
        """
        if isinstance(images, (str, Path)) or is_pil_image(images):
            images = [images]  # type: ignore[list-item]
        elif isinstance(images, torch.Tensor):
            if images.ndim == 3:
                images = [images]
            elif images.ndim == 4:
                # Unbatch so the per-image preprocessing path is reused.
                images = list(images)
            else:
                raise ValueError(
                    "Expected a (C, H, W) image or a (B, C, H, W) batch tensor, "
                    f"got shape {tuple(images.shape)}"
                )

        model_device = next(self.parameters()).device
        device = torch.device(device) if device is not None else model_device
        wrong_device = device.type != model_device.type or (
            device.index is not None
            and model_device.index is not None
            and device.index != model_device.index
        )
        if wrong_device:
            raise RuntimeError(
                f"Model weights are on {model_device} but embed(device={device}) "
                "would move the pixels elsewhere. Call model.to(device) before "
                "embedding, or omit the device argument."
            )
        seq = list(images)  # type: ignore[arg-type]
        if len(seq) == 0:
            raise ValueError("embed() received an empty sequence of images")
        was_training = self.training
        self.eval()

        outputs: List[torch.Tensor] = []
        try:
            for start in range(0, len(seq), batch_size):
                chunk = seq[start : start + batch_size]
                pixels = self.preprocessor.batch(chunk, device=device)
                outputs.append(self.encode_pixels(pixels))
        finally:
            self.train(was_training)
        return torch.cat(outputs, dim=0)

    def save_pretrained(self, directory: Union[str, Path]) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "pytorch_model.bin")
        (path / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2), encoding="utf-8"
        )
        (path / "preprocessor_config.json").write_text(
            json.dumps(self.preprocessor.state_dict(), indent=2), encoding="utf-8"
        )

    @classmethod
    def from_pretrained(
        cls,
        directory: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> "ImageEmbeddingModel":
        path = Path(directory)
        cfg = ImageEmbeddingConfig(**json.loads((path / "config.json").read_text()))
        prep = ImagePreprocessor.from_state_dict(
            json.loads((path / "preprocessor_config.json").read_text())
        )
        model = cls(config=cfg, preprocessor=prep)
        state = torch.load(
            path / "pytorch_model.bin",
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state)
        return model

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(p.numel() for p in params)

    @staticmethod
    def create_tiny() -> "ImageEmbeddingModel":
        """CPU-friendly demo preset (32×32, tiny ViT)."""
        cfg = ImageEmbeddingConfig(
            image_size=32,
            patch_size=8,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            embedding_dim=128,
        )
        return ImageEmbeddingModel(cfg, ImagePreprocessor(image_size=32))

    @staticmethod
    def create_small() -> "ImageEmbeddingModel":
        cfg = ImageEmbeddingConfig(
            image_size=224,
            patch_size=16,
            hidden_size=384,
            num_hidden_layers=6,
            num_attention_heads=6,
            embedding_dim=256,
        )
        return ImageEmbeddingModel(cfg)

    @staticmethod
    def create_base() -> "ImageEmbeddingModel":
        """ViT-Base/16 scale (≈86M backbone params before projection)."""
        cfg = ImageEmbeddingConfig(
            image_size=224,
            patch_size=16,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            embedding_dim=512,
        )
        return ImageEmbeddingModel(cfg)
