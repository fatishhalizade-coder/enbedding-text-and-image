"""Transformer text embedding network.

Pipeline (Sentence-BERT / MiniLM style):

    text → BPE tokens → token+pos embeddings → N× TransformerEncoder
         → pooling (mean | cls | max) → projection → L2 normalize

References
----------
* Reimers & Gurevych, Sentence-BERT (EMNLP 2019)
* Vaswani et al., Attention Is All You Need (NeurIPS 2017)
* huggingface/sentence-transformers
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from dual_embeddings.common.transformer import (
    TransformerEncoderBlock,
    sinusoidal_position_encoding,
)
from dual_embeddings.text.tokenizer import TextTokenizer, TokenizerConfig


@dataclass
class TextEmbeddingConfig:
    vocab_size: int = 8000
    max_position_embeddings: int = 256
    hidden_size: int = 256
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    intermediate_size_ratio: float = 4.0
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    embedding_dim: int = 256
    pooling: str = "mean"  # mean | cls | max
    pad_token_id: int = 0
    use_learned_positions: bool = True
    normalize: bool = True


class TextEmbeddingModel(nn.Module):
    """Bidirectional Transformer encoder that maps text → dense embeddings."""

    def __init__(
        self,
        config: Optional[TextEmbeddingConfig] = None,
        tokenizer: Optional[TextTokenizer] = None,
    ) -> None:
        super().__init__()
        self.config = config or TextEmbeddingConfig()
        cfg = self.config

        if cfg.pooling not in {"mean", "cls", "max"}:
            raise ValueError(f"Unsupported pooling: {cfg.pooling}")

        self.tokenizer = tokenizer
        self.token_embeddings = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id
        )
        self.token_type_embeddings = nn.Embedding(2, cfg.hidden_size)

        if cfg.use_learned_positions:
            self.position_embeddings = nn.Embedding(
                cfg.max_position_embeddings, cfg.hidden_size
            )
            self.register_buffer(
                "position_ids",
                torch.arange(cfg.max_position_embeddings).unsqueeze(0),
                persistent=False,
            )
        else:
            pe = sinusoidal_position_encoding(
                cfg.max_position_embeddings, cfg.hidden_size
            )
            self.register_buffer("sinusoidal_pe", pe, persistent=False)
            self.position_embeddings = None

        self.embed_norm = nn.LayerNorm(cfg.hidden_size)
        self.embed_drop = nn.Dropout(cfg.hidden_dropout_prob)

        self.layers = nn.ModuleList(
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
        self.final_norm = nn.LayerNorm(cfg.hidden_size)

        self.projection = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.embedding_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].fill_(0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def embed_tokens(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"max_position_embeddings={self.config.max_position_embeddings}"
            )

        x = self.token_embeddings(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        x = x + self.token_type_embeddings(token_type_ids)

        if self.position_embeddings is not None:
            pos = self.position_ids[:, :seq_len]
            x = x + self.position_embeddings(pos)
        else:
            x = x + self.sinusoidal_pe[:seq_len].unsqueeze(0)

        return self.embed_drop(self.embed_norm(x))

    def encode_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward from token ids → ``(B, embedding_dim)`` embeddings."""
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        hidden = self.embed_tokens(input_ids, token_type_ids=token_type_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attention_mask)
        hidden = self.final_norm(hidden)

        pooled = self._pool(hidden, attention_mask)
        emb = self.projection(pooled)
        if self.config.normalize:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def _pool(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
        pooling = self.config.pooling

        if pooling == "cls":
            return hidden[:, 0]

        if pooling == "max":
            hidden = hidden.masked_fill(mask == 0, float("-inf"))
            return hidden.max(dim=1).values

        # mean pooling (Sentence-BERT default)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encode_tokens(input_ids, attention_mask, token_type_ids)

    @torch.inference_mode()
    def embed(
        self,
        texts: Union[str, Sequence[str]],
        max_length: Optional[int] = None,
        batch_size: int = 32,
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """High-level API: raw string(s) → embedding tensor ``(N, D)``.

        ``device`` only places the encoded inputs; the model keeps whatever
        device it is already on. Call ``model.to(device)`` first, then pass the
        same ``device`` here, otherwise inputs and weights end up on different
        devices.
        """
        if self.tokenizer is None:
            raise RuntimeError(
                "No tokenizer attached. Pass a TextTokenizer to the constructor "
                "or call model.attach_tokenizer(tokenizer)."
            )
        if isinstance(texts, str):
            texts = [texts]
        if len(texts) == 0:
            raise ValueError("embed() received an empty sequence of texts")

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
                "would move the inputs elsewhere. Call model.to(device) before "
                "embedding, or omit the device argument."
            )
        max_length = max_length or self.config.max_position_embeddings
        was_training = self.training
        self.eval()

        outputs: List[torch.Tensor] = []
        try:
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                batch = self.tokenizer.batch_encode(
                    chunk, max_length=max_length, return_tensors="pt"
                )
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs.append(self.encode_tokens(input_ids, attention_mask))
        finally:
            self.train(was_training)
        return torch.cat(outputs, dim=0)

    def attach_tokenizer(self, tokenizer: TextTokenizer) -> None:
        if len(tokenizer) != self.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size={len(tokenizer)} does not match "
                f"model vocab_size={self.config.vocab_size}"
            )
        self.tokenizer = tokenizer
        self.config.pad_token_id = tokenizer.pad_id

    def save_pretrained(self, directory: Union[str, Path]) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "pytorch_model.bin")
        (path / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2), encoding="utf-8"
        )
        if self.tokenizer is not None:
            self.tokenizer.save(path / "tokenizer")

    @classmethod
    def from_pretrained(
        cls,
        directory: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> "TextEmbeddingModel":
        path = Path(directory)
        cfg = TextEmbeddingConfig(**json.loads((path / "config.json").read_text()))
        tokenizer = None
        tok_dir = path / "tokenizer"
        if tok_dir.exists():
            tokenizer = TextTokenizer.load(tok_dir)
        model = cls(config=cfg, tokenizer=tokenizer)
        state = torch.load(
            path / "pytorch_model.bin",
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state)
        return model

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (
            p for p in self.parameters() if p.requires_grad
        )
        return sum(p.numel() for p in params)

    @staticmethod
    def create_tiny(vocab_size: int = 8000) -> "TextEmbeddingModel":
        """Small preset suitable for demos / CI / CPU."""
        cfg = TextEmbeddingConfig(
            vocab_size=vocab_size,
            max_position_embeddings=128,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            embedding_dim=128,
            pooling="mean",
        )
        return TextEmbeddingModel(cfg)

    @staticmethod
    def create_small(vocab_size: int = 16000) -> "TextEmbeddingModel":
        cfg = TextEmbeddingConfig(
            vocab_size=vocab_size,
            max_position_embeddings=256,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            embedding_dim=256,
            pooling="mean",
        )
        return TextEmbeddingModel(cfg)

    @staticmethod
    def create_base(vocab_size: int = 32000) -> "TextEmbeddingModel":
        cfg = TextEmbeddingConfig(
            vocab_size=vocab_size,
            max_position_embeddings=512,
            hidden_size=512,
            num_hidden_layers=6,
            num_attention_heads=8,
            embedding_dim=512,
            pooling="mean",
        )
        return TextEmbeddingModel(cfg)


def build_text_stack(
    corpus: Sequence[str],
    preset: str = "tiny",
    vocab_size: Optional[int] = None,
) -> tuple[TextTokenizer, TextEmbeddingModel]:
    """Train a tokenizer on ``corpus`` and build a matching embedding network."""
    presets = {
        "tiny": (TextEmbeddingModel.create_tiny, 8000),
        "small": (TextEmbeddingModel.create_small, 16000),
        "base": (TextEmbeddingModel.create_base, 32000),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(presets)}")
    factory, default_vocab = presets[preset]
    vs = vocab_size or default_vocab

    tokenizer = TextTokenizer(config=TokenizerConfig(vocab_size=vs))
    tokenizer.train(corpus, vocab_size=vs)
    model = factory(vocab_size=len(tokenizer))
    model.attach_tokenizer(tokenizer)
    return tokenizer, model
