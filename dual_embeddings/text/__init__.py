"""Standalone text pipeline: tokenize → Transformer → embedding."""

from dual_embeddings.text.model import TextEmbeddingConfig, TextEmbeddingModel
from dual_embeddings.text.tokenizer import TextTokenizer

__all__ = [
    "TextTokenizer",
    "TextEmbeddingConfig",
    "TextEmbeddingModel",
]
