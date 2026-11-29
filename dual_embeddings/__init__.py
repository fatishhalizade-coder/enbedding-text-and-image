"""Dual Embeddings — separate neural networks for text and image embeddings.

Two independent pipelines:

* ``dual_embeddings.text``  — tokenize → Transformer encoder → embedding
* ``dual_embeddings.image`` — preprocess → Vision Transformer → embedding

Inspired by Sentence-Transformers, Hugging Face Tokenizers, ViT (Dosovitskiy et
al., 2020), and CLIP-style L2-normalized embedding spaces.
"""

from dual_embeddings.__version__ import __version__
from dual_embeddings.image import ImageEmbeddingModel, ImagePreprocessor
from dual_embeddings.text import TextEmbeddingModel, TextTokenizer

__all__ = [
    "TextTokenizer",
    "TextEmbeddingModel",
    "ImagePreprocessor",
    "ImageEmbeddingModel",
    "__version__",
]
