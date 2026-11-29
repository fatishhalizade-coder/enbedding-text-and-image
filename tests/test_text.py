"""Unit tests for the text tokenizer + embedding network."""

from __future__ import annotations

import pytest
import torch

from dual_embeddings.similarity import cosine_similarity
from dual_embeddings.text.model import TextEmbeddingModel, build_text_stack
from dual_embeddings.text.tokenizer import TextTokenizer, TokenizerConfig


CORPUS = [
    "hello world",
    "سلام دنیا",
    "neural embedding network",
    "شبکه عصبی امبدینگ",
    "cats and dogs",
    "گربه و سگ",
]


def test_tokenizer_train_encode_decode(tmp_path):
    tok = TextTokenizer(config=TokenizerConfig(vocab_size=500, min_frequency=1))
    tok.train(CORPUS, vocab_size=500)
    assert tok.vocab_size <= 500
    assert tok.vocab_size >= 256 + 6

    enc = tok.encode("hello world", max_length=32, return_tensors="pt")
    assert enc["input_ids"].shape == (1, 32)
    assert enc["attention_mask"].sum() > 0

    ids = tok.encode("سلام دنیا", max_length=None, padding=False)["input_ids"]
    assert tok.unk_id not in ids
    assert tok.decode(ids) == "سلام دنیا"

    tok.save(tmp_path / "tok")
    tok2 = TextTokenizer.load(tmp_path / "tok")
    assert tok2.vocab_size == tok.vocab_size
    assert tok2.encode("hello")["input_ids"] == tok.encode("hello")["input_ids"]


def test_batch_encode_without_padding():
    tok = TextTokenizer(config=TokenizerConfig(vocab_size=500, min_frequency=1))
    tok.train(CORPUS, vocab_size=500)

    texts = ["hello", "سلام دنیا", "neural embedding network"]
    batch = tok.batch_encode(texts, padding=False, return_tensors=None)
    lengths = [len(ids) for ids in batch["input_ids"]]
    assert len(set(lengths)) > 1  # genuinely ragged input
    assert lengths == [len(mask) for mask in batch["attention_mask"]]
    for ids, text in zip(batch["input_ids"], texts):
        assert tok.decode(ids) == text

    # A ragged batch cannot be represented as a single tensor.
    with pytest.raises(ValueError, match="different token lengths"):
        tok.batch_encode(texts, padding=False, return_tensors="pt")


def test_text_embedding_forward_and_normalize():
    tokenizer, model = build_text_stack(CORPUS, preset="tiny", vocab_size=600)
    model.eval()

    batch = tokenizer.batch_encode(["hello world", "سلام دنیا"], max_length=64)
    emb = model(batch["input_ids"], batch["attention_mask"])
    assert emb.shape == (2, model.config.embedding_dim)
    norms = emb.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_text_embed_api_and_save(tmp_path):
    tokenizer, model = build_text_stack(CORPUS, preset="tiny", vocab_size=600)
    emb = model.embed(["hello", "world", "سلام"])
    assert emb.shape[0] == 3

    model.save_pretrained(tmp_path / "text")
    loaded = TextEmbeddingModel.from_pretrained(tmp_path / "text")
    emb2 = loaded.embed(["hello", "world", "سلام"])
    assert torch.allclose(emb, emb2, atol=1e-5)


def test_cosine_similarity_shape():
    a = torch.randn(3, 16)
    b = torch.randn(5, 16)
    sims = cosine_similarity(a, b)
    assert sims.shape == (3, 5)
    assert cosine_similarity(a[0], b[0]).ndim == 0
    assert cosine_similarity(a[0], b).shape == (1, 5)


def test_embed_restores_training_mode():
    tokenizer, model = build_text_stack(CORPUS, preset="tiny", vocab_size=600)
    model.train()
    model.embed(["hello"])
    assert model.training is True
