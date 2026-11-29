"""Byte-level BPE tokenizer for the text embedding network.

Design notes (aligned with Hugging Face Tokenizers / GPT-2-style BPE):

* Operates on UTF-8 bytes so any Unicode script (including Persian / Arabic)
  is representable without an unknown-token explosion.
* Learns merge rules from a corpus with the classic count-based BPE algorithm
  (Sennrich et al., 2016).
* Emits ``input_ids`` and ``attention_mask`` ready for the Transformer encoder.

Special tokens: ``<pad>``, ``<unk>``, ``<bos>``, ``<eos>``, ``<cls>``, ``<sep>``.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<cls>", "<sep>")


@dataclass
class TokenizerConfig:
    vocab_size: int = 8000
    min_frequency: int = 2
    lowercase: bool = False
    add_bos: bool = False
    add_eos: bool = True
    add_cls: bool = True


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 byte↔unicode map so every byte has a printable single-char form."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


def _get_word_tokens(text: str) -> List[str]:
    """Split on whitespace / punctuation while keeping Persian/Arabic letters intact.

    Prefer the ``regex`` package (Unicode property escapes). Fall back to
    ``re`` with an explicit Persian/Arabic + word-character pattern.
    """
    # ``\p{L}`` / ``\p{N}`` require the third-party ``regex`` package.
    try:
        import regex as rx  # type: ignore

        return rx.findall(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            text,
        )
    except ImportError:
        return re.findall(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\w\u0600-\u06FF]+| ?\d+| ?[^\s\w\u0600-\u06FF]+|\s+(?!\S)|\s+""",
            text,
            flags=re.UNICODE,
        )


def _encode_word_to_bytes(word: str) -> Tuple[str, ...]:
    return tuple(_BYTE_ENCODER[b] for b in word.encode("utf-8"))


def _pair_stats(words: Dict[Tuple[str, ...], int]) -> Counter:
    stats: Counter = Counter()
    for word, freq in words.items():
        for i in range(len(word) - 1):
            stats[(word[i], word[i + 1])] += freq
    return stats


def _merge_pair(
    pair: Tuple[str, str],
    words: Dict[Tuple[str, ...], int],
) -> Dict[Tuple[str, ...], int]:
    a, b = pair
    merged = a + b
    new_words: Dict[Tuple[str, ...], int] = {}
    for word, freq in words.items():
        w = list(word)
        i = 0
        out: List[str] = []
        while i < len(w):
            if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                out.append(merged)
                i += 2
            else:
                out.append(w[i])
                i += 1
        new_words[tuple(out)] = freq
    return new_words


class TextTokenizer:
    """Trainable byte-level BPE tokenizer with encode / decode / save / load."""

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        config: Optional[TokenizerConfig] = None,
    ) -> None:
        self.config = config or TokenizerConfig()
        self.merges: List[Tuple[str, str]] = merges or []
        self.bpe_ranks = {pair: i for i, pair in enumerate(self.merges)}

        if vocab is None:
            # Bootstrap with specials + all 256 bytes.
            self.vocab: Dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
            for b in range(256):
                ch = _BYTE_ENCODER[b]
                if ch not in self.vocab:
                    self.vocab[ch] = len(self.vocab)
        else:
            self.vocab = dict(vocab)

        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.pad_id = self.vocab["<pad>"]
        self.unk_id = self.vocab["<unk>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]
        self.cls_id = self.vocab["<cls>"]
        self.sep_id = self.vocab["<sep>"]

    # ------------------------------------------------------------------ train
    def train(self, texts: Iterable[str], vocab_size: Optional[int] = None) -> "TextTokenizer":
        """Learn BPE merges from a raw text corpus."""
        target = vocab_size or self.config.vocab_size
        if target < len(SPECIAL_TOKENS) + 256:
            raise ValueError(
                f"vocab_size must be >= {len(SPECIAL_TOKENS) + 256} "
                "(specials + byte alphabet)"
            )

        words: Dict[Tuple[str, ...], int] = defaultdict(int)
        for text in texts:
            if self.config.lowercase:
                text = text.lower()
            for word in _get_word_tokens(text):
                if not word or word.isspace():
                    continue
                words[_encode_word_to_bytes(word)] += 1

        # Drop rare whole-words before merging to keep training stable.
        words = {
            w: f for w, f in words.items() if f >= self.config.min_frequency
        } or dict(words)

        merges: List[Tuple[str, str]] = []
        vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for b in range(256):
            ch = _BYTE_ENCODER[b]
            if ch not in vocab:
                vocab[ch] = len(vocab)

        while len(vocab) < target:
            stats = _pair_stats(words)
            if not stats:
                break
            best, count = stats.most_common(1)[0]
            if count < self.config.min_frequency:
                break
            words = _merge_pair(best, words)
            merges.append(best)
            token = best[0] + best[1]
            if token not in vocab:
                vocab[token] = len(vocab)

        self.merges = merges
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.vocab = vocab
        self.id_to_token = {i: t for t, i in vocab.items()}
        self.config.vocab_size = len(vocab)
        return self

    # ------------------------------------------------------------------ BPE
    def _bpe(self, token: str) -> List[str]:
        if not token:
            return []
        word: Tuple[str, ...] = tuple(token)
        if len(word) == 1:
            return list(word)

        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            ranked = [(self.bpe_ranks[p], p) for p in pairs if p in self.bpe_ranks]
            if not ranked:
                break
            _, bigram = min(ranked, key=lambda x: x[0])
            a, b = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return list(word)

    def tokenize(self, text: str) -> List[str]:
        if self.config.lowercase:
            text = text.lower()
        pieces: List[str] = []
        for word in _get_word_tokens(text):
            if not word or word.isspace():
                continue
            byte_chars = "".join(_BYTE_ENCODER[b] for b in word.encode("utf-8"))
            pieces.extend(self._bpe(byte_chars))
        return pieces

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> List[int]:
        return [self.vocab.get(t, self.unk_id) for t in tokens]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token.get(i, "<unk>") for i in ids]

    def encode(
        self,
        text: str,
        max_length: Optional[int] = 128,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Union[List[int], "torch.Tensor"]]:
        """Encode a single string into ``input_ids`` / ``attention_mask``."""
        tokens = self.tokenize(text)
        ids = self.convert_tokens_to_ids(tokens)

        if self.config.add_cls:
            ids = [self.cls_id] + ids
        if self.config.add_bos and not self.config.add_cls:
            ids = [self.bos_id] + ids
        if self.config.add_eos:
            ids = ids + [self.eos_id]

        if truncation and max_length is not None and len(ids) > max_length:
            # Keep CLS at front and EOS at end when present.
            if self.config.add_eos and max_length >= 2:
                ids = ids[: max_length - 1] + [self.eos_id]
            else:
                ids = ids[:max_length]

        attn = [1] * len(ids)
        if padding and max_length is not None and len(ids) < max_length:
            pad_n = max_length - len(ids)
            ids = ids + [self.pad_id] * pad_n
            attn = attn + [0] * pad_n

        out: Dict[str, Union[List[int], "torch.Tensor"]] = {
            "input_ids": ids,
            "attention_mask": attn,
        }
        if return_tensors == "pt":
            import torch

            out = {k: torch.tensor([v], dtype=torch.long) for k, v in out.items()}
        return out

    def batch_encode(
        self,
        texts: Sequence[str],
        max_length: int = 128,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> Dict[str, Union["torch.Tensor", List[List[int]]]]:
        """Encode a batch of strings into ``input_ids`` / ``attention_mask``.

        ``padding=True`` pads every row to ``max_length``, so the rows always
        have equal length. ``padding=False`` keeps the natural length of each
        row: ``return_tensors=None`` returns nested Python lists, while
        ``return_tensors="pt"`` is only possible when all rows happen to be the
        same length and raises ``ValueError`` otherwise, because a tensor
        cannot hold ragged rows.
        """
        batch_ids: List[List[int]] = []
        batch_mask: List[List[int]] = []
        for text in texts:
            enc = self.encode(
                text,
                max_length=max_length,
                padding=padding,
                truncation=truncation,
                return_tensors=None,
            )
            batch_ids.append(enc["input_ids"])  # type: ignore[arg-type]
            batch_mask.append(enc["attention_mask"])  # type: ignore[arg-type]

        if return_tensors != "pt":
            return {"input_ids": batch_ids, "attention_mask": batch_mask}

        lengths = {len(ids) for ids in batch_ids}
        if len(lengths) > 1:
            raise ValueError(
                "batch_encode(return_tensors='pt') cannot stack texts of "
                f"different token lengths (got {sorted(lengths)}). Pass "
                "padding=True to pad to max_length, or return_tensors=None "
                "to get nested lists."
            )

        import torch

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        specials = set(SPECIAL_TOKENS)
        for i in ids:
            tok = self.id_to_token.get(int(i), "<unk>")
            if skip_special_tokens and tok in specials:
                continue
            tokens.append(tok)
        text_bytes = bytearray()
        for tok in tokens:
            for ch in tok:
                if ch in _BYTE_DECODER:
                    text_bytes.append(_BYTE_DECODER[ch])
        return text_bytes.decode("utf-8", errors="replace")

    # ----------------------------------------------------------- persistence
    def save(self, directory: Union[str, Path]) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "vocab.json").write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        merges_path = path / "merges.txt"
        with merges_path.open("w", encoding="utf-8") as f:
            f.write("#version: 0.1\n")
            for a, b in self.merges:
                f.write(f"{a} {b}\n")
        (path / "tokenizer_config.json").write_text(
            json.dumps(asdict(self.config), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Union[str, Path]) -> "TextTokenizer":
        path = Path(directory)
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        merges: List[Tuple[str, str]] = []
        for line in (path / "merges.txt").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            a, b = line.rstrip("\n").split(" ")
            merges.append((a, b))
        cfg_raw = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        config = TokenizerConfig(**cfg_raw)
        return cls(vocab=vocab, merges=merges, config=config)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def __repr__(self) -> str:
        return (
            f"TextTokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, config={self.config})"
        )
