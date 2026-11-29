"""CLI: train a BPE tokenizer from a plain-text corpus (one document per line)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dual_embeddings.text.tokenizer import TextTokenizer, TokenizerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer")
    parser.add_argument("--corpus", type=Path, required=True, help="UTF-8 text file")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--lowercase", action="store_true")
    args = parser.parse_args()

    # Windows consoles default to a legacy code page; keep output readable.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    texts = [
        line.strip()
        for line in args.corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not texts:
        raise SystemExit("Corpus is empty")

    tok = TextTokenizer(
        config=TokenizerConfig(
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            lowercase=args.lowercase,
        )
    )
    tok.train(texts, vocab_size=args.vocab_size)
    tok.save(args.out)
    print(f"Saved tokenizer (vocab={tok.vocab_size}, merges={len(tok.merges)}) → {args.out}")


if __name__ == "__main__":
    main()
