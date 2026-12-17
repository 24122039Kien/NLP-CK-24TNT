"""Overlap checks between the evaluation set and SFT / RAG / router data.

Two levels (plan GĐ 1a):
  * exact duplicates after normalisation;
  * word 8-gram overlap: an eval item is flagged when at least `min_ratio`
    of its 8-grams occur somewhere in the reference corpus.
Near-duplicates by embedding similarity (cosine > 0.95) are checked
separately on GPU, against the RAG index.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def tokens(text: str) -> list[str]:
    """Whitespace tokens; Chinese text (no spaces) falls back to characters."""
    norm = normalize(text)
    toks = norm.split()
    if len(toks) <= 2 and len(norm) > 16:
        toks = [c for c in norm if not c.isspace()]
    return toks


def ngrams(toks: list[str], n: int = 8) -> set[tuple[str, ...]]:
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class OverlapIndex:
    def __init__(self, corpus: Iterable[str], n: int = 8) -> None:
        self.n = n
        self.exact: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for doc in corpus:
            self.exact.add(normalize(doc))
            self.grams |= ngrams(tokens(doc), n)

    def check(self, text: str, min_ratio: float = 0.5) -> dict:
        norm = normalize(text)
        grams = ngrams(tokens(text), self.n)
        hit = sum(g in self.grams for g in grams)
        ratio = hit / len(grams) if grams else 0.0
        exact = norm in self.exact
        return {"exact": exact, "ngram_ratio": ratio, "leak": exact or ratio >= min_ratio}


def find_leaks(eval_items: dict[str, str], corpus: Iterable[str], n: int = 8,
               min_ratio: float = 0.5) -> dict[str, dict]:
    """Return {eval_id: check_result} for flagged eval items only."""
    index = OverlapIndex(corpus, n=n)
    out = {}
    for item_id, text in eval_items.items():
        res = index.check(text, min_ratio=min_ratio)
        if res["leak"]:
            out[item_id] = res
    return out
