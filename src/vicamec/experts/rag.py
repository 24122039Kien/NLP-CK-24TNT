"""RAG expert (CAMEC §3.3.2): Qwen3-Embedding-0.6B + FAISS, top-k = 3, cite [1]–[3].

Index building lives in scripts/build_rag_index.py.
"""

from __future__ import annotations


def retrieve(question: str, k: int = 3):
    raise NotImplementedError("GĐ 3a — [P]")


def build_prompt(item, docs) -> str:
    raise NotImplementedError("GĐ 3a — [P]")
