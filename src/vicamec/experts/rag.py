"""RAG expert (CAMEC §3.3.2): Qwen3-Embedding-0.6B + FAISS, top-k = 3, cite [1]–[3].

Index building lives in scripts/build_rag_index.py. The prompt is already in prompts.py; what the
pipeline needs from here is data/processed/context_rag_<split>.jsonl (format: data/README.md).
"""

from __future__ import annotations


def retrieve(question: str, k: int = 3):
    raise NotImplementedError("GĐ 3a — [P]")
