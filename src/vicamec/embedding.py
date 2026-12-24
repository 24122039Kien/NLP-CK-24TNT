"""Text embeddings with Qwen3-Embedding-0.6B (CAMEC Eq. 3), shared by the RAG index and KG linking.

Documents are encoded as they are; queries get the instruction prefix that Qwen3-Embedding
expects ("Instruct: <task>\\nQuery:<text>"). Vectors are L2-normalised, so the inner product
of FAISS `IndexFlatIP` / `IndexIVFFlat` is the cosine similarity.

torch and sentence-transformers are imported lazily: tests and CPU-only tools can import
this module without them.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# Written in English, as the Qwen3-Embedding authors recommend for multilingual retrieval.
QA_TASK = "Given a medical multiple-choice exam question and its options, retrieve passages that help choose the correct option"


class Embedder:
    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, max_length: int = 512,
                 batch_size: int = 32) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self.model = SentenceTransformer(model, device=device, model_kwargs=kwargs,
                                         tokenizer_kwargs={"padding_side": "left"})
        self.model.max_seq_length = max_length
        self.batch_size = batch_size
        self.name = model

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def encode_docs(self, texts: Sequence[str], show_progress: bool = True) -> np.ndarray:
        return self._encode(list(texts), None, show_progress)

    def encode_queries(self, texts: Sequence[str], task: str = QA_TASK, show_progress: bool = False) -> np.ndarray:
        return self._encode(list(texts), f"Instruct: {task}\nQuery:", show_progress)

    def _encode(self, texts: list[str], prompt: str | None, show_progress: bool) -> np.ndarray:
        vecs = self.model.encode(texts, prompt=prompt, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=show_progress)
        return np.ascontiguousarray(vecs, dtype=np.float32)


class TokenBudget:
    """Count and cut text in model tokens, so a context stays under the prompt budget.

    Any object with `encode(text, add_special_tokens=False)` and `decode(ids)` works (a Hugging
    Face tokenizer); without one, about 4 characters count as one token.
    """

    def __init__(self, tokenizer=None, chars_per_token: float = 4.0) -> None:
        self.tok, self.cpt = tokenizer, chars_per_token

    def count(self, text: str) -> int:
        if self.tok is None:
            return int(len(text) / self.cpt) + 1
        return len(self.tok.encode(text, add_special_tokens=False))

    def cut(self, text: str, max_tokens: int) -> str:
        """First `max_tokens` tokens, shortened to the last sentence end when one is close by."""
        if self.count(text) <= max_tokens:
            return text
        if self.tok is None:
            head = text[: int(max_tokens * self.cpt)]
        else:
            head = self.tok.decode(self.tok.encode(text, add_special_tokens=False)[:max_tokens])
        end = max(head.rfind(p) for p in (".", "。", "!", "?", "！", "？", "\n"))
        return (head[: end + 1] if end > len(head) * 0.6 else head.rstrip()) + " …"
