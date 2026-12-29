"""Models behind one Engine: text generation (vLLM or Ollama), embedding and reranking.

vllm    Kaggle T4, fp16. The only setup whose numbers may be reported.
ollama  laptop, 4-bit GGUF, for smoke tests of the code.
All decoding is greedy and Qwen3's thinking mode is off. The embedding model and the reranker
load on first use, so a step that does not need them does not pay for them.
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache

import numpy as np

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge-*-en-v1.5, queries only


def render(prompt: str) -> str:
    """Qwen3 chat template with an empty think block."""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class ModelEngine:
    def __init__(self, cfg: dict, backend: str) -> None:
        if backend not in ("vllm", "ollama"):
            raise ValueError(f"unknown backend {backend!r}")
        self.cfg, self.backend = cfg, backend
        self.count_tokens = lru_cache(maxsize=200_000)(self._count_tokens)

    # -- generation -------------------------------------------------------------------------
    def generate(self, prompts: list[str], max_tokens: int) -> list[str]:
        rendered = [render(p) for p in prompts]
        return self._vllm(rendered, max_tokens) if self.backend == "vllm" else self._ollama(rendered, max_tokens)

    @cached_property
    def _vllm_model(self):
        from vllm import LLM

        return LLM(model=self.cfg["models"]["vllm"], seed=self.cfg["seed"], **self.cfg["vllm"])

    def _vllm(self, prompts: list[str], max_tokens: int) -> list[str]:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        return [o.outputs[0].text for o in self._vllm_model.generate(prompts, params, use_tqdm=False)]

    def _ollama(self, prompts: list[str], max_tokens: int) -> list[str]:
        opt = self.cfg["ollama"]

        def one(prompt: str) -> str:
            body = {"model": self.cfg["models"]["ollama"], "prompt": prompt, "raw": True, "stream": False,
                    "options": {"temperature": 0, "seed": self.cfg["seed"], "num_predict": max_tokens,
                                "num_ctx": opt["num_ctx"]}}
            req = urllib.request.Request(opt["host"] + "/api/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["response"]

        with ThreadPoolExecutor(opt["parallel"]) as pool:
            return list(pool.map(one, prompts))

    @cached_property
    def _tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.cfg["models"]["tokenizer"])

    def _count_tokens(self, text: str) -> int:
        return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    # -- embedding and reranking ------------------------------------------------------------
    @cached_property
    def _embedder(self):
        from transformers import AutoModel

        return _load(AutoModel, self.cfg["models"]["embedding"])

    @cached_property
    def _reranker(self):
        from transformers import AutoModelForSequenceClassification

        return _load(AutoModelForSequenceClassification, self.cfg["models"]["reranker"])

    def embed(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Unit vectors (CLS pooling, as bge is trained)."""
        tok, model = self._embedder
        rows = _by_length(texts, batch_size, lambda batch: _cls(model, _encode(tok, model, batch, None, 512)))
        return np.stack(rows)

    def rank(self, pairs: list[tuple[str, str]], batch_size: int = 128) -> list[float]:
        tok, model = self._reranker
        run = lambda batch: _logits(model, _encode(tok, model, [q for q, _ in batch], [t for _, t in batch], 1024))
        return [float(x) for x in _by_length(pairs, batch_size, run)]


def _load(kind, name: str):
    import torch
    from transformers import AutoTokenizer

    gpu = torch.cuda.is_available()
    model = kind.from_pretrained(name, torch_dtype=torch.float16 if gpu else torch.float32)
    return AutoTokenizer.from_pretrained(name), model.eval().to("cuda" if gpu else "cpu")


def _by_length(items: list, batch_size: int, run) -> list:
    """Batch items of similar length together, which saves padding, and return results in input order."""
    order = sorted(range(len(items)), key=lambda i: -len(items[i] if isinstance(items[i], str) else items[i][1]))
    out: list = [None] * len(items)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        for i, value in zip(idx, run([items[i] for i in idx])):
            out[i] = value
    return out


def _encode(tok, model, a: list[str], b: list[str] | None, max_length: int):
    args = (a,) if b is None else (a, b)
    return tok(*args, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(model.device)


def _cls(model, batch) -> np.ndarray:
    import torch

    with torch.inference_mode():
        v = model(**batch).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(v, dim=1).cpu().numpy()


def _logits(model, batch) -> np.ndarray:
    import torch

    with torch.inference_mode():
        return model(**batch).logits.view(-1).float().cpu().numpy()
