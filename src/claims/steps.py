"""Run many questions at once with batched model calls.

A question is a generator that yields one request (Generate, Rank or Embed) and receives its
result. `run_all` moves all questions forward together and sends their requests as one batch,
which is what keeps vLLM fast: a single question only has a few prompts per step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generator, Hashable, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Generate:
    prompts: Sequence[str]
    max_tokens: int             # result: list[str]


@dataclass(frozen=True)
class Rank:
    query: str
    texts: Sequence[str]        # result: list[float], higher = more relevant


@dataclass(frozen=True)
class Embed:
    texts: Sequence[str]        # result: array (n, dim), unit length


Task = Generator[Any, Any, Any]


class Engine(Protocol):
    def generate(self, prompts: list[str], max_tokens: int) -> list[str]: ...
    def rank(self, pairs: list[tuple[str, str]]) -> list[float]: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


def run_all(tasks: dict[Hashable, Task], engine: Engine) -> dict[Hashable, Any]:
    done: dict[Hashable, Any] = {}
    waiting: dict[Hashable, Any] = {}

    def advance(key: Hashable, value: Any) -> None:
        try:
            waiting[key] = tasks[key].send(value)
        except StopIteration as stop:
            waiting.pop(key, None)
            done[key] = stop.value

    for key in tasks:
        advance(key, None)
    while waiting:
        for key, result in _fulfil(waiting, engine).items():
            advance(key, result)
    return done


def _fulfil(waiting: dict[Hashable, Any], engine: Engine) -> dict[Hashable, Any]:
    results: dict[Hashable, Any] = {}
    generate: dict[int, list[Hashable]] = {}
    for key, req in waiting.items():
        if isinstance(req, Generate):
            generate.setdefault(req.max_tokens, []).append(key)
    for max_tokens, keys in generate.items():
        flat = [p for k in keys for p in waiting[k].prompts]
        results.update(_split(keys, [len(waiting[k].prompts) for k in keys],
                              engine.generate(flat, max_tokens) if flat else []))
    keys = [k for k, r in waiting.items() if isinstance(r, Rank)]
    if keys:
        flat = [(waiting[k].query, t) for k in keys for t in waiting[k].texts]
        results.update(_split(keys, [len(waiting[k].texts) for k in keys], engine.rank(flat) if flat else []))
    keys = [k for k, r in waiting.items() if isinstance(r, Embed)]
    if keys:
        flat = [t for k in keys for t in waiting[k].texts]
        results.update(_split(keys, [len(waiting[k].texts) for k in keys],
                              engine.embed(flat) if flat else np.zeros((0, 1))))
    unknown = set(waiting) - set(results)
    if unknown:
        raise TypeError(f"unknown request type from {sorted(map(str, unknown))[:3]}")
    return results


def _split(keys: list[Hashable], sizes: list[int], flat: Any) -> dict[Hashable, Any]:
    if len(flat) != sum(sizes):
        raise RuntimeError(f"the model returned {len(flat)} results for {sum(sizes)} inputs")
    out, start = {}, 0
    for key, size in zip(keys, sizes):
        out[key] = flat[start:start + size]
        start += size
    return out
