"""Accuracy, grouped accuracy, bootstrap confidence interval, McNemar test."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Hashable, Sequence


def accuracy(correct: Sequence[bool]) -> float:
    return sum(correct) / len(correct) if correct else 0.0


def grouped_accuracy(correct: Sequence[bool], groups: Sequence[Hashable]) -> dict:
    """Accuracy and count per group (e.g. VM14K difficulty or specialty)."""
    buckets: dict = defaultdict(list)
    for c, g in zip(correct, groups):
        buckets[g].append(c)
    return {g: {"acc": accuracy(v), "n": len(v)} for g, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))}


def bootstrap_ci(correct: Sequence[bool], n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for accuracy."""
    if not correct:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(correct)
    stats = sorted(accuracy([correct[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired predictions of systems A and B."""
    if len(correct_a) != len(correct_b):
        raise ValueError("paired lists must have the same length")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)   # A right, B wrong
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)   # B right, A wrong
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p_value": min(1.0, 2 * tail)}


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """P(score of a correct item > score of a wrong item), ties count half. None if one class is empty."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return round(wins / (len(pos) * len(neg)), 4)
