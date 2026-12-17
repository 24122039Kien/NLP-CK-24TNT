"""Medical Complexity Score (CAMEC Eq. 1) and the expert-selection policy (CAMEC §3.2).

MCS(q) = 0.3·ambiguity + 0.25·rarity + 0.25·comorbidity + 0.2·uncertainty,
each sub-score in [0, 3]. LOW < 1 <= MEDIUM < 2 <= HIGH.
"""

from __future__ import annotations

from typing import Literal, Sequence

Level = Literal["LOW", "MEDIUM", "HIGH"]

WEIGHTS = (0.3, 0.25, 0.25, 0.2)
DIMENSIONS = ("symptom_ambiguity", "disease_rarity", "comorbidity_risk", "diagnostic_uncertainty")

POLICY: dict[str, list[str]] = {
    "LOW": ["cot"],
    "MEDIUM": ["cot", "rag"],
    "HIGH": ["cot", "rag", "kg"],
}


def mcs_score(scores: Sequence[float] | dict, weights: Sequence[float] = WEIGHTS) -> float:
    if isinstance(scores, dict):
        scores = [scores[d] for d in DIMENSIONS]
    if len(scores) != len(weights):
        raise ValueError(f"expected {len(weights)} sub-scores, got {len(scores)}")
    for s in scores:
        if not 0 <= s <= 3:
            raise ValueError(f"sub-score {s} outside [0, 3]")
    return sum(w * s for w, s in zip(weights, scores))


def mcs_level(score: float, low: float = 1.0, high: float = 2.0) -> Level:
    if score < low:
        return "LOW"
    if score < high:
        return "MEDIUM"
    return "HIGH"


def experts_for(level: Level) -> list[str]:
    return list(POLICY[level])
