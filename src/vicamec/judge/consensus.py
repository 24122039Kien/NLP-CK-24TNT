"""Consensus over expert answers.

(a) LLM synthesis — as in CAMEC: the judge model reads the reports with their scores
    and weights and writes the final conclusion (prompts.synthesis_prompt, called by pipeline.py).
(b) Weighted vote — our variant for multiple choice. With the option letter as the
    "claim", CAMEC Eq. 13–14 become:
        w_e      = softmax(S_e)
        score(X) = Σ_{e : answer_e = X} w_e
    The answer with the highest score wins; ties go to the single best-scored expert.
"""

from __future__ import annotations

import math


def softmax_weights(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    m = max(scores.values())
    exps = {e: math.exp(s - m) for e, s in scores.items()}
    z = sum(exps.values())
    return {e: v / z for e, v in exps.items()}


def weighted_vote(answers: dict[str, str | None], scores: dict[str, float]) -> str | None:
    """answers: {expert: letter or None}; scores: {expert: aggregated judge score S_e}."""
    valid = {e: a for e, a in answers.items() if a is not None and e in scores}
    if not valid:
        return None
    w = softmax_weights({e: scores[e] for e in valid})
    support: dict[str, float] = {}
    for e, a in valid.items():
        support[a] = support.get(a, 0.0) + w[e]
    best = max(support.values())
    tied = [a for a, s in support.items() if math.isclose(s, best)]
    if len(tied) == 1:
        return tied[0]
    top_expert = max((e for e in valid if valid[e] in tied), key=lambda e: scores[e])
    return valid[top_expert]
