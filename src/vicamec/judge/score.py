"""Judge scores (CAMEC Eq. 9): S = 0.6·correctness + 0.2·completeness + 0.2·safety, each 0–10.

The judge prompt (Appendix B.3, Vietnamese) and the tolerant JSON parser
are added in GĐ 5.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WEIGHTS = {"correctness": 0.6, "completeness": 0.2, "safety": 0.2}


@dataclass
class ExpertScore:
    expert: str
    correctness: float
    completeness: float
    safety: float
    feedback: str = ""

    def total(self, weights: dict[str, float] = DEFAULT_WEIGHTS) -> float:
        return aggregate(self.correctness, self.completeness, self.safety, weights)


def aggregate(correctness: float, completeness: float, safety: float,
              weights: dict[str, float] = DEFAULT_WEIGHTS) -> float:
    for name, v in (("correctness", correctness), ("completeness", completeness), ("safety", safety)):
        if not 0 <= v <= 10:
            raise ValueError(f"{name}={v} outside [0, 10]")
    return (weights["correctness"] * correctness
            + weights["completeness"] * completeness
            + weights["safety"] * safety)


def parse_judge_json(text: str):
    raise NotImplementedError("GĐ 5 — [K]: find JSON in text, retry up to 2 times")
