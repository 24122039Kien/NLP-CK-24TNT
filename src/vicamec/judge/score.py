"""Judge scores (CAMEC Eq. 9): S = 0.6·correctness + 0.2·completeness + 0.2·safety, each 0–10.

The judge returns JSON with the three sub-scores and a feedback string per expert; the
total is always computed here, never read from the model. Prompt: prompts.judge_prompt.
"""

from __future__ import annotations

import json
import re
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


def _json_objects(text: str):
    """Yield every decodable top-level {...} object found in the text."""
    dec, i = json.JSONDecoder(strict=False), text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
            yield obj
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)


def parse_judge_json(text: str, experts: list[str]) -> list[ExpertScore] | None:
    """Read the judge reply; `experts` gives the names behind expert1, expert2, ...

    Tolerates code fences, surrounding prose, trailing commas and quoted numbers.
    Returns None when any expert lacks a usable score, so the caller can ask again.
    """
    clean = re.sub(r",\s*([}\]])", r"\1", text)
    for obj in _json_objects(clean):
        if not isinstance(obj, dict):
            continue
        out = []
        for i, name in enumerate(experts, 1):
            block = obj.get(f"expert{i}", obj if len(experts) == 1 else None)
            try:
                vals = [float(str(block[k]).split("/")[0]) for k in DEFAULT_WEIGHTS]
            except (KeyError, TypeError, ValueError):
                break
            if not all(0 <= v <= 10 for v in vals):
                break
            out.append(ExpertScore(name, *vals, feedback=str(block.get("feedback") or "").strip()))
        if len(out) == len(experts):
            return out
    return None
