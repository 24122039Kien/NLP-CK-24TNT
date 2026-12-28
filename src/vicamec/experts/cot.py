"""CoT expert (CAMEC §3.3.1): step-by-step reasoning from the question only, no external input.

Run it alone as baseline B2:  python -m vicamec.eval.run --config configs/baseline_cot.yaml
"""

from __future__ import annotations

from ..data.schema import MCQItem
from ..prompts import expert_prompt


def build_prompt(item: MCQItem) -> str:
    return expert_prompt("cot", item)
