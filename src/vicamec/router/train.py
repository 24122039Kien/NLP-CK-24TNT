"""Fine-tune Qwen3-0.6B (LoRA) as a 3-way LOW/MEDIUM/HIGH classifier (configs/router.yaml).

Report dev accuracy and macro-F1, then compare predictions on VM14K-eval
with VM14K's own difficulty column (Spearman rho, confusion matrix).
"""

from __future__ import annotations


def train(*args, **kwargs):
    raise NotImplementedError("GĐ 4 — [Đ], run on Kaggle (notebooks/04_router.ipynb)")
