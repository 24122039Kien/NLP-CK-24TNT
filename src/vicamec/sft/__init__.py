"""Hierarchical 3-stage QLoRA SFT with replay (plan GĐ 2, configs/sft.yaml)."""

from .data import (
    build_eval_overlap_index,
    convert_mcq_item,
    convert_qa_row,
    convert_reasoning_row,
    filter_records,
    mix_replay,
)
from .train import LR_PRESETS, resolve_stages, train_stage

__all__ = [
    "LR_PRESETS",
    "build_eval_overlap_index",
    "convert_mcq_item",
    "convert_qa_row",
    "convert_reasoning_row",
    "filter_records",
    "mix_replay",
    "resolve_stages",
    "train_stage",
]
