"""Data loading, normalisation and leakage checks (plan GĐ 1a)."""

from .schema import MCQItem, read_jsonl, write_jsonl

__all__ = ["MCQItem", "read_jsonl", "write_jsonl"]
