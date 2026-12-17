"""LLM-as-a-Judge: scoring, refinement loop, consensus (plan GĐ 5)."""

from .consensus import softmax_weights, weighted_vote
from .score import ExpertScore, aggregate

__all__ = ["ExpertScore", "aggregate", "softmax_weights", "weighted_vote"]
