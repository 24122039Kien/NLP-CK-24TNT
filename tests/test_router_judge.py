import pytest

from vicamec.judge import aggregate, softmax_weights, weighted_vote
from vicamec.router import experts_for, mcs_level, mcs_score


def test_mcs_matches_paper_example():
    # Appendix C.3, Example 1: (2, 1, 3, 3) -> HIGH
    s = mcs_score([2, 1, 3, 3])
    assert s == pytest.approx(0.6 + 0.25 + 0.75 + 0.6)
    assert mcs_level(s) == "HIGH"
    # Example 3: (2, 0, 0, 0) -> 0.6 -> LOW
    assert mcs_level(mcs_score([2, 0, 0, 0])) == "LOW"


def test_mcs_boundaries_and_policy():
    assert mcs_level(1.0) == "MEDIUM"
    assert mcs_level(2.0) == "HIGH"
    assert experts_for("MEDIUM") == ["cot", "rag"]
    with pytest.raises(ValueError):
        mcs_score([4, 0, 0, 0])


def test_judge_aggregate():
    # Table 6, CoT round 1: 7/6/7 -> 6.8
    assert aggregate(7, 6, 7) == pytest.approx(6.8)
    with pytest.raises(ValueError):
        aggregate(11, 0, 0)


def test_softmax_weights_sum_to_one():
    w = softmax_weights({"cot": 9.0, "rag": 8.0})
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["cot"] > w["rag"]


def test_weighted_vote():
    # two weaker experts agree -> beat one stronger expert
    assert weighted_vote({"cot": "A", "rag": "B", "kg": "B"},
                         {"cot": 9.0, "rag": 8.6, "kg": 8.4}) == "B"
    # tie -> best single expert
    assert weighted_vote({"cot": "A", "rag": "B"}, {"cot": 8.0, "rag": 8.0}) in {"A", "B"}
    assert weighted_vote({"cot": "A", "rag": "B"}, {"cot": 9.0, "rag": 7.0}) == "A"
    # missing answers ignored
    assert weighted_vote({"cot": None, "rag": "C"}, {"cot": 9.0, "rag": 5.0}) == "C"
    assert weighted_vote({"cot": None}, {"cot": 9.0}) is None
