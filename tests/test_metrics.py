import pytest

from vicamec.eval.metrics import accuracy, auroc, bootstrap_ci, grouped_accuracy, mcnemar


def test_accuracy_and_groups():
    correct = [True, False, True, True]
    assert accuracy(correct) == 0.75
    g = grouped_accuracy(correct, ["easy", "hard", "easy", "hard"])
    assert g["easy"] == {"acc": 1.0, "n": 2}
    assert g["hard"] == {"acc": 0.5, "n": 2}


def test_bootstrap_ci_contains_point_estimate():
    correct = [True] * 70 + [False] * 30
    lo, hi = bootstrap_ci(correct)
    assert lo <= 0.7 <= hi
    assert 0.55 < lo < hi < 0.85


def test_mcnemar():
    a = [True] * 10 + [False] * 0
    b = [False] * 10
    res = mcnemar(a, b)
    assert res["a_only"] == 10 and res["b_only"] == 0
    assert res["p_value"] == pytest.approx(2 / 2 ** 10)
    assert mcnemar([True, False], [True, False])["p_value"] == 1.0


def test_auroc():
    assert auroc([9, 8, 3], [True, True, False]) == 1.0
    assert auroc([5, 5], [True, False]) == 0.5
    assert auroc([5], [True]) is None
