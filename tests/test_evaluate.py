import numpy as np
import pytest

from claims.evaluate import NEGATED, compare, error_sheet, evaluate, holm, latex_table, macro_f1, question_scores


def rows(correct, runs=2):
    return [{"id": f"q{i}", "run": r, "answer": "A", "pred": "A" if ok else "B"}
            for i, ok in enumerate(correct) for r in range(runs)]


def questions(n):
    return [{"id": f"q{i}", "question": "Which is NOT x?" if i % 2 else "Which is x?", "options": {"A": "1", "B": "2"},
             "answer": "A", "subject": "anatomy"} for i in range(n)]


def test_question_score_is_the_mean_over_runs():
    assert question_scores([{"id": "q", "answer": "A", "pred": p} for p in ("A", "B", None, "A")]) == {"q": 0.5}


def test_compare_is_paired():
    a, b = {f"q{i}": 1.0 for i in range(40)}, {f"q{i}": float(i >= 10) for i in range(40)}
    t = compare(a, b)
    assert t["diff"] == 0.25 and t["low"] > 0 and t["p"] < 0.01
    assert compare(a, a)["p"] == 1.0
    with pytest.raises(ValueError):
        compare(a, {"q0": 1.0})


def test_p_value_matches_the_exact_sign_test():
    # 6 questions, all differ in the same direction: exact two-sided p = 2/64
    t = compare({f"q{i}": 1.0 for i in range(6)}, {f"q{i}": 0.0 for i in range(6)})
    assert abs(t["p"] - 2 / 64) < 0.006


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_macro_f1():
    pairs = [("A", "A"), ("A", "A"), ("B", "A"), ("B", None)]
    r = [{"id": str(i), "run": 0, "answer": g, "pred": p} for i, (g, p) in enumerate(pairs)]
    assert macro_f1(r) == pytest.approx((0.8 + 0.0) / 2)


def test_evaluate_and_table():
    pred = {"S0": rows([1, 0, 0, 0]), "S1": rows([1, 1, 0, 0]), "S4": rows([1, 1, 1, 0])}
    rep = evaluate("mmlu_test", questions(4), pred)
    assert rep["systems"]["S4"]["accuracy"] == 0.75 and rep["majority_label"] == 1.0
    assert rep["systems"]["S4"]["groups"]["negated"] == {"negated": [0.5, 2], "other": [1.0, 2]}
    assert set(rep["pairs"]) == {"S1-S0", "S4-S0", "S4-S1"}
    table = latex_table([rep], {"S0": "none", "S4": "CLAIMS"})
    assert r"\textbf{75.0}" in table and r"mmlu\_test" in table
    with pytest.raises(ValueError):
        evaluate("x", questions(5), pred)


def test_error_sheet_shares_errors_and_finds_flips():
    q = questions(12)
    s1 = {x["id"]: float(i < 6) for i, x in enumerate(q)}
    s4 = {x["id"]: float(3 <= i < 8) for i, x in enumerate(q)}
    sheet = error_sheet(q, {"S1": s1, "S4": s4}, {}, ["a", "b"], n_errors=4)
    kinds = [r["set"] for r in sheet]
    assert (kinds.count("S4 wrong"), kinds.count("only S4 right"), kinds.count("only S1 right")) == (4, 2, 3)
    assert [r["reader"] for r in sheet[:4]] == ["a", "b", "a", "b"]


def test_negation_pattern():
    for text in ("Which of the following is NOT a cause?", "All of the following except", "Chọn câu SAI", "ngoại trừ"):
        assert NEGATED.search(text), text
    for text in ("Which nerve is affected?", "He could not walk. What is the diagnosis?", "Bệnh nhân không sốt. Chẩn đoán?"):
        assert not NEGATED.search(text), text
