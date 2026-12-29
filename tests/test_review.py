from collections import Counter

import pytest

from claims import evaluate, io, review


def test_shared_sample_uses_all_splits_and_requires_complete_runs(tmp_path, monkeypatch):
    for module in (evaluate, io):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
        monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    for split in ("medqa", "pubmedqa"):
        qs = [dict(id=f"{split}-{i}", question="Q", options={"A": "x", "B": "y"}, answer="A") for i in range(60)]
        io.append_jsonl(tmp_path / f"questions_{split}.jsonl", qs)
        for s in ("S1", "S4"):
            io.append_jsonl(tmp_path / "contexts" / split / f"{s}.jsonl",
                            [{"id": q["id"], "context": s} for q in qs])
            io.append_jsonl(io.RESULTS / split / s / "predictions.jsonl",
                            [{"id": q["id"], "answer": "A", "run": run,
                              "pred": "A" if ((i < 45) == (s == "S1")) else "B"}
                             for i, q in enumerate(qs) for run in range(5)])
    rows = review.pooled(["medqa", "pubmedqa"], 42, 5, 80)
    assert Counter(r["set"] for r in rows) == {"S4 wrong": 80, "only S1 right": 20, "only S4 right": 20}
    assert {r["split"] for r in rows[:80]} == {"medqa", "pubmedqa"}
    assert Counter(r["reader"] for r in rows[:80]) == dict.fromkeys(review.PEOPLE, 20)
    assert all(r["context_S1"] == "S1" and r["context_S4"] == "S4" for r in rows)
    with pytest.raises(ValueError, match="inconsistent"):
        review.pooled(["medqa"], 42, 3, 40)


def test_review_rejects_partial_duplicate_and_invalid_labels():
    rows = [{"id": "q", "cause": "1"}, {"id": "r", "cause": "4"}]
    report = review.tally(rows, "cause", review.CAUSES)
    assert len(report) == 6 and report[0]["share"] == 0.5
    for bad in (rows + rows, [{"id": "q", "cause": ""}], [{"id": "q", "cause": "7"}]):
        with pytest.raises(ValueError):
            review.tally(bad, "cause", review.CAUSES)
