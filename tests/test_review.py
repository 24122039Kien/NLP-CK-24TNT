from collections import Counter

import pytest

from claims import evaluate, io, review, translation


def test_vm14k_audit_and_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "PROCESSED", tmp_path)
    questions = [dict(id=str(i), question="Q", options={"A": "*X", "B": "…."}, difficulty="Easy")
                 for i in range(2)]
    for q in questions:
        io.append_jsonl(tmp_path / f"{translation.STEM}.{q['id']}-of-2.jsonl",
                        [{"id": q["id"], "question": "Q", "options": {"A": "Same", "B": " same "}}])
    queries = [{"id": q["id"], "rewrite": "search", "hyde": "answer"} for q in questions]
    path = tmp_path / "queries_vm14k.jsonl"
    io.append_jsonl(path, queries)
    report = review.audit(questions)
    assert report["flags"] == dict(source_starred_option=2, source_dots_only_option=2,
                                   duplicate_english_options=2, han_in_english=0, unchanged_stem=2)
    sample = translation.review_rows(questions, 42, 2)
    filled = [dict(r, meaning_error="1", note="duplicate", options_vi=r["options_vi"].replace("\n", "\r\n"))
              for r in reversed(sample)]
    review.check_sample(filled, sample)
    with pytest.raises(ValueError, match="sample IDs"):
        review.check_sample([filled[0], filled[0]], sample)
    with pytest.raises(ValueError, match="changed en"):
        review.check_sample([filled[0], dict(filled[1], en="Edited")], sample)
    io.append_jsonl(path, queries[:1])
    with pytest.raises(ValueError, match="duplicate"):
        review.audit(questions)
    path.write_text("")
    io.append_jsonl(path, [queries[0], dict(queries[1], hyde="  ")])
    with pytest.raises(ValueError, match="HyDE"):
        review.audit(questions)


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
