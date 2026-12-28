import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from vicamec.data import MCQItem, write_jsonl
from vicamec.data import prepare_training as train
from vicamec.data.embeddings import near_duplicates
from vicamec.data.prepare_training import filter_overlap


def test_canonical_rejects_stale_records_and_wrong_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = train.OUT / "vm14k_eval.jsonl"
    write_jsonl(p, [{"id": "a"}, {"id": "b"}])
    monkeypatch.setitem(train.EXPECTED, "vm14k_eval", hashlib.sha256(p.read_bytes()).hexdigest())
    ids = Path("data/splits/vm14k_eval.txt")
    ids.parent.mkdir()
    ids.write_text("b\na\n")
    with pytest.raises(ValueError, match="order"):
        train.canonical("vm14k_eval")
    ids.write_text("a\nb\n")
    assert len(train.canonical("vm14k_eval")) == 2
    write_jsonl(p, [{"id": "a", "answer": "C"}, {"id": "b"}])
    with pytest.raises(ValueError, match="incompatible"):
        train.canonical("vm14k_eval")


def test_cmexam_train_keeps_zero_based_source_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    row = dict(Question="问题", Options=[dict(key=k, value=k) for k in "ABC"], Answer="B")
    write_jsonl(train.RAW / "cmexam/train.json", [dict(row, Answer="AB"), row, row])
    counts = Counter()
    result, = train.chinese_train(counts)
    assert result["id"] == "cmexam-train-1"
    assert result["source"] == "CMExam-train"
    assert counts == {"duplicate": 1, "invalid": 1}


def test_union_leak_and_exact():
    ev = MCQItem("q", "vi", "test", {"A": "x", "B": "y"}, "A")
    ev.question = "a b c d e f g h i j k"
    pools = {"qa": [dict(id="aqa-1", source="aqa", question="other", answer="a b c d e f g h")],
             "router_vi": [dict(id="1", question="d e f g h i j k"),
                           dict(id="2", question="unrelated"),
                           dict(id="3", question=ev.question.upper())]}
    counts = defaultdict(Counter)
    filter_overlap([ev], pools, counts)
    assert not pools["qa"]
    assert [r["id"] for r in pools["router_vi"]] == ["2"]
    assert counts["router_vi"] == {"exact": 1, "ngram": 1}


def test_near_duplicates_strict_threshold():
    vectors = np.array([[1., 0.], [.95, np.sqrt(1 - .95**2)], [0., 1.]])
    assert list(near_duplicates(vectors[:1], vectors)) == [0]


def test_filter_contact_details():
    from vicamec.data.prepare_training import filter_contacts

    rows = [dict(question=q, answer="ok", source="health")
            for q in ("test@example.org", "0901 234 567", "How long?")]
    counts = defaultdict(Counter)
    assert list(filter_contacts(rows, counts)) == rows[-1:]
    assert counts["health"]["contact"] == 2
