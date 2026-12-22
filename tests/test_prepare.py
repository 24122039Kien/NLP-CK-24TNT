from collections import Counter, defaultdict

import numpy as np
import pytest

from vicamec.data import MCQItem
from vicamec.data.embeddings import near_duplicates
from vicamec.data.prepare import filter_overlap, mcqs, sample


def item(i):
    return MCQItem(str(i), "vi", f"Question {i}", {"A": "x", "B": "y"}, "B",
                   specialty=str(i % 2), difficulty=str(i % 3))


def test_stratified_sample():
    rows = [item(i) for i in range(60)]
    chosen = sample(rows, 13, True)
    assert chosen == sample(rows, 13, True)
    assert len({i.id for i in chosen}) == 13
    assert sorted(Counter((i.difficulty, i.specialty) for i in chosen).values()) == [2]*5 + [3]
    with pytest.raises(ValueError):
        sample(rows, 61)


def test_cmexam_single_answer_and_stable_line_id():
    row = dict(Question="问题", Options=[dict(key=k, value=k) for k in "ABC"], Answer="B")
    counts = Counter()
    rows = [dict(row, Answer="AB"), row, row]
    result, = mcqs(rows, "cmexam-test", counts)
    assert result.id == "cmexam-test-2"
    assert result.answer == "B"
    assert counts == {"duplicate": 1, "invalid": 1}


def test_vm14k_preserves_primary_and_all_topics():
    row = dict(question="Test?", options=["yes", "no"], answer="A", answer_index=0,
               id="v", medical_topic=["x", "y"], difficulty_level="Easy")
    result, = mcqs([dict(row, answer_index=1), row], "vm14k", Counter())
    assert result.specialty == "x"
    assert result.meta["topics"] == ["x", "y"]


def test_union_leak_and_exact():
    ev = item(0)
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
    from vicamec.data.prepare import filter_contacts

    rows = [dict(question=q, answer="ok", source="health")
            for q in ("test@example.org", "0901 234 567", "How long?")]
    counts = defaultdict(Counter)
    assert list(filter_contacts(rows, counts)) == rows[-1:]
    assert counts["health"]["contact"] == 2
