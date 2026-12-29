import pytest

from claims import data
from claims.answer import build_prompt
from claims.io import read_jsonl
from claims.retrieval import source_pmid


def test_official_pmids_only_no_context_or_long_answer():
    rows = [{"pubid": i, "question": "Q?", "final_decision": "maybe", "context": "leak", "long_answer": "leak"}
            for i in (21645374, 12377809)]
    q, = data.pubmed(rows, {"12377809": "maybe"})
    assert source_pmid(q["id"]) == "12377809"
    assert q["options"][q["answer"]] == "maybe" and "leak" not in str(q)
    with pytest.raises(ValueError, match="label mismatch"):
        data.pubmed(rows, {"12377809": "no"})
    with pytest.raises(ValueError, match="Missing"):
        data.pubmed(rows, {"99999999": "yes"})


def test_stratified_sample_is_repeatable_and_excludes_bad_or_reordered_duplicates():
    rows = [dict(id=str(i), question=f"Câu {i}", options=["Có", "Không"], medical_topic=["T"],
                 answer="A", answer_index=0, difficulty_level="Easy" if i < 8 else "Hard") for i in range(12)]
    rows[1]["options"] = ["a"]
    rows[2]["options"] = ["x", " X "]
    rows[3]["options"] = ["x", "optionE"]
    rows[4].update(question=" Câu 0 ", options=["Không", "Có"])
    sample = data.vm_sample(rows, 5, 42)
    assert sample == data.vm_sample(rows, 5, 42)
    assert sum(q["difficulty"] == "Easy" for q in sample) == 3
    assert not {q["id"] for q in sample}.intersection("1234")
    rows[0]["answer_index"] = 1
    with pytest.raises(ValueError, match="label mismatch"):
        data.vm_sample(rows, 5, 42)


def test_export_detects_overlap_and_prevents_silent_drift(tmp_path):
    splits, out = tmp_path / "splits", tmp_path / "processed"
    q = data.question("a", "Câu\u2028hỏi", ["x", "y"], "A", "topic")
    sets = {"mmlu_val": [q], "mmlu_test": [data.question("b", "Câu hỏi", ["y", "x"], "B", "other")]}
    data.export(sets, splits, out, freeze=True)
    data.export(sets, splits, out)
    assert (splits / "mmlu_val_overlap.txt").read_text().splitlines() == ["a"]
    path = out / "questions_mmlu_val.jsonl"
    assert read_jsonl(path) == [q]
    q["answer"] = "B"
    with pytest.raises(ValueError, match="checksums"):
        data.export(sets, splits, out, freeze=True)
    assert read_jsonl(path)[0]["answer"] == "A"
    q["id"] = "new"
    with pytest.raises(ValueError, match="mmlu_val.txt"):
        data.export(sets, splits, out)


def test_checked_in_locks():
    ids = set()
    for name, n in (("mmlu_val", 123), ("mmlu_test", 1089), ("pubmedqa", 500), ("medqa", 500), ("vm14k", 500)):
        values = (data.SPLITS / f"{name}.txt").read_text().splitlines()
        assert len(set(values)) == len(values) == n and not ids.intersection(values)
        ids.update(values)


def vm(stem, *options):
    return data.vm_clean(data.question("x", stem, options, "A", "topic"))


def test_vm14k_answer_key_and_stray_labels_are_removed():
    q = vm("Somatostatin do tụy tiết;[{'content': 'a. Đúng', 'isCorrect': False}, {'content': 'b. Sai', 'isCorrect': True}]",
           "Đúng", "Sai")
    assert q["question"] == "Somatostatin do tụy tiết" and "fixed_order" not in q
    with pytest.raises(ValueError, match="answer key"):
        vm("Câu hỏi 'isCorrect': True", "Đúng", "Sai")
    assert vm("Q", "D. Siêu âm", "B: Soi dạ dày", "[C]. Sẽ", "E. coli")["options"] == {
        "A": "Siêu âm", "B": "Soi dạ dày", "C": "Sẽ", "D": "E. coli"}


@pytest.mark.parametrize("text, fixed", [
    ("A và C", True), ("A,B đúng", True), ("Cả DBC đều đúng", True), ("Câu B và C đúng", True), ("[D]. A và C đúng", True),
    ("Cả A, B, C", True), ("Tất cả đều đúng", False), ("Cả 3 ý trên", False), ("Vitamin A", False), ("Nhóm máu B", False),
    ("Đúng", False)])
def test_options_that_cite_letters_keep_their_order(text, fixed):
    q = vm("Q", "x", "y", "z", text)
    assert q.get("fixed_order", False) == fixed
    orders = {tuple(build_prompt(q, "", run, 42)[1].items()) for run in range(5)}
    assert (len(orders) == 1) == fixed
