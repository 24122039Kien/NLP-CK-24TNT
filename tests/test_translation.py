import json

import pytest

from claims import evaluate, io, llm, retrieval, run, translation
from test_summary import FakeEngine

VI = {"question": "Chọn câu sai?", "options": {"A": "Có", "B": "Không"}, "answer": "B", "difficulty": "Easy"}
EN = {"question": "Which is false?", "options": {"B": "No", "A": "Yes"}}


class Translator(FakeEngine):
    prompts = []

    def generate(self, prompts, max_tokens):
        self.prompts.extend(prompts)
        if max_tokens == 1024:
            return [json.dumps({**EN, "answer": "A"})] * len(prompts)
        return ["Answer: A"] * len(prompts)


def test_malformed_json_retries_without_gold_or_changed_keys():
    class Broken:
        def generate(self, prompts, max_tokens):
            assert all('"answer"' not in p for p in prompts)
            return ["{}"] if len(prompts) == 1 else ["Which is false?", "Yes", "No"]

    row, = translation.translate_batch([{**VI, "id": "x"}], Broken(), 1024)
    assert row == {"id": "x", **EN}
    with pytest.raises(ValueError, match="labels"):
        translation.checked({**VI, "id": "x"}, {**EN, "options": {"A": "yes"}})


def test_empty_translation_keeps_the_source_text():
    class Silent:
        def generate(self, prompts, max_tokens):
            return ["no json"] if len(prompts) == 1 else ["Which is false?", " ", "No"]

    row, = translation.translate_batch([{**VI, "id": "x"}], Silent(), 1024)
    assert row["options"] == {"A": "Có", "B": "No"}


def test_vm14k_shards_retrieval_contexts_answers_and_review(tmp_path, monkeypatch):
    for module in (io, run, retrieval, evaluate):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
        monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    engine = Translator()
    engine.prompts = []
    monkeypatch.setattr(llm, "ModelEngine", lambda *_: engine)
    questions = [{**VI, "id": str(i)} for i in range(2)]
    io.append_jsonl(tmp_path / "questions_vm14k.jsonl", questions)
    io.append_jsonl(tmp_path / "passages_vm14k.jsonl", [{"id": q["id"], "passages": []} for q in questions])
    retrieval.main(["queries", "--split", "vm14k", "--shard", "0/2"])
    assert "Chọn câu sai?" in engine.prompts[0] and "Which is false?" in engine.prompts[1]
    with pytest.raises(ValueError, match="Missing"):
        translation.english(questions)
    retrieval.main(["queries", "--split", "vm14k", "--shard", "1/2"])
    engine.prompts.clear()
    retrieval.main(["queries", "--split", "vm14k"])
    assert not engine.prompts
    rows = translation.english(questions)
    assert all(q["answer"] == "B" and list(q["options"]) == ["A", "B"] for q in rows)
    assert len(io.read_shards(tmp_path, translation.STEM)) == 2
    translation.review_sheet(questions, 42, 2)
    path = tmp_path / "errors/vm14k_translation.csv"
    assert "meaning_error" in path.read_text(encoding="utf-8")
    path.write_text("completed")
    translation.review_sheet(questions, 42, 2)
    assert path.read_text() == "completed"

    def contexts(q, *args):
        assert q["question"] == "Which is false?"
        if False:
            yield
        return {s: {"context": "Evidence"} for s in run.SYSTEMS}

    monkeypatch.setattr(run, "build_contexts", contexts)
    run.main(["contexts", "--split", "vm14k"])
    run.main(["answer", "--split", "vm14k"])
    assert sum("Chọn câu sai?" in p for p in engine.prompts) == 30
    assert sum("Which is false?" in p for p in engine.prompts) == 10
    assert all("Chọn câu sai?" in p for p in engine.prompts if "Evidence" in p)
    predictions = evaluate.load_predictions("vm14k")
    assert set(predictions) == {"S0", "S0_en", "S1", "S4"}
    assert all([r["pred"] for r in rows] == [r["pred"] for r in predictions["S0"]] for rows in predictions.values())
