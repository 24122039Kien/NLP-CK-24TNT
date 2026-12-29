"""The whole pipeline from files to metrics, with fake models."""
import json

import pytest

from claims import evaluate, run
from claims.io import append_jsonl, read_jsonl, read_shards, shard_name
from test_summary import FakeEngine


class Engine(FakeEngine):
    def __init__(self, *_):
        super().__init__()

    def generate(self, prompts, max_tokens):
        if max_tokens == 8:
            return ["Answer: A"] * len(prompts)
        return super().generate(prompts, max_tokens)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    import claims.io as io
    import claims.llm as llm

    processed, results = tmp_path / "processed", tmp_path / "results"
    for module in (io, run, evaluate):
        monkeypatch.setattr(module, "PROCESSED", processed)
        monkeypatch.setattr(module, "RESULTS", results)
    monkeypatch.setattr(llm, "ModelEngine", Engine)
    append_jsonl(processed / "questions_toy.jsonl", [
        {"id": f"q{i}", "question": f"Q{i}?", "options": {"A": "x", "B": "y"}, "answer": "AB"[i % 2], "subject": "s"}
        for i in range(5)])
    append_jsonl(processed / "passages_toy.jsonl", [
        {"id": f"q{i}", "passages": [{"pid": "p1", "source": "t", "text": "t #1", "score": 1}]} for i in range(5)])
    append_jsonl(processed / "claims.jsonl", [{"pid": "p1", "claims": [
        {"cid": "k1", "text": "k1 #2", "subj": "a", "pred": "r", "obj": "b"},
        {"cid": "k2", "text": "k2 #1", "subj": "b", "pred": "r", "obj": "c"}]}])
    return processed, results


def test_shards_resume_and_evaluate(workspace):
    processed, results = workspace
    for shard in ("0/2", "1/2"):
        run.main(["contexts", "--split", "toy", "--shard", shard, "--block", "2"])
        run.main(["answer", "--split", "toy", "--shard", shard])
    assert len(read_shards(processed / "contexts" / "toy", "S4")) == 5
    before = sorted((p, p.stat().st_size) for p in results.rglob("*.jsonl"))
    run.main(["contexts", "--split", "toy"])        # nothing left to do, even with other shards
    run.main(["answer", "--split", "toy"])
    assert before == sorted((p, p.stat().st_size) for p in results.rglob("*.jsonl"))
    run.main(["evaluate", "--split", "toy"])
    report = json.loads((results / "toy" / "metrics.json").read_text(encoding="utf-8"))
    assert report["n"] == 5 and set(report["systems"]) == {"S0", "S1", "S2", "S3", "S4"}
    assert (results / "table_main.tex").exists()
    run.main(["errors", "--split", "toy"])
    with pytest.raises(SystemExit):
        run.main(["errors", "--split", "toy"])      # never overwrites manual labels


def test_missing_claims_stop_the_run(workspace):
    processed, _ = workspace
    (processed / "claims.jsonl").unlink()
    with pytest.raises(SystemExit, match="1 passages have no claims"):
        run.main(["contexts", "--split", "toy"])


def test_interrupted_file_is_repaired(tmp_path):
    path = tmp_path / shard_name("S4", "1/8")
    path.write_text('{"id": 1}\n{"id": 2, "co', encoding="utf-8")
    assert path.name == "S4.1-of-8.jsonl" and read_jsonl(path) == [{"id": 1}]
    append_jsonl(path, [{"id": 3, "text": "tiếng Việt"}])
    assert read_jsonl(path) == [{"id": 1}, {"id": 3, "text": "tiếng Việt"}]


def test_half_answered_question_is_answered_again(workspace):
    _, results = workspace
    run.main(["contexts", "--split", "toy"])
    run.main(["answer", "--split", "toy", "--systems", "S0"])
    path = results / "toy" / "S0" / "predictions.jsonl"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-2]), encoding="utf-8")
    with pytest.raises(ValueError, match="miss some runs"):
        evaluate.load_predictions("toy")
    run.main(["answer", "--split", "toy", "--systems", "S0"])
    assert len(evaluate.load_predictions("toy")["S0"]) == 25
