import json

import pytest

from claims import extraction as X
from claims import llm
from claims.io import load_claims, load_config

OPT = load_config()["extraction"]


class Engine:
    """Answers from the prompt text; `calls` counts the prompts."""

    def __init__(self, *_):
        self.calls = 0

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompts, max_tokens):
        self.calls += len(prompts)
        return [self.answer(p) for p in prompts]

    def answer(self, p):
        if "[Already Extracted Claims]" in p:
            return ("CLAIM: Metformin inhibits complex I. | SUBJECT: Metformin | PREDICATE: inhibits | OBJECT: complex I\n"
                    "CLAIM: metformin activates AMPK in hepatocytes | SUBJECT: a | PREDICATE: b | OBJECT: c\n"
                    "NO_ADDITIONAL_CLAIMS")
        if "ONE most important relationship" in p:
            return "no idea" if "unclear" in p else "SUBJECT: Metformin\nPREDICATE: decreases\nOBJECT: gluconeogenesis"
        if "Answer (Yes or No)" in p:
            return "No." if "[Summary Claim]\nZebra" in p else "**Yes**, supported."
        if "[Passage]\nempty" in p or ("[Passage]\nstubborn" in p and "[Instruction]" not in p):
            return "This passage has no claims."
        return ("CLAIM: Metformin activates AMPK in hepatocytes. | SUBJECT: Metformin | PREDICATE: activates | OBJECT: AMPK\n"
                "2. CLAIM: Metformin decreases gluconeogenesis.\nCLAIM: Something unclear here. | SUBJECT: x")


def test_parse_claims_and_triple():
    good, bare = X.parse_claims("Here you go:\n- CLAIM: A fibre tires. | SUBJECT: `A fibre` | PREDICATE: tires | OBJECT: fast\n"
                                "CLAIM: Type I fibres resist fatigue.\nother text")
    assert good == [{"text": "A fibre tires.", "subj": "A fibre", "pred": "tires", "obj": "fast"}]
    assert bare == ["Type I fibres resist fatigue."]
    assert X.parse_triple("SUBJECT: a\nPREDICATE: b\nOBJECT: c") == {"subj": "a", "pred": "b", "obj": "c"}
    assert X.parse_triple("SUBJECT: a\nOBJECT: c") is None


def test_extract_two_passes_and_repair():
    engine = Engine()
    rows, stats = X.extract([("p1", "text"), ("p2", "empty")], engine, OPT)
    assert [c["text"] for c in rows[0]["claims"]] == [
        "Metformin activates AMPK in hepatocytes.",            # its repetition in the second pass is dropped
        "Metformin inhibits complex I.",                       # kept although NO_ADDITIONAL_CLAIMS follows
        "Metformin decreases gluconeogenesis."]                # repaired with Prompt 6
    assert [c["cid"] for c in rows[0]["claims"]] == ["p1_c1", "p1_c2", "p1_c3"]
    assert rows[1] == {"pid": "p2", "claims": [],              # an empty passage still gets its row
                       "unread": ["This passage has no claims."] * 2}
    assert "unread" not in rows[0]
    assert (stats["first_pass"], stats["second_pass"], stats["without_triple"], stats["dropped"]) == (3, 2, 2, 1)
    assert (stats["claims"], stats["empty_passages"]) == (3, 1)
    assert engine.calls == 2 + 1 + 1 + 2                       # asked again once, no second pass for the empty one


def test_passage_without_a_readable_claim_is_asked_again():
    rows, stats = X.extract([("p1", "stubborn text")], Engine(), OPT)
    assert len(rows[0]["claims"]) == 3 and rows[0]["unread"] == ["This passage has no claims."]
    assert (stats["first_pass"], stats["asked_again"], stats["after_asking_again"]) == (0, 1, 3)
    assert stats["empty_passages"] == 0


def test_claim_cut_by_the_token_limit_is_dropped():
    raw = "CLAIM: whole one. | SUBJECT: a | PREDICATE: b | OBJECT: c\nCLAIM: this one was cut in"
    assert X._whole_lines(raw, Engine(), len(raw.split())).count("CLAIM") == 1
    assert X._whole_lines(raw, Engine(), 1000) == raw


def test_judge():
    items = [{"id": "q1", "question": "Which?", "passages": [{"pid": "d1", "text": "word " * 50}],
              "context": "[1] Type IIx fibres fatigue rapidly in sprints. Zebra fibres never exist in humans.\n\n[2] Ok."}]
    report, sheet = X.judge(items, Engine(), {"passage_tokens": 10, "max_new_tokens": 8})
    assert report["faithfulness"] == {"rate": 0.5, "judged": 2, "unreadable": 0}
    assert report["relevancy"]["rate"] == report["source_diversity"]["rate"] == 1.0
    assert sheet[0]["statement"].startswith("Type IIx") and len(sheet) == 4
    assert len(X.cut("word " * 50, Engine(), 10).split()) == 10
    assert X.parse_yes_no("maybe") is None


def test_command_line_shards_resume_and_feed_the_next_step(tmp_path, monkeypatch):
    engine = Engine()
    monkeypatch.setattr(llm, "ModelEngine", lambda *_: engine)
    import claims.io as io
    for module in (X, io):
        monkeypatch.setattr(module, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(X, "RESULTS", tmp_path / "results")
    (tmp_path / "processed").mkdir()
    for split, pids in (("a", ["d1", "d2"]), ("b", ["d2", "d3"])):
        (tmp_path / "processed" / f"passages_{split}.jsonl").write_text(
            json.dumps({"id": split, "passages": [{"pid": p, "text": p} for p in pids]}) + "\n", encoding="utf-8")
        (tmp_path / "processed" / f"questions_{split}.jsonl").write_text(
            json.dumps({"id": split, "question": "Which?"}) + "\n", encoding="utf-8")
    command = ["extract", "--split", "a", "b", "--block", "1"]
    X.main([*command, "--shard", "0/2"])
    assert set(load_claims()) == {"d1", "d3"}                  # d2 belongs to the other shard and is read once
    X.main([*command, "--shard", "1/2"])
    assert set(load_claims()) == {"d1", "d2", "d3"} and load_claims()["d2"][0].pid == "d2"
    before = engine.calls
    X.main([*command, "--shard", "0/2"])
    assert engine.calls == before

    contexts = tmp_path / "processed" / "contexts" / "a"
    contexts.mkdir(parents=True)
    (contexts / "S4.jsonl").write_text(json.dumps({"id": "a", "context": "[1] Fibres fatigue rapidly in sprints."}) + "\n")
    monkeypatch.setattr("claims.evaluate.PROCESSED", tmp_path / "processed")
    X.main(["judge", "--split", "a", "--system", "S4"])
    assert json.loads((tmp_path / "results" / "a" / "judge_S4.json").read_text())["faithfulness"]["rate"] == 1.0
    before = engine.calls
    with pytest.raises(SystemExit):                            # never overwrite labels, and stop before the GPU work
        X.main(["judge", "--split", "a", "--system", "S4"])
    assert engine.calls == before


def test_speed():
    report = X.speed(Engine(), OPT, copies=2)
    assert report["requests"] == 16 and report["output_tokens"] > 0


def test_each_step_gets_its_own_gpu_memory(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "ModelEngine", lambda cfg, backend: seen.append(cfg) or Engine())
    monkeypatch.setattr(X, "PROCESSED", tmp_path)
    monkeypatch.setattr(X, "RESULTS", tmp_path)
    monkeypatch.setattr(X, "load_passages", lambda split: {})
    monkeypatch.setattr(X, "run_judge", lambda *_: None)
    X.main(["speed"])
    X.main(["extract", "--split", "a"])
    X.main(["judge", "--split", "a"])
    cfg = load_config()
    assert [c["vllm"]["gpu_memory_utilization"] for c in seen] == [0.9, 0.9, 0.9]
    assert [c["models"]["vllm"] for c in seen] == [cfg["models"]["vllm"]] * 2 + [cfg["models"]["judge"]]
    assert cfg["vllm"]["gpu_memory_utilization"] == 0.75          # contexts: shared with two other models
