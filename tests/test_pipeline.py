"""Pipeline logic with a scripted model: no GPU, no network."""
import json

import pytest

from vicamec.config import load_config
from vicamec.data import MCQItem
from vicamec.judge.score import parse_judge_json
from vicamec.llm import CachedLLM, Generation, Request, render_qwen3
from vicamec.pipeline import assign_experts, diagnostics, run

CFG = {"model": {"max_new_tokens": 100, "temperature": 0.0}, "seed": 42,
       "judge": {"temperature": 0.3, "max_new_tokens": 100, "threshold": 8.0, "max_rounds": 3,
                 "consensus": ["llm", "vote"]}}


def item(i="q1", gold="B"):
    return MCQItem(i, "vi", f"Câu {i}?", {"A": "một", "B": "hai", "C": "ba"}, gold, difficulty="Easy")


class Scripted:
    """Backend whose replies come from a function of the prompt; counts calls."""
    name, thinking = "fake", False

    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def generate(self, reqs):
        self.calls += len(reqs)
        return [Generation(self.fn(r), 10, 5, 0.1) for r in reqs]


def verdict(*scores):
    return json.dumps({f"expert{i}": {"correctness": s, "completeness": s, "safety": s, "feedback": "thiếu bước 2"}
                       for i, s in enumerate(scores, 1)})


def is_judge(r):
    return '"expert1"' in r.prompt


def is_synthesis(r):
    return "tổng hợp báo cáo y khoa" in r.prompt


def go(fn, tmp_path, experts=("cot",), consensus="vote", cfg=CFG):
    back = Scripted(fn)
    it = item()
    ctx = {e: {it.id: f"ngữ cảnh {e}"} for e in experts}
    rows = run([it], {it.id: list(experts)}, {it.id: None}, ctx, CachedLLM(back, tmp_path / "c.jsonl"), cfg, consensus)
    return rows[0], back


def test_accepts_first_draft(tmp_path):
    r, back = go(lambda q: verdict(9) if is_judge(q) else "Đáp án: B", tmp_path)
    assert r["correct"] and r["rounds"] == 0 and r["totals"] == {"cot": 9.0}
    assert r["calls"] == 2 and back.calls == 3      # synthesis ran but is not charged to the vote system


def test_feedback_reaches_the_expert_and_fixes_the_answer(tmp_path):
    def fn(q):
        if is_judge(q):
            return verdict(9 if "Đáp án: B" in q.prompt else 5)
        return "Đáp án: B" if "thiếu bước 2" in q.prompt else "Đáp án: A"
    r, _ = go(fn, tmp_path)
    assert r["rounds"] == 1 and r["pred_vote"] == "B"
    assert [h["answers"]["cot"] for h in r["history"]] == ["A", "B"]
    d = diagnostics([r], 8.0)
    assert d["revision"] == {"accuracy_first_draft": 0.0, "accuracy_final": 1.0, "fixed": 1, "broken": 0}


def test_stops_after_three_revisions(tmp_path):
    n = iter(range(100))
    r, _ = go(lambda q: verdict(3) if is_judge(q) else f"bản {next(n)}\nĐáp án: C", tmp_path)
    assert r["rounds"] == 3 and len(r["history"]) == 4 and r["pred"] == "C"


def test_max_rounds_zero_never_revises(tmp_path):
    cfg = {**CFG, "judge": {**CFG["judge"], "max_rounds": 0}}
    r, _ = go(lambda q: verdict(1) if is_judge(q) else "Đáp án: A", tmp_path, cfg=cfg)
    assert r["rounds"] == 0 and "revise" not in r["usage"]


def test_vote_and_llm_consensus_are_separate(tmp_path):
    def fn(q):
        if is_synthesis(q):
            return "Đáp án: C"
        if is_judge(q):
            return verdict(9, 8.8, 8.7)
        return "Đáp án: A" if "ngữ cảnh" not in q.prompt else "Đáp án: B"
    r, _ = go(fn, tmp_path, ("cot", "rag", "kg"), "llm")
    assert (r["pred_vote"], r["pred_llm"], r["pred"]) == ("B", "C", "C")
    assert r["calls"] == 5
    assert diagnostics([r], 8.0)["llm_answer_nobody_gave"] == 1


def test_unreadable_judge_is_retried_then_counts_as_not_accepted(tmp_path):
    r, _ = go(lambda q: "không phải JSON" if is_judge(q) else "Đáp án: B", tmp_path)
    assert r["judge_failures"] >= 1 and r["totals"] == {"cot": 0.0} and r["pred"] == "B"
    assert r["usage"]["judge"]["calls"] >= 3


def test_cache_resumes_without_calling_the_model(tmp_path):
    fn = lambda q: "x"  # noqa: E731
    a = Scripted(fn)
    reqs = [Request("p1"), Request("p2"), Request("p1")]
    first = CachedLLM(a, tmp_path / "c.jsonl").generate(reqs)
    assert a.calls == 2
    with open(tmp_path / "c.jsonl", "a", encoding="utf-8") as f:
        f.write('{"key": "cut off')                 # interrupted write
    b = Scripted(fn)
    assert CachedLLM(b, tmp_path / "c.jsonl").generate(reqs) == first and b.calls == 0
    assert CachedLLM(b, tmp_path / "c.jsonl", adapter="sft").generate([Request("p1")]) and b.calls == 1


def test_parse_judge_json():
    txt = 'Đây là kết quả:\n```json\n{"expert1": {"correctness": "8/10", "completeness": 7, "safety": 9, "feedback": "ok",},}\n```'
    s = parse_judge_json(txt, ["cot"])[0]
    assert (s.correctness, s.completeness, s.safety) == (8, 7, 9)
    assert parse_judge_json(verdict(8), ["cot", "rag"]) is None                      # one expert missing
    assert parse_judge_json('{"expert1": {"correctness": "<0-10>"}}', ["cot"]) is None  # copied template
    assert parse_judge_json(verdict(11), ["cot"]) is None
    assert parse_judge_json("", ["cot"]) is None


def test_router_plan(tmp_path):
    items = [item(f"q{i}") for i in range(3)]
    levels = dict(zip(("q0", "q1", "q2"), ("LOW", "MEDIUM", "HIGH")))
    (tmp_path / "router_s.jsonl").write_text("\n".join(json.dumps({"id": k, "level": v}) for k, v in levels.items()))
    cfg = {"seed": 1, "data": {"processed_dir": str(tmp_path)}, "router": {"enabled": True, "policy": {
        "LOW": ["cot"], "MEDIUM": ["cot", "rag"], "HIGH": ["cot", "rag", "kg"]}}}
    plan, lv = assign_experts(items, cfg, "s", None)
    assert plan == {"q0": ["cot"], "q1": ["cot", "rag"], "q2": ["cot", "rag", "kg"]} and lv == levels
    _, shuffled = assign_experts(items, cfg, "s", None, random_router=True)
    assert sorted(shuffled.values()) == sorted(levels.values())
    with pytest.raises(ValueError):
        assign_experts(items, cfg, "s", ["kg"])
    with pytest.raises(FileNotFoundError):
        assign_experts(items, cfg, "other", None)


def test_configs_load_and_template():
    full = load_config("configs/full.yaml")
    assert full["model"]["backbone"] == "Qwen/Qwen3-4B" and full["model"]["adapter"] == "models/sft_s3"
    assert load_config("configs/baseline_zeroshot.yaml")["model"]["max_new_tokens"] == 24
    assert render_qwen3(Request("U", "S")) == (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
