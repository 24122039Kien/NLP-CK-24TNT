from __future__ import annotations

import json
from typing import Sequence

from claims.extraction import (
    extract_claims_for_passages,
    judge_summaries,
    load_unique_passages,
    parse_inline_claims,
    parse_triple_fallback,
    parse_yes_no,
    slice_shard,
)
from claims.llm import CachedLLM, Generation, Request, benchmark_throughput, load_config


class FakeBackend:
    def __init__(self, handler, *, model_id: str = "fake/qwen3-4b", chunk_size: int = 2) -> None:
        self.model_id = model_id
        self.enable_thinking = False
        self.chunk_size = chunk_size
        self.calls = 0
        self._handler = handler

    def generate_batch(self, requests: Sequence[Request]) -> list[Generation]:
        self.calls += len(requests)
        return [self._handler(r) for r in requests]


def test_load_claims_config():
    cfg = load_config("configs/claims.yaml")
    assert cfg["models"]["main"] == "Qwen/Qwen3-4B"
    assert cfg["models"]["judge"] == "Qwen/Qwen3-14B-AWQ"
    assert cfg["engine"]["dtype"] == "float16"
    assert cfg["engine"]["enable_thinking"] is False


def test_cached_llm_dedupes_and_persists(tmp_path):
    cache_file = tmp_path / "cache.jsonl"
    backend = FakeBackend(lambda r: Generation(text=f"ok:{r.prompt}", prompt_tokens=10, output_tokens=5, seconds=0.1))
    llm = CachedLLM(backend, cache_path=cache_file)

    reqs = [Request("p1"), Request("p2"), Request("p1")]
    out1 = llm.generate(reqs)
    assert [g.text for g in out1] == ["ok:p1", "ok:p2", "ok:p1"]
    assert backend.calls == 2  # p1 generated only once

    # New instance reloads JSONL cache -> 0 backend calls
    backend2 = FakeBackend(lambda r: Generation(text="should_not_run"))
    llm2 = CachedLLM(backend2, cache_path=cache_file)
    out2 = llm2.generate(reqs)
    assert [g.text for g in out2] == ["ok:p1", "ok:p2", "ok:p1"]
    assert backend2.calls == 0


def test_parse_inline_claims_and_fallback():
    raw = (
        "CLAIM: Type IIx fibers fatigue rapidly during sprinting. | "
        "SUBJECT: Type IIx fibers | PREDICATE: fatigue rapidly during | OBJECT: sprinting\n"
        "CLAIM: Type I fibers are fatigue-resistant.\n"
        "Some ignored commentary line"
    )
    comp, fb = parse_inline_claims(raw)
    assert len(comp) == 1
    assert comp[0]["subj"] == "Type IIx fibers"
    assert fb == ["Type I fibers are fatigue-resistant."]

    assert parse_inline_claims("NO_ADDITIONAL_CLAIMS") == ([], [])

    parsed = parse_triple_fallback("SUBJECT: Type I fibers\nPREDICATE: are\nOBJECT: fatigue-resistant")
    assert parsed == ("Type I fibers", "are", "fatigue-resistant")


def test_extract_two_pass_fallback_and_resume(tmp_path):
    def handler(req: Request) -> Generation:
        if "[Already Extracted Claims]" in req.prompt:
            return Generation(
                text="CLAIM: Metformin inhibits mitochondrial complex I. | SUBJECT: Metformin | PREDICATE: inhibits | OBJECT: mitochondrial complex I",
                prompt_tokens=80,
                output_tokens=30,
                seconds=0.2,
            )
        if "identify the ONE most important relationship" in req.prompt:
            return Generation(
                text="SUBJECT: Metformin\nPREDICATE: decreases\nOBJECT: hepatic gluconeogenesis",
                prompt_tokens=40,
                output_tokens=15,
                seconds=0.1,
            )
        # Pass 1: 1 valid inline triple + 1 malformed line requiring Prompt 6 fallback
        return Generation(
            text=(
                "CLAIM: Metformin activates AMPK in hepatocytes. | SUBJECT: Metformin | PREDICATE: activates | OBJECT: AMPK\n"
                "CLAIM: Metformin decreases hepatic gluconeogenesis."
            ),
            prompt_tokens=60,
            output_tokens=40,
            seconds=0.2,
        )

    backend = FakeBackend(handler)
    llm = CachedLLM(backend, cache_path=tmp_path / "ext_cache.jsonl")
    out_jsonl = tmp_path / "claims.jsonl"

    passages = [("pid_1", "Metformin activates AMPK, inhibits complex I, and reduces hepatic gluconeogenesis.")]
    rows, stats = extract_claims_for_passages(passages, llm, out_path=out_jsonl)
    assert len(rows) == 1
    assert rows[0]["pid"] == "pid_1"
    assert len(rows[0]["claims"]) == 3
    assert stats["fallback_attempted"] == 1
    assert stats["fallback_recovered"] == 1
    assert stats["fallback_dropped"] == 0

    # Resuming on same pid skips all LLM calls
    calls_before = backend.calls
    rows2, stats2 = extract_claims_for_passages(passages, llm, out_path=out_jsonl)
    assert len(rows2) == 1
    assert stats2["resumed_passages"] == 1
    assert backend.calls == calls_before


def test_load_unique_passages_and_sharding(tmp_path):
    p = tmp_path / "passages_val.jsonl"
    p.write_text(
        json.dumps({"id": "q1", "passages": [{"pid": "d1", "text": "A"}, {"pid": "d2", "text": "B"}]}) + "\n"
        + json.dumps({"id": "q2", "passages": [{"pid": "d2", "text": "B"}, {"pid": "d3", "text": "C"}]}) + "\n",
        encoding="utf-8",
    )
    uniq = load_unique_passages([p])
    assert [pid for pid, _ in uniq] == ["d1", "d2", "d3"]
    assert [pid for pid, _ in slice_shard(uniq, "0/2")] == ["d1", "d3"]
    assert [pid for pid, _ in slice_shard(uniq, "1/2")] == ["d2"]


def test_benchmark_throughput_and_summary_judge(tmp_path):
    bench_llm = CachedLLM(FakeBackend(lambda r: Generation(text="CLAIM: x", prompt_tokens=50, output_tokens=100, seconds=0.1)))
    rep = benchmark_throughput(bench_llm, passages=["p1", "p2"])
    assert rep["n_passages"] == 2
    assert rep["output_tokens"] == 200
    assert rep["output_tokens_per_sec"] > 0

    assert parse_yes_no("Yes, supported by document 1.") is True
    assert parse_yes_no("No. Not mentioned.") is False

    judge_llm = CachedLLM(FakeBackend(lambda r: Generation(text="Yes, supported.")))
    csv_path = tmp_path / "audit.csv"
    res = judge_summaries(
        questions={"q1": {"question": "Which fiber fatigues first?"}},
        passages_by_qid={"q1": [{"pid": "d1", "text": "Type IIx fibers fatigue rapidly."}]},
        contexts_by_qid={"q1": "Type IIx skeletal muscle fibers fatigue rapidly during sprinting."},
        llm=judge_llm,
        human_csv_path=csv_path,
    )
    assert res["faithfulness"]["score"] == 1.0
    assert res["relevancy"]["score"] == 1.0
    assert res["source_diversity"]["score"] == 1.0
    assert csv_path.exists()
