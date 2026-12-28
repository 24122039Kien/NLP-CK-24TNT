"""Download, clean, leakage-filter and build the 3-stage SFT datasets (plan GĐ 2).

    python scripts/prepare_sft.py
    python scripts/prepare_sft.py --translate-s3          # requires LLM_API_KEY in .env

Writes:
  data/processed/sft_s1.jsonl   (~6,000 domain adaptation QA samples)
  data/processed/sft_s2.jsonl   (~4,000 instruction samples + 15% replay from S1)
  data/processed/sft_s3.jsonl   (~2,000 clinical reasoning samples + 15% replay from S1+S2)
  results/sft_data_stats.json   (cleaning, leakage, translation, replay and checkpoint summary)

Both fixed evaluation splits (data/processed/vm14k_eval.jsonl and data/processed/cmexam_eval.jsonl)
must exist before running; the script stops immediately if either file is missing.
VM14K is NEVER used in SFT (vm14k_eval is for evaluation; vm14k_pool is reserved for the router).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any

from datasets import load_dataset
from dotenv import load_dotenv

from vicamec.config import load_config
from vicamec.data.schema import MCQItem, read_jsonl, write_jsonl
from vicamec.sft.data import (
    build_eval_overlap_index,
    convert_mcq_item,
    convert_qa_row,
    convert_reasoning_row,
    filter_records,
    mix_replay,
    record_text,
    sample_records,
    translate_records_via_api,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_JSONLS = [
    ROOT / "data/processed/vm14k_eval.jsonl",
    ROOT / "data/processed/cmexam_eval.jsonl",
]


def _load_hf_rows(repo_id: str, config: str | None = None, split: str = "train", limit: int | None = None) -> list[dict[str, Any]]:
    ds = load_dataset(repo_id, config, split=split)
    if limit is not None and len(ds) > limit:
        ds = ds.select(range(limit))
    return [dict(row) for row in ds]


def _describe_stage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    lengths = [len(record_text(r)) for r in rows]
    sources: dict[str, int] = {}
    n_replay = 0
    for r in rows:
        sources[r["source"]] = sources.get(r["source"], 0) + 1
        if r.get("is_replay"):
            n_replay += 1
    return {
        "n": len(rows),
        "n_replay": n_replay,
        "replay_share": round(n_replay / len(rows), 4),
        "sources": sources,
        "mean_chars": round(statistics.mean(lengths), 1),
        "max_chars": max(lengths),
    }


def _count_eval_leaks(rows: list[dict[str, Any]], eval_index: Any, min_ratio: float = 0.5) -> int:
    hits = 0
    for rec in rows:
        txt = record_text(rec)
        user_txt = next((m["content"] for m in rec["messages"] if m["role"] == "user"), txt)
        if eval_index.check(user_txt, min_ratio=min_ratio)["leak"] or eval_index.check(txt, min_ratio=min_ratio)["leak"]:
            hits += 1
    return hits


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Prepare 3-stage SFT datasets (s1, s2, s3).")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/sft.yaml")
    ap.add_argument("--s1-limit", type=int, default=6000)
    ap.add_argument("--s2-limit", type=int, default=4000)
    ap.add_argument("--s3-limit", type=int, default=2000)
    ap.add_argument("--replay-ratio", type=float, default=None, help="Defaults to replay_ratio in configs/sft.yaml.")
    ap.add_argument("--max-chars", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--eval-jsonls",
        type=Path,
        nargs="+",
        default=DEFAULT_EVAL_JSONLS,
        help="Evaluation JSONL files to check for leakage (all must exist).",
    )
    ap.add_argument("--extra-mcq", type=Path, default=None, help="Optional non-VM14K MCQ jsonl to mix into S2.")
    ap.add_argument("--translate-s3", action="store_true", help="Translate S3 from English to Vietnamese via LLM API.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    a = ap.parse_args()

    cfg = load_config(a.config)
    replay_ratio = float(a.replay_ratio if a.replay_ratio is not None else cfg.get("replay_ratio", 0.15))
    checkpoints = {st["name"]: st["output"] for st in cfg.get("stages", [])}

    # Fail fast if any required evaluation file is missing or empty
    eval_paths = [Path(p) for p in a.eval_jsonls]
    print("Building leakage index from:", ", ".join(str(p) for p in eval_paths))
    eval_index = build_eval_overlap_index(eval_paths)
    eval_counts = {p.name: sum(1 for _ in read_jsonl(p)) for p in eval_paths}

    if a.extra_mcq is not None and not a.extra_mcq.exists():
        raise FileNotFoundError(f"--extra-mcq file not found: {a.extra_mcq}")

    # --- Stage 1: Domain adaptation (ViHealthQA + vietnamese-medical-qa) ---
    print("Loading Stage 1 datasets (ViHealthQA, vietnamese-medical-qa)...")
    s1_raw: list[dict[str, Any] | None] = []
    half = max(1, a.s1_limit // 2)
    for row in _load_hf_rows("tarudesu/ViHealthQA", split="train"):
        s1_raw.append(convert_qa_row(row, source="vihealthqa", stage="s1_domain"))
    for row in _load_hf_rows("hungnm/vietnamese-medical-qa", split="train"):
        s1_raw.append(convert_qa_row(row, source="vietnamese_medical_qa", stage="s1_domain"))

    s1_clean, s1_filter_stats = filter_records(s1_raw, eval_index=eval_index, max_chars=a.max_chars)
    s1_vh = sample_records([r for r in s1_clean if r["source"] == "vihealthqa"], half, seed=a.seed)
    s1_vm = sample_records([r for r in s1_clean if r["source"] == "vietnamese_medical_qa"], a.s1_limit - len(s1_vh), seed=a.seed + 1)
    s1_final = sample_records(s1_vh + s1_vm, a.s1_limit, seed=a.seed + 2)
    if not s1_final:
        raise RuntimeError("Stage 1 produced 0 samples after filtering.")

    # --- Stage 2: Instruction following (ViMedAQA + optional non-VM14K MCQ) ---
    print("Loading Stage 2 dataset (ViMedAQA)...")
    s2_raw: list[dict[str, Any] | None] = []
    for row in _load_hf_rows("tmnam20/ViMedAQA", split="train"):
        s2_raw.append(convert_qa_row(row, source="vimedaqa", stage="s2_instruction"))
    if a.extra_mcq is not None:
        for row in read_jsonl(a.extra_mcq):
            s2_raw.append(convert_mcq_item(MCQItem.from_dict(row), stage="s2_instruction"))

    s2_clean, s2_filter_stats = filter_records(s2_raw, eval_index=eval_index, max_chars=a.max_chars)
    s2_core = sample_records(s2_clean, a.s2_limit, seed=a.seed + 10)
    if not s2_core:
        raise RuntimeError("Stage 2 produced 0 samples after filtering.")
    s2_final = mix_replay(s2_core, s1_final, replay_ratio=replay_ratio, seed=a.seed + 11)

    # --- Stage 3: Clinical reasoning (medical-o1-reasoning-SFT) ---
    print("Loading Stage 3 dataset (FreedomIntelligence/medical-o1-reasoning-SFT)...")
    s3_raw: list[dict[str, Any] | None] = []
    for row in _load_hf_rows("FreedomIntelligence/medical-o1-reasoning-SFT", config="en", split="train"):
        s3_raw.append(convert_reasoning_row(row, source="medical_o1_sft", stage="s3_reasoning", lang="en"))

    s3_clean, s3_filter_stats = filter_records(s3_raw, eval_index=eval_index, max_chars=a.max_chars)
    s3_core = sample_records(s3_clean, a.s3_limit, seed=a.seed + 20)
    s3_post_translate_stats: dict[str, int] | None = None
    if a.translate_s3:
        if not os.getenv("LLM_API_KEY", "").strip():
            raise SystemExit("ERROR: --translate-s3 requires LLM_API_KEY in .env or environment.")
        print(f"Translating {len(s3_core)} S3 samples to Vietnamese via API (cached)...")
        s3_translated = translate_records_via_api(s3_core, cache_path=a.out_dir / "sft_s3_vi_cache.jsonl")
        # Re-check leakage and length against both eval splits AFTER translation
        s3_core, s3_post_translate_stats = filter_records(s3_translated, eval_index=eval_index, max_chars=a.max_chars)
    if not s3_core:
        raise RuntimeError("Stage 3 produced 0 samples after filtering.")
    s3_final = mix_replay(s3_core, s1_final + s2_core, replay_ratio=replay_ratio, seed=a.seed + 21)

    # Final post-mix leakage verification across all 3 stages
    post_mix_leaks = {
        "s1_domain": _count_eval_leaks(s1_final, eval_index),
        "s2_instruction": _count_eval_leaks(s2_final, eval_index),
        "s3_reasoning": _count_eval_leaks(s3_final, eval_index),
    }
    if any(v > 0 for v in post_mix_leaks.values()):
        raise RuntimeError(f"Post-mix leakage verification failed: {post_mix_leaks}")

    # --- Write outputs ---
    write_jsonl(a.out_dir / "sft_s1.jsonl", s1_final)
    write_jsonl(a.out_dir / "sft_s2.jsonl", s2_final)
    write_jsonl(a.out_dir / "sft_s3.jsonl", s3_final)

    stats = {
        "seed": a.seed,
        "eval_files_checked": eval_counts,
        "s3_translated_vi": bool(a.translate_s3),
        "replay_ratio": replay_ratio,
        "checkpoints": checkpoints,
        "post_mix_leakage_hits": post_mix_leaks,
        "s1_filter": s1_filter_stats,
        "s2_filter": s2_filter_stats,
        "s3_filter": s3_filter_stats,
        "s3_post_translate_filter": s3_post_translate_stats,
        "s1_final": _describe_stage(s1_final),
        "s2_final": _describe_stage(s2_final),
        "s3_final": _describe_stage(s3_final),
    }
    stats_path = ROOT / "results/sft_data_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
