"""Run a single-pass system on an evaluation split and write one result folder.

    python -m vicamec.eval.run --config configs/baseline_zeroshot.yaml --split vm14k_eval
    python -m vicamec.eval.run --config configs/baseline_cot.yaml --backend ollama --limit 50

Systems (config key `system`): `direct` (B1), or one expert without a judge: `cot` (B2),
`rag` (B3), `kg`. The multi-expert system is vicamec.pipeline.

Output: results/<setup>/<split>/<run_id>/
  predictions.jsonl  id, raw output, extracted letter and method, gold, tokens, seconds
  metrics.json       accuracy + 95% CI, by difficulty / option count / specialty,
                     extraction failures, cost, and the config that produced it
<setup> names backend and precision, so 4-bit laptop runs never mix with fp16 Kaggle runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..data import MCQItem, read_jsonl, write_jsonl
from ..llm import CachedLLM, Request, build_llm
from ..prompts import SYSTEM, direct_prompt, expert_prompt
from .extract import extract_answer
from .metrics import accuracy, bootstrap_ci, grouped_accuracy


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="vm14k_eval", help="file name in data/processed/ without .jsonl")
    ap.add_argument("--backend", choices=["vllm", "ollama"], help="override engine.backend")
    ap.add_argument("--limit", type=int, help="first N questions only (the split order is already random)")
    ap.add_argument("--no-sft", action="store_true", help="base model instead of the SFT adapter")
    ap.add_argument("--adapter", help="override model.adapter, e.g. models/sft_s12")
    ap.add_argument("--run-id", help="override the output folder name")


def setup(args: argparse.Namespace, variant: list[str] | None = None) -> tuple[dict, list[MCQItem], Path, CachedLLM]:
    cfg = load_config(args.config)
    if args.backend:
        cfg["engine"]["backend"] = args.backend
    if args.adapter:
        cfg["model"]["adapter"] = args.adapter
    if args.no_sft:
        cfg["model"]["adapter"] = None
    tags = (["nosft"] if args.no_sft else [Path(args.adapter).name] if args.adapter else []) + (variant or [])
    cfg["run_id"] = args.run_id or "__".join([cfg["run_id"], *tags])
    items = load_split(cfg, args.split, args.limit)
    root = Path(cfg["results_dir"]) / cfg["engine"][cfg["engine"]["backend"]]["setup"]
    out = root / (f"{args.split}-{args.limit}" if args.limit else args.split) / cfg["run_id"]
    return cfg, items, out, build_llm(cfg, root / "cache" / f"{args.split}.jsonl")


def load_split(cfg: dict, split: str, limit: int | None = None) -> list[MCQItem]:
    path = Path(cfg["data"]["processed_dir"]) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python scripts/prepare_eval.py")
    return [MCQItem.from_dict(d) for d in read_jsonl(path)][:limit]


def load_contexts(cfg: dict, expert: str, split: str) -> dict[str, str]:
    """Retrieved text per question: data/processed/context_<expert>_<split>.jsonl, rows {id, context}."""
    if expert == "cot":
        return {}
    path = Path(cfg["data"]["processed_dir"]) / f"context_{expert}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; the {expert.upper()} expert needs it (GĐ 3, see data/README.md)")
    return {d["id"]: d["context"] for d in read_jsonl(path)}


def need_contexts(contexts: dict[str, str], items: list[MCQItem], expert: str) -> None:
    if expert != "cot" and (missing := [i.id for i in items if i.id not in contexts]):
        raise KeyError(f"{len(missing)} questions have no {expert} context, e.g. {missing[0]}")


def summarize(rows: list[dict], cfg: dict, extra: dict | None = None) -> dict:
    ok = [r["correct"] for r in rows]
    n = len(rows)
    lo, hi = bootstrap_ci(ok)
    return {
        "run_id": cfg["run_id"], "n": n, "accuracy": round(accuracy(ok), 4), "ci95": [round(lo, 4), round(hi, 4)],
        "extraction": {m: sum(r["method"] == m for r in rows) for m in ("marker", "fallback", "none")},
        "truncated": sum(r.get("truncated", False) for r in rows),
        "by_difficulty": grouped_accuracy(ok, [r["difficulty"] for r in rows]),
        "by_n_options": grouped_accuracy(ok, [r["n_options"] for r in rows]),
        "by_specialty": {k: v for k, v in grouped_accuracy(ok, [r["specialty"] for r in rows]).items() if v["n"] >= 20},
        "cost_per_question": {k: round(sum(r[k] for r in rows) / n, 3)
                              for k in ("calls", "prompt_tokens", "output_tokens", "seconds")},
        **(extra or {}),
        "config": {k: cfg[k] for k in ("system", "model", "engine", "router", "judge", "seed") if k in cfg},
    }


def save_run(out: Path, rows: list[dict], metrics: dict) -> None:
    write_jsonl(out / "predictions.jsonl", rows)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    lo, hi = metrics["ci95"]
    print(f"{out}: accuracy {metrics['accuracy']:.4f} [{lo:.3f}, {hi:.3f}] n={metrics['n']} "
          f"extraction={metrics['extraction']} truncated={metrics['truncated']}")


def base_row(item: MCQItem) -> dict:
    return {"id": item.id, "gold": item.answer, "difficulty": item.difficulty, "specialty": item.specialty,
            "n_options": len(item.options)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    cfg, items, out, llm = setup(args)
    system, m = cfg["system"], cfg["model"]
    if system == "direct":
        prompts = [direct_prompt(i) for i in items]
    elif system in ("cot", "rag", "kg"):
        ctx = load_contexts(cfg, system, args.split)
        need_contexts(ctx, items, system)
        prompts = [expert_prompt(system, i, ctx.get(i.id, "")) for i in items]
    else:
        raise ValueError(f"system {system!r} is not single-pass; use vicamec.pipeline")

    gens = llm.generate([Request(p, SYSTEM[i.lang], m["max_new_tokens"], m["temperature"], cfg["seed"])
                         for p, i in zip(prompts, items)], cfg["run_id"])
    rows = []
    for item, g in zip(items, gens):
        ex = extract_answer(g.text, "".join(item.options))
        rows.append({**base_row(item), "pred": ex.letter, "method": ex.method, "correct": ex.letter == item.answer,
                     "truncated": g.finish_reason == "length", "calls": 1, "prompt_tokens": g.prompt_tokens,
                     "output_tokens": g.output_tokens, "seconds": round(g.seconds, 4), "output": g.text})
    save_run(out, rows, summarize(rows, cfg))


if __name__ == "__main__":
    main()
