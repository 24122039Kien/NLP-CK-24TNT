"""Command line of the pipeline.

    python -m claims.run contexts --split mmlu_test --shard 0/8      # S1-S4 contexts
    python -m claims.run answer   --split mmlu_test --shard 0/8      # predictions of S0-S4
    python -m claims.run evaluate --split mmlu_test pubmedqa medqa   # metrics, tests, LaTeX table
    python -m claims.run errors   --split mmlu_test                  # sheet for manual error analysis

`contexts` and `answer` save after every block of questions and skip what is already there, so an
interrupted run continues with the same command. Shards write separate files.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from .answer import answer_all
from .translation import english
from .evaluate import error_sheet, evaluate, latex_table, load_contexts, load_split, question_scores, write_csv
from .io import (PROCESSED, RESULTS, ROOT, append_jsonl, load_claims, load_config, load_passages, load_questions,
                 parse_shard, read_shards, shard_name)
from .steps import run_all
from .summary import SYSTEMS, build_contexts

NAMES = {"S0": "S0 No context", "S1": "S1 Passages", "S2": "S2 Claims", "S3": "S3 Semantic summaries",
         "S4": "S4 CLAIMS"}
DEFAULT_SYSTEMS = list(NAMES)
NAMES["S0_en"] = "S0 Translated"
PEOPLE = ["Kiên", "Huy", "Phát", "Đăng"]


def my_questions(split: str, shard: str, limit: int | None) -> list[dict]:
    k, n = parse_shard(shard)
    return load_questions(split)[:limit][k::n]


def blocks(items: list, size: int):
    return (items[i:i + size] for i in range(0, len(items), size))


def run_contexts(args, cfg, engine) -> None:
    passages, claims = load_passages(args.split), load_claims("claims.smoke" if args.split == "smoke" else "claims")
    questions = my_questions(args.split, args.shard, args.limit)
    if args.split == "vm14k":
        questions = english(questions)
    lost = [q["id"] for q in questions if q["id"] not in passages]
    unread = {p["pid"] for q in questions for p in passages.get(q["id"], [])} - set(claims)
    if lost or unread:
        raise SystemExit(f"{len(lost)} questions have no passages and {len(unread)} passages have no claims "
                         f"(e.g. {(lost + sorted(unread))[:3]}). Finish retrieval and extraction first.")
    folder = PROCESSED / "contexts" / args.split
    done = {r["id"] for r in read_shards(folder, "graph")}
    todo = [q for q in questions if q["id"] not in done]
    print(f"{args.split} {args.shard}: {len(todo)} of {len(questions)} questions to do", flush=True)
    for block in blocks(todo, args.block):
        start = time.time()
        out = run_all({q["id"]: build_contexts(q, passages[q["id"]],
                                               [c for p in passages[q["id"]] for c in claims[p["pid"]]],
                                               cfg, engine.count_tokens) for q in block}, engine)
        seconds = (time.time() - start) / len(block)
        for s in SYSTEMS:
            append_jsonl(folder / shard_name(s, args.shard), [{"id": i, **out[i][s]} for i in out])
        # last, because a question counts as done once it is in this file
        append_jsonl(folder / shard_name("graph", args.shard),
                     [{"id": i, **out[i].get("graph", {}), "seconds": round(seconds, 2)} for i in out])
        print(f"  {len(block)} questions, {seconds:.1f} s each", flush=True)


def run_answer(args, cfg, engine) -> None:
    originals = my_questions(args.split, args.shard, args.limit)
    opt = cfg["answer"]
    systems = args.systems or (["S0", "S0_en", "S1", "S4"] if args.split == "vm14k" else DEFAULT_SYSTEMS)
    if "S0_en" in systems and args.split != "vm14k":
        raise SystemExit("S0_en is the translated VM14K control only")
    for system in systems:
        questions = english(originals) if system == "S0_en" else originals
        contexts = {q["id"]: "" for q in questions}
        if system not in ("S0", "S0_en"):
            made = load_contexts(args.split, system)
            lost = [i for i in contexts if i not in made]
            if lost:
                raise SystemExit(f"{system}: {len(lost)} questions have no context yet (e.g. {lost[:3]})")
            contexts = {i: made[i]["context"] for i in contexts}
        folder = RESULTS / args.split / system
        answered = Counter(i for i, _ in {(r["id"], r["run"]) for r in read_shards(folder, "predictions")})
        done = {i for i, n in answered.items() if n >= opt["runs"]}
        todo = [q for q in questions if q["id"] not in done]
        for block in blocks(todo, args.block):
            append_jsonl(folder / shard_name("predictions", args.shard),
                         answer_all(block, contexts, engine, opt["runs"], opt["max_new_tokens"], cfg["seed"]))
        print(f"{args.split} {args.shard} {system}: {len(todo)} questions answered", flush=True)


def run_evaluate(args) -> None:
    reports = []
    for split in args.split:
        questions, predictions, contexts = load_split(split)
        if not predictions:
            raise SystemExit(f"no predictions for {split}")
        answered = {r["id"] for rows in predictions.values() for r in rows}
        report = evaluate(split, [q for q in questions if q["id"] in answered or not args.partial], predictions, contexts)
        (RESULTS / split / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        reports.append(report)
        print(f"\n{split}: n={report['n']}, most frequent label {100 * report['majority_label']:.1f}%")
        for s, x in report["systems"].items():
            print(f"  {s}  {100 * x['accuracy']:5.1f}  [{100 * x['low']:.1f}, {100 * x['high']:.1f}]  "
                  f"macro-F1 {100 * x['macro_f1']:.1f}  unreadable {100 * x['unreadable']:.1f}%")
        for pair, t in report["pairs"].items():
            print(f"  {pair}  {100 * t['diff']:+.1f}  [{100 * t['low']:+.1f}, {100 * t['high']:+.1f}]  p={t['p']:.4f}  "
                  f"Holm {t['p_holm']:.4f}")
    if "smoke" not in args.split:
        (RESULTS / "table_main.tex").write_text(latex_table(reports, NAMES), encoding="utf-8")


def run_errors(args) -> None:
    for split in args.split:
        questions, predictions, contexts = load_split(split)
        rows = error_sheet(questions, {s: question_scores(r) for s, r in predictions.items()}, contexts["S4"], PEOPLE)
        path = PROCESSED / "errors" / f"{split}.csv"        # holds question text, so it stays out of git
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} exists and may hold manual labels. Use --overwrite to replace it.")
        write_csv(path, rows)
        print(f"{path}: {len(rows)} rows")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("contexts", "answer"):
        p = sub.add_parser(step)
        p.add_argument("--split", required=True)
        p.add_argument("--shard", default="0/1", help="k/n: this process does every n-th question")
        p.add_argument("--limit", type=int, help="only the first N questions of the split")
        p.add_argument("--block", type=int, default=64, help="questions per block (saved after each)")
        p.add_argument("--backend", default="vllm", choices=("vllm", "ollama"))
        p.add_argument("--config", default=str(ROOT / "configs" / "claims.yaml"))
        if step == "answer":
            p.add_argument("--systems", nargs="+", choices=list(NAMES))
    p = sub.add_parser("evaluate")
    p.add_argument("--split", nargs="+", required=True)
    p.add_argument("--partial", action="store_true", help="score only the answered questions (smoke tests)")
    p = sub.add_parser("errors")
    p.add_argument("--split", nargs="+", required=True)
    p.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if args.step in ("contexts", "answer"):
        from .llm import ModelEngine

        cfg = load_config(args.config)
        {"contexts": run_contexts, "answer": run_answer}[args.step](args, cfg, ModelEngine(cfg, args.backend))
    else:
        {"evaluate": run_evaluate, "errors": run_errors}[args.step](args)


if __name__ == "__main__":
    main()
