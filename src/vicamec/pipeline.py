"""End-to-end ViCAMEC inference: router -> experts -> judge loop -> consensus.

    python -m vicamec.pipeline --config configs/full.yaml --split vm14k_eval
    python -m vicamec.pipeline --config configs/full.yaml --no-router --experts cot,rag --no-sft

Inputs prepared by the other modules (JSONL in data/processed/, see data/README.md):
  router_<split>.jsonl        {id, level}     router predictions (GĐ 4)
  context_rag_<split>.jsonl   {id, context}   retrieved documents (GĐ 3a)
  context_kg_<split>.jsonl    {id, context}   subgraph as text (GĐ 3b)

Both consensus methods run on the same final reports, so they are compared on equal terms:
`pred_vote` costs nothing extra, `pred_llm` costs one more call. --consensus picks which one
counts as the system's answer (and whose cost is charged).
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from .data import MCQItem, read_jsonl
from .eval.extract import extract_answer
from .eval.metrics import accuracy, auroc
from .eval.run import add_common_args, base_row, load_contexts, need_contexts, save_run, setup, summarize
from .judge.consensus import softmax_weights, weighted_vote
from .judge.loop import Case, run_rounds
from .llm import CachedLLM, Request
from .prompts import SYSTEM, synthesis_prompt

EXPERTS = ("cot", "rag", "kg")


def assign_experts(items: list[MCQItem], cfg: dict, split: str, experts: list[str] | None,
                   random_router: bool = False) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    """Experts and router level per question. Without a router everybody gets `experts` (default all)."""
    r = cfg["router"]
    if not r["enabled"]:
        return {i.id: list(experts or EXPERTS) for i in items}, {i.id: None for i in items}
    path = Path(cfg["data"]["processed_dir"]) / f"router_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing (router output, GĐ 4); pass --no-router to run without it")
    levels = {d["id"]: d["level"] for d in read_jsonl(path)}
    if missing := [i.id for i in items if i.id not in levels]:
        raise KeyError(f"{len(missing)} questions have no router level, e.g. {missing[0]}")
    if random_router:   # control: same level distribution, assigned at random
        values = [levels[i.id] for i in items]
        random.Random(cfg["seed"]).shuffle(values)
        levels = dict(zip((i.id for i in items), values))
    allowed = set(experts or EXPERTS)
    plan = {i.id: [e for e in r["policy"][levels[i.id]] if e in allowed] for i in items}
    if any(not v for v in plan.values()):
        raise ValueError("--experts leaves some questions without an expert under this router policy")
    return plan, {i.id: levels[i.id] for i in items}


def synthesize(cases: list[Case], llm: CachedLLM, judge: dict) -> dict[str, str | None]:
    reqs = [Request(synthesis_prompt(c.item, c.reports, c.totals, softmax_weights(c.totals)), SYSTEM[c.item.lang],
                    judge["max_new_tokens"], judge["temperature"], judge["seed"]) for c in cases]
    out = {}
    for c, g in zip(cases, llm.generate(reqs, "synthesis")):
        c.spend("synthesis", g)
        out[c.item.id] = extract_answer(g.text, "".join(c.item.options)).letter
    return out


def run(items: list[MCQItem], plan: dict, levels: dict, contexts: dict, llm: CachedLLM, cfg: dict,
        consensus: str) -> list[dict]:
    judge = {**cfg["judge"], "seed": cfg["seed"]}
    gen = {**cfg["model"], "seed": cfg["seed"]}
    cases = [Case(i, plan[i.id], {e: contexts[e][i.id] for e in plan[i.id] if e != "cot"}) for i in items]
    run_rounds(cases, llm, gen, judge)
    by_llm = synthesize(cases, llm, judge) if "llm" in judge["consensus"] else {}

    rows = []
    for c in cases:
        vote, synth = weighted_vote(c.answers, c.totals), by_llm.get(c.item.id)
        pred = vote if consensus == "vote" else synth
        used = {s: u for s, u in c.usage.items() if s != "synthesis" or consensus == "llm"}
        rows.append({
            **base_row(c.item), "pred": pred, "correct": pred == c.item.answer,
            "method": "none" if pred is None else "marker",
            "pred_vote": vote, "pred_llm": synth, "level": levels[c.item.id], "experts": c.experts,
            "answers": c.answers, "scores": {e: vars(s) for e, s in c.scores.items()}, "totals": c.totals,
            "s_max": max(c.totals.values()), "rounds": c.rounds, "judge_failures": c.judge_failures,
            "history": c.history,
            "calls": sum(u.calls for u in used.values()),
            "prompt_tokens": sum(u.prompt_tokens for u in used.values()),
            "output_tokens": sum(u.output_tokens for u in used.values()),
            "seconds": round(sum(u.seconds for u in used.values()), 4),
            "usage": {s: vars(u) for s, u in c.usage.items()}, "reports": c.reports,
        })
    return rows


def diagnostics(rows: list[dict], tau: float) -> dict:
    """What the paper leaves out: does revising help, and does the judge know right from wrong?"""
    n = len(rows)

    def vote_at(r: dict, first: bool) -> bool:
        h = r["history"][0 if first else -1]
        return weighted_vote(h["answers"], h["totals"]) == r["gold"]

    before, after = [vote_at(r, True) for r in rows], [vote_at(r, False) for r in rows]
    # judge quality on first drafts: every (report score, report correct) pair, before any selection
    pairs = [(h["totals"][e], a == r["gold"]) for r in rows for h in r["history"][:1]
             if h["judge_ok"] for e, a in h["answers"].items()]
    return {
        "accuracy_vote": round(accuracy([r["pred_vote"] == r["gold"] for r in rows]), 4),
        "accuracy_llm": round(accuracy([r["pred_llm"] == r["gold"] for r in rows]), 4)
        if any(r["pred_llm"] for r in rows) else None,
        "llm_answer_nobody_gave": sum(r["pred_llm"] is not None and r["pred_llm"] not in r["answers"].values()
                                      for r in rows),
        "oracle_any_expert": round(accuracy([r["gold"] in r["answers"].values() for r in rows]), 4),
        "experts_per_question": round(sum(len(r["experts"]) for r in rows) / n, 3),
        "levels": dict(Counter(str(r["level"]) for r in rows)),
        "rounds": dict(sorted(Counter(r["rounds"] for r in rows).items())),
        "revision": {"accuracy_first_draft": round(accuracy(before), 4), "accuracy_final": round(accuracy(after), 4),
                     "fixed": sum(b < a for b, a in zip(before, after)),
                     "broken": sum(b > a for b, a in zip(before, after))},
        "judge": {"auroc_first_draft": auroc([s for s, _ in pairs], [y for _, y in pairs]),
                  "accept_rate_first_draft": round(sum(s >= tau for s, _ in pairs) / len(pairs), 4) if pairs else None,
                  "accept_rate_when_wrong": round(sum(s >= tau for s, y in pairs if not y)
                                                  / max(1, sum(not y for _, y in pairs)), 4),
                  "unreadable_rounds": sum(r["judge_failures"] for r in rows)},
        "output_tokens_by_stage": {s: round(sum(r["usage"].get(s, {}).get("output_tokens", 0) for r in rows) / n, 1)
                                   for s in ("cot", "rag", "kg", "judge", "revise", "synthesis")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--no-router", action="store_true", help="give every question the same experts")
    ap.add_argument("--random-router", action="store_true", help="control: shuffle router levels")
    ap.add_argument("--experts", help="comma-separated subset of cot,rag,kg")
    ap.add_argument("--consensus", choices=["llm", "vote"], default="vote")
    ap.add_argument("--max-rounds", type=int, help="revision rounds; 0 = no revision")
    args = ap.parse_args()
    experts = args.experts.split(",") if args.experts else None
    if experts and set(experts) - set(EXPERTS):
        ap.error(f"unknown expert in {args.experts}")
    # every ablation flag shows up in the folder name, so variants never overwrite each other
    cfg, items, out, llm = setup(args, [t for on, t in (
        (args.no_router, "norouter"), (args.random_router, "randrouter"), (experts, "+".join(experts or [])),
        (args.max_rounds is not None, f"T{args.max_rounds}"), (args.consensus == "llm", "llm")) if on])
    if args.no_router:
        cfg["router"]["enabled"] = False
    if args.max_rounds is not None:
        cfg["judge"]["max_rounds"] = args.max_rounds

    plan, levels = assign_experts(items, cfg, args.split, experts, args.random_router)
    contexts = {}
    for e in EXPERTS:
        users = [i for i in items if e in plan[i.id]]
        if users:
            contexts[e] = load_contexts(cfg, e, args.split)
            need_contexts(contexts[e], users, e)
    rows = run(items, plan, levels, contexts, llm, cfg, args.consensus)
    save_run(out, rows, summarize(rows, cfg, {"consensus": args.consensus, **diagnostics(rows, cfg["judge"]["threshold"])}))


if __name__ == "__main__":
    main()
