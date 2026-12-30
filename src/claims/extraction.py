"""Claims with triples from passages (Prompts 1, 2, 6), and the summary judge (Prompts 12-14).

    python -m claims.extraction speed                                          # tokens per second of this GPU
    python -m claims.extraction extract --split mmlu_val mmlu_test --shard 0/8 # claims.0-of-8.jsonl
    python -m claims.extraction judge   --split mmlu_val --system S3 S4        # needs the contexts

A passage used by several questions or sets is read once. `extract` saves after every block and skips the
passages already in claims*.jsonl, so an interrupted run continues with the same command.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from . import prompts
from .evaluate import load_contexts, write_csv
from .io import (PROCESSED, RESULTS, ROOT, append_jsonl, load_config, load_passages, load_questions, parse_shard,
                 read_shards, shard_name)

_INLINE = re.compile(r"\bCLAIM\s*:\s*(?P<text>.+?)\s*\|\s*SUBJECT\s*:\s*(?P<subj>.+?)\s*\|\s*"
                     r"PREDICATE\s*:\s*(?P<pred>.+?)\s*\|\s*OBJECT\s*:\s*(?P<obj>.+?)\s*$", re.IGNORECASE)
_CLAIM_ONLY = re.compile(r"^(?:[-*•]|\d+[.)])?\s*CLAIM\s*:\s*(.+)$", re.IGNORECASE)
_PARTS = [re.compile(name + r"\s*:\s*(.+)", re.IGNORECASE) for name in ("SUBJECT", "PREDICATE", "OBJECT")]
_YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


# --- reading the model's answers ---------------------------------------------------------------

def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().strip("`\"'")


def parse_claims(raw: str) -> tuple[list[dict], list[str]]:
    """(claims with a triple, claims without a readable triple)"""
    complete, bare = [], []
    for line in raw.splitlines():
        m = _INLINE.search(line.strip())
        claim = {k: _clean(v) for k, v in m.groupdict().items()} if m else {}
        if claim and all(claim.values()):
            complete.append(claim)
        elif m := _CLAIM_ONLY.match(line.strip()):
            text = _clean(m.group(1).split("|")[0])
            if len(text) >= 8:
                bare.append(text)
    return complete, bare


def parse_triple(raw: str) -> dict | None:
    found = [p.search(raw) for p in _PARTS]
    values = [_clean(m.group(1)) for m in found if m]
    return dict(zip(("subj", "pred", "obj"), values)) if len(values) == 3 and all(values) else None


def unique(claims: Iterable[dict]) -> list[dict]:
    """Drop claims that differ only in case or punctuation."""
    seen: dict[str, dict] = {}
    for c in claims:
        seen.setdefault(re.sub(r"\W+", " ", c["text"].lower()).strip(), c)
    return [c for key, c in seen.items() if key]


# --- extraction --------------------------------------------------------------------------------

def unique_passages(rows: Iterable[Sequence[dict]]) -> list[tuple[str, str]]:
    """(pid, text) of every passage once, in the order of first use."""
    out: dict[str, str] = {}
    for passages in rows:
        for p in passages:
            out.setdefault(p["pid"], p["text"])
    return list(out.items())


def _whole_lines(raw: str, engine, limit: int) -> str:
    """An answer that hit the token limit ends in the middle of a claim: drop that line."""
    return raw.rpartition("\n")[0] if engine.count_tokens(raw) >= limit - 1 else raw


def extract(passages: Sequence[tuple[str, str]], engine, opt: dict) -> tuple[list[dict], Counter]:
    """One row {pid, claims} for each passage, also when no claim was found, and the counts for the report.
    A passage without a readable claim is asked once more; the answers that failed are kept in `unread`."""
    limit = opt["max_new_tokens"]
    stats = Counter(passages=len(passages))
    complete: list[list[dict]] = [[] for _ in passages]
    bare: list[list[str]] = [[] for _ in passages]
    unread: dict[int, list[str]] = {}

    def ask(indices: list[int], requests: list[str], name: str) -> None:
        for i, raw in zip(indices, engine.generate(requests, limit) if requests else []):
            stats["output_tokens"] += engine.count_tokens(raw)
            good, rest = parse_claims(_whole_lines(raw, engine, limit))
            stats[name] += len(good) + len(rest)
            complete[i] += good
            bare[i] += rest
            if not (complete[i] or bare[i]):
                unread.setdefault(i, []).append(raw)

    ask(list(range(len(passages))), [prompts.extract_claims(text) for _, text in passages], "first_pass")
    failed = list(unread)
    stats["asked_again"] = len(failed)
    ask(failed, [prompts.extract_again(passages[i][1]) for i in failed], "after_asking_again")
    if opt["two_pass"]:
        again = [i for i in range(len(passages)) if complete[i] or bare[i]]
        ask(again, [prompts.missed_claims(passages[i][1], [c["text"] for c in complete[i]] + bare[i])
                    for i in again], "second_pass")
    lost = [(i, text) for i, texts in enumerate(bare) for text in texts]
    stats["without_triple"] = len(lost)
    for (i, text), raw in zip(lost, engine.generate([prompts.triple(t) for _, t in lost], opt["triple_tokens"])
                              if lost else []):
        stats["output_tokens"] += engine.count_tokens(raw)
        if found := parse_triple(raw):
            complete[i].append({"text": text, **found})
        else:
            stats["dropped"] += 1
    rows = [{"pid": pid, "claims": [{"cid": f"{pid}_c{j}", **c} for j, c in enumerate(unique(claims), 1)],
             **({"unread": unread[i]} if i in unread else {})}
            for i, ((pid, _), claims) in enumerate(zip(passages, complete))]
    stats["claims"] = sum(len(r["claims"]) for r in rows)
    stats["empty_passages"] = sum(not r["claims"] for r in rows)
    return rows, stats


# --- judge -------------------------------------------------------------------------------------

def parse_yes_no(raw: str) -> bool | None:
    m = _YES_NO.search(raw)
    return m.group(1).lower() == "yes" if m else None


def statements(summary: str, limit: int = 12) -> list[str]:
    """The first sentences of a summary, without list marks such as "[2]"."""
    parts = re.split(r"\n+|(?<=[.!?])\s+", summary.strip())
    parts = [re.sub(r"^(?:\[\d+\]|[-*•]|\d+[.)])\s*", "", p).strip() for p in parts]
    return [p for p in parts if len(p) >= 20][:limit]


def cut(text: str, engine, limit: int) -> str:
    n = engine.count_tokens(text)
    return text if n <= limit else text[:int(len(text) * limit / n)]


def judge(items: Sequence[dict], engine, opt: dict) -> tuple[dict, list[dict]]:
    """items: {id, question, passages, context}. Returns the three rates and one row per judged statement."""
    requests: dict[str, list[tuple[str, str, str]]] = {"source_diversity": [], "faithfulness": [], "relevancy": []}
    for it in items:
        docs = [cut(p["text"], engine, opt["passage_tokens"]) for p in it["passages"]]
        joined = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
        requests["source_diversity"] += [(it["id"], p["pid"], prompts.judge_source(d, it["context"]))
                                         for p, d in zip(it["passages"], docs)]
        for s in statements(it["context"]):
            requests["faithfulness"].append((it["id"], s, prompts.judge_faithful(joined, s)))
            requests["relevancy"].append((it["id"], s, prompts.judge_relevant(it["question"], s)))
    report, sheet = {"questions": len(items)}, []
    for metric, rows in requests.items():
        answers = engine.generate([r[2] for r in rows], opt["max_new_tokens"]) if rows else []
        said = [parse_yes_no(a) for a in answers]
        valid = [s for s in said if s is not None]
        report[metric] = {"rate": round(sum(valid) / len(valid), 4) if valid else None, "judged": len(valid),
                          "unreadable": len(said) - len(valid)}
        if metric != "source_diversity":
            sheet += [{"metric": metric, "id": i, "statement": s, "judge": yes, "judge_raw": raw, "human": ""}
                      for (i, s, _), yes, raw in zip(rows, said, answers)]
    return report, sheet


# --- speed -------------------------------------------------------------------------------------

SAMPLE = [
    "Type IIx skeletal muscle fibers rely primarily on anaerobic glycolysis, exhibit high myosin ATPase activity, "
    "and fatigue rapidly during maximal sprinting, whereas type I fibers are oxidative and fatigue-resistant.",
    "During acute exercise, increased sympathetic nervous system activity releases acetylcholine at preganglionic "
    "synapses in the adrenal medulla, stimulating chromaffin cells to secrete epinephrine into the bloodstream.",
    "Severe internal hemorrhage reduces venous return and stroke volume, triggering baroreceptor-mediated "
    "sympathetic activation that produces tachycardia, tachypnea and hypotension.",
    "Angiotensin-converting enzyme inhibitors reduce intraglomerular pressure by preferentially dilating the "
    "efferent arteriole and slow the progression of diabetic nephropathy.",
    "Early cast-related complaints, including disproportionate pain and tightness, are associated with an increased "
    "risk of developing complex regional pain syndrome after distal radius fracture.",
    "Helicobacter pylori colonizes the gastric mucosa by producing urease, which hydrolyzes urea into ammonia and "
    "carbon dioxide to neutralize surrounding gastric acid.",
    "In autosomal recessive inheritance, two heterozygous carrier parents have a 25 percent risk per pregnancy of "
    "having an affected child and a 50 percent chance of having an unaffected carrier.",
    "Metformin decreases hepatic gluconeogenesis primarily by activating AMP-activated protein kinase and "
    "inhibiting mitochondrial respiratory-chain complex I.",
]


def speed(engine, opt: dict, copies: int = 16) -> dict:
    """Output tokens per second on one GPU, with a batch about as large as in a real run."""
    engine.generate([prompts.extract_claims(SAMPLE[0])], 8)                       # load the model first
    requests = [prompts.extract_claims(f"{text} (Sample {i}.)") for i in range(copies) for text in SAMPLE]
    start = time.perf_counter()
    answers = engine.generate(requests, opt["max_new_tokens"])
    seconds = time.perf_counter() - start
    tokens = sum(engine.count_tokens(a) for a in answers)
    return {"requests": len(requests), "seconds": round(seconds, 1), "output_tokens": tokens,
            "output_tokens_per_second": round(tokens / max(seconds, 1e-6), 1)}


# --- command line ------------------------------------------------------------------------------

def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.name, json.dumps(report, ensure_ascii=False), flush=True)


def run_extract(args, cfg, engine) -> None:
    k, n = parse_shard(args.shard)
    mine = unique_passages(p for split in args.split for p in load_passages(split).values())[k::n][:args.limit]
    done = {r["pid"] for r in read_shards(PROCESSED, "claims")}
    todo = [p for p in mine if p[0] not in done]
    print(f"{args.shard}: {len(todo)} of {len(mine)} passages to read", flush=True)
    out = PROCESSED / shard_name("claims", args.shard)
    for start in range(0, len(todo), args.block):
        began = time.time()
        rows, stats = extract(todo[start:start + args.block], engine, cfg["extraction"])
        append_jsonl(out, rows)
        stats["seconds"] = round(time.time() - began, 1)
        append_jsonl(RESULTS / "extraction" / shard_name("stats", args.shard), [dict(stats)])
        print(f"  {dict(stats)}", flush=True)


def run_judge(args, cfg, engine) -> None:
    opt = cfg["judge"]
    for split in args.split:
        questions, passages = load_questions(split), load_passages(split)
        random.Random(cfg["seed"]).shuffle(questions)                  # the same questions for every system
        for system in args.system:
            path = PROCESSED / "judge" / f"{split}_{system}.csv"       # holds passage content: not in git
            if path.exists():
                raise SystemExit(f"{path} exists and may hold manual labels. Move it away first.")
            contexts = load_contexts(split, system)
            items = [{"id": q["id"], "question": q["question"], "passages": passages[q["id"]],
                      "context": contexts[q["id"]]["context"]} for q in questions[:args.limit or opt["questions"]]
                     if contexts.get(q["id"], {}).get("context")]
            report, sheet = judge(items, engine, opt)
            _write(RESULTS / split / f"judge_{system}.json", {"model": cfg["models"]["judge"], **report})
            rng = random.Random(cfg["seed"])
            write_csv(path, rng.sample(sheet, min(opt["human_check"], len(sheet))))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    s, e, j = (sub.add_parser(name) for name in ("speed", "extract", "judge"))
    e.add_argument("--shard", default="0/1", help="k/n: this process reads every n-th passage")
    e.add_argument("--block", type=int, default=256, help="passages per block (saved after each)")
    j.add_argument("--system", nargs="+", default=["S3", "S4"])
    for p in (e, j):
        p.add_argument("--split", nargs="+", required=True)
        p.add_argument("--limit", type=int, help="first N passages (extract) or questions (judge) only")
    for p in (s, e, j):
        p.add_argument("--backend", default="vllm", choices=("vllm", "ollama"))
        p.add_argument("--config", default=str(ROOT / "configs" / "claims.yaml"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    from .llm import ModelEngine

    if args.step == "judge":
        engine = ModelEngine({**cfg, "models": {**cfg["models"], "vllm": cfg["models"]["judge"]},
                              "vllm": cfg["judge"]["vllm"]}, args.backend)
        run_judge(args, cfg, engine)
    elif args.step == "extract":
        run_extract(args, cfg, ModelEngine({**cfg, "vllm": cfg["extraction"]["vllm"]}, args.backend))
    else:
        report = speed(ModelEngine({**cfg, "vllm": cfg["extraction"]["vllm"]}, args.backend), cfg["extraction"])
        _write(RESULTS / f"speed_{args.backend}.json", {"model": cfg["models"][args.backend], **report})


if __name__ == "__main__":
    main()
