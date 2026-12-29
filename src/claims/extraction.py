"""Atomic claim + triple extraction (Prompt 1, 2, 6) and summary judge (Prompt 12–14).

Reads retrieved passages:
    data/processed/passages_<split>.jsonl   ({"id": qid, "passages": [{"pid", "source", "text", "score"}]})
Writes deduplicated per-passage claims (resumable, append-safe):
    data/processed/claims.jsonl             ({"pid": pid, "claims": [{"cid", "text", "subj", "pred", "obj"}]})

CLI examples:
    python -m claims.extraction --passages data/processed/passages_mmlu_val.jsonl --out data/processed/claims.jsonl
    python -m claims.extraction --passages data/processed/passages_mmlu_test.jsonl --shard 0/2 --out data/processed/claims_0.jsonl
    python -m claims.extraction --judge-summaries --contexts data/processed/contexts_s4_mmlu_val.jsonl \
        --passages data/processed/passages_mmlu_val.jsonl --questions data/processed/questions_mmlu_val.jsonl \
        --out results/judge_s4_val.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .llm import CachedLLM, Request, build_llm, load_config
from .prompts import (
    SYSTEM_EXTRACTOR,
    SYSTEM_JUDGE,
    prompt_extract_pass1,
    prompt_extract_pass2,
    prompt_faithfulness,
    prompt_relevancy,
    prompt_source_diversity,
    prompt_triple_fallback,
)

_INLINE_RE = re.compile(
    r"(?:^|\b)CLAIM\s*:\s*(?P<claim>.+?)\s*\|\s*"
    r"SUBJECT\s*:\s*(?P<subj>.+?)\s*\|\s*"
    r"PREDICATE\s*:\s*(?P<pred>.+?)\s*\|\s*"
    r"OBJECT\s*:\s*(?P<obj>.+?)\s*$",
    flags=re.IGNORECASE,
)
_CLAIM_ONLY_RE = re.compile(r"^(?:[-*•]|\d+[.)])?\s*CLAIM\s*:\s*(.+)$", flags=re.IGNORECASE)
_SUBJ_RE = re.compile(r"SUBJECT\s*:\s*(.+)", flags=re.IGNORECASE)
_PRED_RE = re.compile(r"PREDICATE\s*:\s*(.+)", flags=re.IGNORECASE)
_OBJ_RE = re.compile(r"OBJECT\s*:\s*(.+)", flags=re.IGNORECASE)
_YES_NO_RE = re.compile(r"\b(yes|no)\b", flags=re.IGNORECASE)


@dataclass
class ClaimTriple:
    cid: str
    text: str
    subj: str
    pred: str
    obj: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _clean_field(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().strip("`\"'")


def parse_inline_claims(raw_text: str) -> tuple[list[dict[str, str]], list[str]]:
    """Parse Prompt 1 / Prompt 2 output into complete triples and claim-only fallbacks.

    Returns:
      (complete_records, needs_triple_fallback_texts)
    """
    if not raw_text or "NO_ADDITIONAL_CLAIMS" in raw_text.upper():
        return [], []
    complete: list[dict[str, str]] = []
    needs_fallback: list[str] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _INLINE_RE.search(line)
        if m:
            claim = _clean_field(m.group("claim"))
            subj = _clean_field(m.group("subj"))
            pred = _clean_field(m.group("pred"))
            obj = _clean_field(m.group("obj"))
            if claim and subj and pred and obj:
                complete.append({"text": claim, "subj": subj, "pred": pred, "obj": obj})
                continue
            if claim:
                needs_fallback.append(claim)
                continue
        m_claim = _CLAIM_ONLY_RE.match(line)
        if m_claim:
            claim_txt = _clean_field(m_claim.group(1).split("|")[0])
            if len(claim_txt) >= 8:
                needs_fallback.append(claim_txt)
    return complete, needs_fallback


def parse_triple_fallback(raw_text: str) -> tuple[str, str, str] | None:
    """Parse Prompt 6 three-line SUBJECT / PREDICATE / OBJECT output."""
    if not raw_text:
        return None
    ms = _SUBJ_RE.search(raw_text)
    mp = _PRED_RE.search(raw_text)
    mo = _OBJ_RE.search(raw_text)
    if not (ms and mp and mo):
        return None
    subj = _clean_field(ms.group(1))
    pred = _clean_field(mp.group(1))
    obj = _clean_field(mo.group(1))
    if not (subj and pred and obj):
        return None
    return subj, pred, obj


def _dedup_claims(items: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for it in items:
        key = re.sub(r"\W+", " ", it["text"].lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def load_unique_passages(passages_paths: Sequence[str | Path]) -> list[tuple[str, str]]:
    """Collect unique (pid, text) pairs across one or more passages_<split>.jsonl files."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for path in passages_paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for p in row.get("passages", []):
                    pid = str(p["pid"])
                    txt = str(p.get("text", "")).strip()
                    if pid not in seen and txt:
                        seen.add(pid)
                        out.append((pid, txt))
    return out


def slice_shard(items: Sequence[Any], shard: str | None) -> list[Any]:
    """Slice list by 'idx/total' (0-indexed) for parallel Kaggle 2xT4 workers."""
    if not shard:
        return list(items)
    idx_s, total_s = shard.split("/", 1)
    idx, total = int(idx_s), int(total_s)
    if not (0 <= idx < total):
        raise ValueError(f"Invalid shard {shard!r}: expected 0 <= idx < total")
    return [x for i, x in enumerate(items) if i % total == idx]


def extract_claims_for_passages(
    passages: Sequence[tuple[str, str]],
    llm: CachedLLM,
    *,
    out_path: str | Path | None = None,
    two_pass: bool = True,
    triple_fallback: bool = True,
    max_new_tokens: int = 1024,
    fallback_max_new_tokens: int = 128,
    chunk_size: int = 32,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 2-pass atomic claim + triple extraction with Prompt 6 fallback and resume."""
    done_pids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    out_p = Path(out_path) if out_path else None
    if out_p and out_p.exists():
        with open(out_p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                done_pids.add(str(row["pid"]))
                existing_rows.append(row)

    todo = [(pid, txt) for pid, txt in passages if pid not in done_pids]
    stats = {
        "total_unique_passages": len(passages),
        "resumed_passages": len(done_pids),
        "processed_passages": 0,
        "pass1_claims": 0,
        "pass2_claims": 0,
        "fallback_attempted": 0,
        "fallback_recovered": 0,
        "fallback_dropped": 0,
        "total_claims_written": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
    }

    new_rows: list[dict[str, Any]] = []
    for start in range(0, len(todo), max(1, chunk_size)):
        batch = todo[start : start + chunk_size]

        # Pass 1: Prompt 1 (claims + inline triples)
        reqs1 = [
            Request(
                prompt=prompt_extract_pass1(txt),
                system=SYSTEM_EXTRACTOR,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                seed=seed,
            )
            for _, txt in batch
        ]
        gens1 = llm.generate(reqs1)
        for g in gens1:
            stats["prompt_tokens"] += g.prompt_tokens
            stats["output_tokens"] += g.output_tokens
            stats["seconds"] += g.seconds

        per_pid_complete: list[list[dict[str, str]]] = []
        per_pid_fallback: list[list[str]] = []
        for g in gens1:
            comp, fb = parse_inline_claims(g.text)
            stats["pass1_claims"] += len(comp) + len(fb)
            per_pid_complete.append(comp)
            per_pid_fallback.append(fb)

        # Pass 2: Prompt 2 (missing claims + inline triples)
        if two_pass:
            reqs2 = []
            idx2: list[int] = []
            for i, (_, txt) in enumerate(batch):
                existing_texts = [c["text"] for c in per_pid_complete[i]] + per_pid_fallback[i]
                if existing_texts:
                    reqs2.append(
                        Request(
                            prompt=prompt_extract_pass2(txt, existing_texts),
                            system=SYSTEM_EXTRACTOR,
                            max_new_tokens=max_new_tokens,
                            temperature=0.0,
                            seed=seed,
                        )
                    )
                    idx2.append(i)
            if reqs2:
                gens2 = llm.generate(reqs2)
                for g in gens2:
                    stats["prompt_tokens"] += g.prompt_tokens
                    stats["output_tokens"] += g.output_tokens
                    stats["seconds"] += g.seconds
                for i, g in zip(idx2, gens2):
                    comp2, fb2 = parse_inline_claims(g.text)
                    stats["pass2_claims"] += len(comp2) + len(fb2)
                    per_pid_complete[i].extend(comp2)
                    per_pid_fallback[i].extend(fb2)

        # Fallback: Prompt 6 only for claims whose inline triple failed
        if triple_fallback:
            fb_reqs: list[Request] = []
            fb_map: list[tuple[int, str]] = []
            for i, fb_list in enumerate(per_pid_fallback):
                for claim_txt in fb_list:
                    fb_reqs.append(
                        Request(
                            prompt=prompt_triple_fallback(claim_txt),
                            system=SYSTEM_EXTRACTOR,
                            max_new_tokens=fallback_max_new_tokens,
                            temperature=0.0,
                            seed=seed,
                        )
                    )
                    fb_map.append((i, claim_txt))
            if fb_reqs:
                stats["fallback_attempted"] += len(fb_reqs)
                fb_gens = llm.generate(fb_reqs)
                for g in fb_gens:
                    stats["prompt_tokens"] += g.prompt_tokens
                    stats["output_tokens"] += g.output_tokens
                    stats["seconds"] += g.seconds
                for (i, claim_txt), g in zip(fb_map, fb_gens):
                    parsed = parse_triple_fallback(g.text)
                    if parsed:
                        subj, pred, obj = parsed
                        per_pid_complete[i].append({"text": claim_txt, "subj": subj, "pred": pred, "obj": obj})
                        stats["fallback_recovered"] += 1
                    else:
                        stats["fallback_dropped"] += 1

        # Build final deduplicated records and flush chunk to disk
        chunk_rows: list[dict[str, Any]] = []
        for i, (pid, _) in enumerate(batch):
            deduped = _dedup_claims(per_pid_complete[i])
            claims = [
                ClaimTriple(
                    cid=f"{pid}_c{j}",
                    text=c["text"],
                    subj=c["subj"],
                    pred=c["pred"],
                    obj=c["obj"],
                ).to_dict()
                for j, c in enumerate(deduped, 1)
            ]
            row = {"pid": pid, "claims": claims}
            chunk_rows.append(row)
            stats["processed_passages"] += 1
            stats["total_claims_written"] += len(claims)

        new_rows.extend(chunk_rows)
        if out_p:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "a", encoding="utf-8", newline="\n") as f:
                for row in chunk_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats["seconds"] = round(stats["seconds"], 2)
    attempted = stats["pass1_claims"] + stats["pass2_claims"]
    stats["malformed_rate"] = round(stats["fallback_attempted"] / max(1, attempted), 4)
    stats["claims_per_passage"] = round(
        stats["total_claims_written"] / max(1, stats["processed_passages"]), 2
    )
    return existing_rows + new_rows, stats


def parse_yes_no(text: str) -> bool | None:
    m = _YES_NO_RE.search(text or "")
    if not m:
        return None
    return m.group(1).lower() == "yes"


def split_summary_statements(summary: str, max_statements: int = 12) -> list[str]:
    """Split a generated summary into non-trivial sentences/bullets for claim-level judging."""
    parts = re.split(r"(?:\n+|(?<=[.!?])\s+)", summary.strip())
    stmts = [re.sub(r"^[-*•\d.)\s]+", "", p).strip() for p in parts]
    stmts = [s for s in stmts if len(s) >= 20]
    return stmts[:max_statements]


def judge_summaries(
    *,
    questions: dict[str, dict[str, Any]],
    passages_by_qid: dict[str, list[dict[str, Any]]],
    contexts_by_qid: dict[str, str],
    llm: CachedLLM,
    n_eval: int = 100,
    human_check_n: int = 50,
    human_csv_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Faithfulness, Relevancy, and Source Diversity (Prompt 12–14, Qwen3-14B-AWQ)."""
    qids = sorted(set(questions) & set(passages_by_qid) & set(contexts_by_qid))
    rng = random.Random(seed)
    if len(qids) > n_eval:
        qids = rng.sample(qids, n_eval)

    sd_reqs: list[Request] = []
    sd_meta: list[tuple[str, str]] = []
    faith_reqs: list[Request] = []
    faith_meta: list[tuple[str, str]] = []
    rel_reqs: list[Request] = []
    rel_meta: list[tuple[str, str]] = []

    for qid in qids:
        q_text = questions[qid]["question"]
        summary = contexts_by_qid[qid]
        docs = passages_by_qid[qid]
        joined_docs = "\n\n".join(f"[{i}] {d['text']}" for i, d in enumerate(docs, 1))
        for d in docs:
            sd_reqs.append(
                Request(prompt_source_diversity(d["text"], summary), SYSTEM_JUDGE, max_new_tokens=64, temperature=0.0, seed=seed)
            )
            sd_meta.append((qid, str(d["pid"])))
        for stmt in split_summary_statements(summary):
            faith_reqs.append(
                Request(prompt_faithfulness(joined_docs, stmt), SYSTEM_JUDGE, max_new_tokens=64, temperature=0.0, seed=seed)
            )
            faith_meta.append((qid, stmt))
            rel_reqs.append(
                Request(prompt_relevancy(q_text, stmt), SYSTEM_JUDGE, max_new_tokens=64, temperature=0.0, seed=seed)
            )
            rel_meta.append((qid, stmt))

    sd_gens = llm.generate(sd_reqs)
    faith_gens = llm.generate(faith_reqs)
    rel_gens = llm.generate(rel_reqs)

    def _rate(gens: Sequence[Any]) -> tuple[float, int, int]:
        parsed = [parse_yes_no(g.text) for g in gens]
        valid = [v for v in parsed if v is not None]
        return (round(sum(valid) / len(valid), 4) if valid else 0.0), len(valid), len(parsed) - len(valid)

    sd_score, sd_valid, sd_unparsed = _rate(sd_gens)
    faith_score, faith_valid, faith_unparsed = _rate(faith_gens)
    rel_score, rel_valid, rel_unparsed = _rate(rel_gens)

    if human_csv_path and faith_meta:
        audit_rows = [
            {
                "metric": "faithfulness",
                "qid": qid,
                "statement": stmt,
                "judge_yes": parse_yes_no(g.text),
                "judge_raw": g.text,
                "human_yes": "",
            }
            for (qid, stmt), g in zip(faith_meta, faith_gens)
        ] + [
            {
                "metric": "relevancy",
                "qid": qid,
                "statement": stmt,
                "judge_yes": parse_yes_no(g.text),
                "judge_raw": g.text,
                "human_yes": "",
            }
            for (qid, stmt), g in zip(rel_meta, rel_gens)
        ]
        sample = rng.sample(audit_rows, min(human_check_n, len(audit_rows)))
        hp = Path(human_csv_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        with open(hp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["metric", "qid", "statement", "judge_yes", "judge_raw", "human_yes"])
            w.writeheader()
            w.writerows(sample)

    return {
        "n_questions": len(qids),
        "judge_model": llm.backend.model_id,
        "source_diversity": {"score": sd_score, "valid": sd_valid, "unparsed": sd_unparsed},
        "faithfulness": {"score": faith_score, "valid": faith_valid, "unparsed": faith_unparsed},
        "relevancy": {"score": rel_score, "valid": rel_valid, "unparsed": rel_unparsed},
    }


def _load_jsonl_map(path: Path, key: str = "id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[str(row[key])] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract claims+triples or judge summaries (CLAIMS).")
    ap.add_argument("--config", default="configs/claims.yaml")
    ap.add_argument("--backend", choices=["vllm", "ollama"], default=None)
    ap.add_argument("--passages", type=Path, nargs="+", required=True, help="passages_<split>.jsonl file(s)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/claims.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("results/cache/extraction.jsonl"))
    ap.add_argument("--stats-out", type=Path, default=Path("results/extraction_stats.json"))
    ap.add_argument("--shard", default=None, help="Optional shard 'idx/total', e.g. 0/2")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of unique passages")
    ap.add_argument("--no-second-pass", action="store_true", help="Disable Prompt 2 missing-claims pass")
    ap.add_argument("--judge-summaries", action="store_true", help="Run Prompt 12–14 summary judge instead of extraction")
    ap.add_argument("--contexts", type=Path, default=None, help="contexts_<sys>_<split>.jsonl for --judge-summaries")
    ap.add_argument("--questions", type=Path, default=None, help="questions_<split>.jsonl for --judge-summaries")
    ap.add_argument("--human-csv", type=Path, default=Path("results/judge_human_audit.csv"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.judge_summaries:
        if not (args.contexts and args.questions):
            raise SystemExit("--judge-summaries requires --contexts and --questions")
        llm = build_llm(cfg, model_role="judge", backend_override=args.backend, cache_path=args.cache)
        q_map = _load_jsonl_map(args.questions)
        p_map = {qid: row["passages"] for qid, row in _load_jsonl_map(args.passages[0]).items()}
        c_map = {qid: row["context"] for qid, row in _load_jsonl_map(args.contexts).items()}
        ev = cfg.get("evaluation", {})
        report = judge_summaries(
            questions=q_map,
            passages_by_qid=p_map,
            contexts_by_qid=c_map,
            llm=llm,
            n_eval=int(ev.get("judge_val_n", 100)),
            human_check_n=int(ev.get("judge_human_check_n", 50)),
            human_csv_path=args.human_csv,
            seed=int(cfg.get("seed", 42)),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    ext_cfg = cfg.get("extraction", {})
    llm = build_llm(cfg, model_role="main", backend_override=args.backend, cache_path=args.cache)
    passages = load_unique_passages(args.passages)
    passages = slice_shard(passages, args.shard)
    if args.limit is not None:
        passages = passages[: args.limit]

    _, stats = extract_claims_for_passages(
        passages,
        llm,
        out_path=args.out,
        two_pass=bool(ext_cfg.get("two_pass", True)) and not args.no_second_pass,
        triple_fallback=bool(ext_cfg.get("triple_fallback", True)),
        max_new_tokens=int(ext_cfg.get("max_new_tokens", 1024)),
        fallback_max_new_tokens=int(ext_cfg.get("fallback_max_new_tokens", 128)),
        seed=int(cfg.get("seed", 42)),
    )
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
