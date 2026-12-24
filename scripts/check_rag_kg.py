"""Hand-off checks for the RAG and KG experts (PHAN_CONG.md: "đối chiếu ID và ngữ cảnh").

    python scripts/check_rag_kg.py [--baseline 29dba0b] [--setup local-q4] [--no-corpus]

For vm14k_eval and cmexam_eval:
  * the evaluation file follows data/splits/<split>.txt (and, with --baseline, the split list of
    that commit), in the same order;
  * context_rag_<split>.jsonl and context_kg_<split>.jsonl have exactly one non-empty row per ID,
    in split order; their sha256 lets a receiver check the files they got or rebuilt;
  * the B3 and KG-only predictions under results/<setup>/<split>/ cover the same IDs and are
    newer than the context files they read (when the predictions exist on this machine);
  * the final RAG corpus is checked again with the team rule of data/leakage.py: an evaluation
    question is flagged when half of its 8-grams occur anywhere in the corpus (word 8-grams for
    Vietnamese; character 8-grams for Chinese, which leakage.tokens does not split into
    characters when the text has punctuation). For each flag: how many documents share an
    8-gram and the largest number of the question's options found in one of them. A copied exam
    item lists its options; a shared phrase ("... được chỉ định trong các trường hợp sau:") does not.

Writes results/rag_kg_checks.json and exits with an error if an ID check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from vicamec.data import MCQItem, read_jsonl
from vicamec.data.leakage import find_leaks, ngrams, normalize, tokens
from vicamec.experts.kg import NO_ENTITY
from vicamec.experts.rag import doc_text, update_stats

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"vm14k_eval": "vi", "cmexam_eval": "zh"}


def split_ids(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_ids(name: str, ids: list[str], ref: list[str]) -> dict:
    return {"rows": len(ids), "unique": len(set(ids)), "same_order": ids == ref,
            "missing": len(set(ref) - set(ids)), "extra": len(set(ids) - set(ref))}


def check_split(split: str, baseline: str | None, setup: str) -> tuple[dict, list[str]]:
    errors = []
    ref = split_ids((ROOT / f"data/splits/{split}.txt").read_text(encoding="utf-8"))
    out: dict = {"ids": len(ref)}
    if baseline:
        base = split_ids(subprocess.run(["git", "show", f"{baseline}:data/splits/{split}.txt"], cwd=ROOT,
                                        capture_output=True, text=True, check=True, encoding="utf-8").stdout)
        out[f"same_as_{baseline}"] = base == ref
        if base != ref:
            errors.append(f"{split}: data/splits differs from {baseline}")
    items = [d["id"] for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")]
    out["eval_file_same_order"] = items == ref
    if items != ref:
        errors.append(f"{split}: data/processed/{split}.jsonl does not follow data/splits")
    for kind in ("rag", "kg"):
        path = ROOT / f"data/processed/context_{kind}_{split}.jsonl"
        rows = list(read_jsonl(path))
        res = check_ids(kind, [r["id"] for r in rows], ref)
        res["empty_context"] = sum(1 for r in rows if not str(r.get("context", "")).strip())
        res["mean_chars"] = round(sum(len(r["context"]) for r in rows) / len(rows), 1)
        if kind == "kg":
            res["no_entity_rows"] = sum(1 for r in rows if r["context"] == NO_ENTITY[SPLITS[split]])
        res["sha256"] = sha256(path)
        if not (res["same_order"] and res["rows"] == res["unique"] == len(ref) and not res["empty_context"]):
            errors.append(f"{split}: {path.name} is not one non-empty row per ID in split order")
        for run in ("b3_rag" if kind == "rag" else "kg_only",):
            pred = ROOT / f"results/{setup}/{split}/{run}/predictions.jsonl"
            if pred.exists():
                pids = [r["id"] for r in read_jsonl(pred)]
                res[run] = {"same_ids": sorted(pids) == sorted(ref), "duplicates": len(pids) - len(set(pids)),
                            "context_unchanged_since_run": path.stat().st_mtime <= pred.stat().st_mtime}
                if not res[run]["same_ids"] or res[run]["duplicates"]:
                    errors.append(f"{split}: {run} predictions do not cover the split IDs once each")
        out[f"context_{kind}"] = res
    return out, errors


def char_grams(text: str, n: int = 8) -> set[str]:
    s = normalize(text).replace(" ", "")
    return {s[i : i + n] for i in range(len(s) - n + 1)} if len(s) >= n else ({s} if s else set())


def corpus_recheck(split: str) -> dict:
    lang = SPLITS[split]
    docs = [doc_text(d) for d in read_jsonl(ROOT / f"data/indexes/docs_{lang}.jsonl")]
    items = {d["id"]: MCQItem.from_dict(d) for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")}
    if lang == "vi":
        flagged = {k: round(v["ngram_ratio"], 3) for k, v in
                   find_leaks({k: it.question for k, it in items.items()}, docs).items()}
        norms = [normalize(d) for d in docs]

        def shares(it, norm):
            return any(" ".join(g) in norm for g in ngrams(tokens(it.question)))
    else:
        pool, exact = set(), set()
        for d in docs:
            pool |= char_grams(d)
            exact.add(normalize(d))
        flagged = {}
        for k, it in items.items():
            g = char_grams(it.question)
            ratio = sum(x in pool for x in g) / len(g) if g else 0.0
            if ratio >= 0.5 or normalize(it.question) in exact:
                flagged[k] = round(ratio, 3)
        norms = [normalize(d).replace(" ", "") for d in docs]

        def shares(it, norm):
            return any(x in norm for x in char_grams(it.question))
    detail = {}
    for k, ratio in flagged.items():
        it = items[k]
        opts = [normalize(v).replace(" ", "") if lang == "zh" else normalize(v) for v in it.options.values()]
        opts = [o for o in opts if len(o) >= (2 if lang == "zh" else 4)]
        hits = [n for n in norms if shares(it, n)]
        most = max((sum(o in n for o in opts) for n in hits), default=0)
        detail[k] = {"ngram_ratio": ratio, "documents_sharing_an_8gram": len(hits), "max_options_in_one_document": most,
                     "verdict": "possible copied item" if most >= 2 else "shared phrase, kept"}
    return {"documents": len(docs), "flagged_questions": len(flagged), "flags": detail,
            "possible_copies": sum(1 for d in detail.values() if d["max_options_in_one_document"] >= 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", help="git commit whose data/splits must match, e.g. 29dba0b")
    ap.add_argument("--setup", default="local-q4", help="results/<setup>/ holding the B3 and KG-only runs")
    ap.add_argument("--no-corpus", action="store_true", help="skip the corpus re-check (needs data/indexes)")
    a = ap.parse_args()
    report, errors = {}, []
    for split in SPLITS:
        res, errs = check_split(split, a.baseline, a.setup)
        if not a.no_corpus:
            res["corpus_recheck"] = corpus_recheck(split)
        report[split] = res
        errors += errs
    path = ROOT / "results/rag_kg_checks.json"
    for split, res in report.items():
        update_stats(path, split, res)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if errors:
        raise SystemExit("FAILED:\n  " + "\n  ".join(errors))
    print("All ID checks passed.")


if __name__ == "__main__":
    main()
