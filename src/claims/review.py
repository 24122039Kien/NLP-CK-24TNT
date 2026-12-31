"""One manual review across all test sets. Keep the sheets with question text out of git."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter

from . import io, translation
from .evaluate import error_sheet, load_contexts, load_predictions, question_scores, write_csv
from .run import PEOPLE

CAUSES = {
    "1": "Retrieval lacks evidence",
    "2": "Incorrect claim or triple",
    "3": "Disconnected graph",
    "4": "Missing or invented summary detail",
    "5": "Wrong reasoning despite evidence",
    "6": "Problem with question or key",
}
TESTS = ("mmlu_test", "pubmedqa", "medqa", "vm14k")


def frozen_vm14k():
    path = io.PROCESSED / "questions_vm14k.jsonl"
    lock = io.ROOT / "data" / "splits" / "checksums.txt"
    if f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" not in lock.read_text().splitlines():
        raise ValueError("VM14K questions differ from the frozen export")
    return io.load_questions("vm14k")


def audit(questions):
    """Count affected questions, once per check. No filtering or changes to model inputs."""
    ids = {q["id"] for q in questions}
    if not ids or len(ids) != len(questions):
        raise ValueError("Expected unique question IDs")
    for stem in (translation.STEM, "queries_vm14k"):
        rows = io.read_shards(io.PROCESSED, stem)
        if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
            raise ValueError(f"{stem}: missing, duplicate or unknown ID")
        if stem == "queries_vm14k":
            for r in rows:
                if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("rewrite", "hyde")):
                    raise ValueError(f"{r['id']}: missing rewrite or HyDE")
    counts = Counter()
    for q, t in zip(questions, translation.english(questions), strict=True):
        vi = q["options"].values()
        en = [" ".join(v.casefold().split()) for v in t["options"].values()]
        counts.update({
            "source_starred_option": any(v.strip().startswith("*") for v in vi),
            "source_dots_only_option": any(re.fullmatch(r"[.…\s]+", v) for v in vi),
            "duplicate_english_options": len(set(en)) < len(en),
            "han_in_english": any(re.search(r"[\u3400-\u9fff]", v) for v in [t["question"], *en]),
            "unchanged_stem": q["question"] == t["question"],
        })
    return {"questions": len(ids), "translations": len(ids), "queries": len(ids), "flags": dict(counts)}


def check_sample(rows, expected):
    """Allow sorting and Excel line endings, but never a substituted question or edited translation."""
    by_id = {r["id"]: r for r in expected}
    if len(rows) != len(expected) or {r["id"] for r in rows} != set(by_id):
        raise ValueError("Unexpected translation sample IDs")
    for r in rows:
        for k in ("difficulty", "vi", "options_vi", "en", "options_en"):
            if r[k].replace("\r\n", "\n") != by_id[r["id"]][k].replace("\r\n", "\n"):
                raise ValueError(f"{r['id']}: changed {k} in translation sample")


def pooled(splits, seed, runs, n_errors):
    """Pool by ID before sampling so 80 errors means 80 in total, not 80 per benchmark."""
    questions, source, contexts, scores = [], {}, {}, {}
    for split in splits:
        qs = io.load_questions(split)
        ids = {q["id"] for q in qs}
        if not ids or len(ids) != len(qs) or ids.intersection(source):
            raise ValueError(f"{split}: empty split or duplicate ID")
        questions.extend(qs)
        source.update(dict.fromkeys(ids, split))
        gold = {q["id"]: q["answer"] for q in qs}
        predictions = load_predictions(split)
        for s in ("S1", "S4"):
            rows = predictions.get(s, [])
            ctx = load_contexts(split, s)
            if (set(ctx) != ids or {r["id"] for r in rows} != ids or {r["run"] for r in rows} != set(range(runs))
                    or any(r["answer"] != gold[r["id"]] for r in rows)):
                raise ValueError(f"{split}/{s}: missing or inconsistent predictions, labels or contexts")
            scores.setdefault(s, {}).update(question_scores(rows))
            contexts.setdefault(s, {}).update(ctx)
    rows = error_sheet(questions, scores, contexts["S4"], PEOPLE, n_errors=n_errors, seed=seed)
    for row in rows:
        i = row["id"]
        row.update(split=source[i], context_S1=contexts["S1"][i]["context"])
    return rows


def tally(rows, field, labels):
    """Reject incomplete or repeated annotations instead of silently changing the denominator."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty review or duplicate question IDs")
    counts = Counter(r[field].strip() for r in rows)
    if set(counts) - labels.keys():
        raise ValueError(f"Missing or invalid {field}. Expected one of {list(labels)} per question.")
    return [{"code": code, "label": label, "count": counts[code], "n": len(rows),
             "share": round(counts[code] / len(rows), 5)} for code, label in labels.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["sample", "errors", "translation", "audit"])
    parser.add_argument("--split", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--n-errors", type=int, choices=[40, 80], default=80)
    args = parser.parse_args()
    cfg = io.load_config()
    folder = io.PROCESSED / "errors"
    if args.step == "audit":
        report = audit(frozen_vm14k())
        out = io.RESULTS / "vm14k_audit.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(out, report)
        return
    path = folder / "pooled.csv"
    if args.step == "sample":
        if path.exists():
            raise SystemExit(f"{path} exists. Keep manual labels safe and move it before resampling.")
        rows = pooled(args.split, cfg["seed"], cfg["answer"]["runs"], args.n_errors)
        write_csv(path, rows)
        print(path, Counter(r["set"] for r in rows))
        return
    if args.step == "translation":
        path = folder / "vm14k_translation.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.step == "errors":
        # S1-only wins can also be in the random error sample. Never count the contrast set here.
        selected = [r for r in rows if r["set"] == "S4 wrong"]
        expected = pooled(args.split, cfg["seed"], cfg["answer"]["runs"], args.n_errors)
        if {r["id"] for r in selected} != {r["id"] for r in expected if r["set"] == "S4 wrong"}:
            raise ValueError("Error sample changed. Check --split, --n-errors and the sheet.")
        report = tally(selected, "cause", CAUSES)
    else:
        expected = translation.review_rows(frozen_vm14k(), cfg["seed"], cfg["translation"]["human_check"])
        check_sample(rows, expected)
        report = tally(rows, "meaning_error", {"0": "Meaning preserved", "1": "Meaning changed"})
    out = io.RESULTS / f"review_{args.step}.csv"
    write_csv(out, report)
    print(out, report)


if __name__ == "__main__":
    main()
