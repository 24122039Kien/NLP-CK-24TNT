"""One manual review across all test sets. Keep the sheets with question text out of git."""

from __future__ import annotations

import argparse
import csv
from collections import Counter

from . import io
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
    parser.add_argument("step", choices=["sample", "errors", "translation"])
    parser.add_argument("--split", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--n-errors", type=int, choices=[40, 80], default=80)
    args = parser.parse_args()
    cfg = io.load_config()
    folder = io.PROCESSED / "errors"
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
        if len(rows) != cfg["translation"]["human_check"]:
            raise ValueError("Unexpected translation sample size")
        report = tally(rows, "meaning_error", {"0": "Meaning preserved", "1": "Meaning changed"})
    out = io.RESULTS / f"review_{args.step}.csv"
    write_csv(out, report)
    print(out, report)


if __name__ == "__main__":
    main()
