"""Scores, paired comparisons and error sheets.

The unit of analysis is the question: its score is the share of the runs (option orders) answered
correctly. Confidence intervals and tests resample questions, not runs. The paper's standard errors
only cover the variation between option orders.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .io import PROCESSED, RESULTS, load_questions, read_shards

PAIRS = [("S1", "S0"), ("S4", "S0"), ("S4", "S1"), ("S4", "S2"), ("S4", "S3"),
         ("S0_en", "S0")]             # VM14K only: the effect of translating the question
NEGATED = re.compile(r"\b(NOT|EXCEPT|LEAST|FALSE|INCORRECT)\b|\b(except|incorrect|least likely|not (?:true|correct|expect|"
                     r"important|associated|a |an ))|\bngoại trừ\b|\bNGOẠI TRỪ\b|\bSAI\b|\bKHÔNG\b|không đúng|câu sai")


def question_scores(rows: Sequence[dict]) -> dict[str, float]:
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r["pred"] == r["answer"])
    return {i: float(np.mean(v)) for i, v in by_id.items()}


def bootstrap(values: Sequence[float], n: int = 10_000, seed: int = 0) -> np.ndarray:
    v, rng = np.asarray(values, dtype=float), np.random.default_rng(seed)
    return np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])


def interval(values: Sequence[float]) -> tuple[float, float]:
    low, high = np.percentile(bootstrap(values), [2.5, 97.5])
    return float(low), float(high)


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    """a - b on the same questions: difference, 95% interval, two-sided p from sign flips."""
    if set(a) != set(b):
        raise ValueError(f"the systems answered different questions ({len(set(a) ^ set(b))} not shared)")
    d = np.array([a[i] - b[i] for i in sorted(a)])
    low, high = interval(d)
    rng, extreme, n = np.random.default_rng(0), 0, 10_000
    for _ in range(n):
        extreme += abs((d * rng.choice((-1, 1), len(d))).mean()) >= abs(d.mean()) - 1e-12
    return {"diff": float(d.mean()), "low": low, "high": high, "p": (extreme + 1) / (n + 1)}


def holm(p: Sequence[float]) -> list[float]:
    order, out, worst = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def macro_f1(rows: Sequence[dict]) -> float:
    """Mean over runs of the macro-F1 over the gold labels. Unreadable replies count as misses."""
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["run"]].append((r["answer"], r["pred"]))
    scores = []
    for pairs in by_run.values():
        f1 = []
        for label in {gold for gold, _ in pairs}:
            tp = sum(g == p == label for g, p in pairs)
            wrong = sum((g == label) != (p == label) for g, p in pairs)
            f1.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
        scores.append(np.mean(f1))
    return float(np.mean(scores))


def load_predictions(split: str) -> dict[str, list[dict]]:
    """System -> rows. Every question must have the same runs. A question answered twice (a run that
    was interrupted and continued) counts once."""
    folder = RESULTS / split
    out = {}
    for path in sorted(p for p in folder.iterdir() if p.is_dir()) if folder.exists() else []:
        rows = list({(r["id"], r["run"]): r for r in read_shards(path, "predictions")}.values())
        if not rows:
            continue
        if len(rows) != len({r["run"] for r in rows}) * len({r["id"] for r in rows}):
            raise ValueError(f"{split}/{path.name}: some questions miss some runs. Run the answer step again.")
        out[path.name] = rows
    return out


def evaluate(split: str, questions: Sequence[dict], predictions: dict[str, list[dict]],
             contexts: dict[str, dict[str, dict]] | None = None) -> dict:
    """All numbers of one split."""
    ids = {q["id"] for q in questions}
    scores = {s: question_scores(rows) for s, rows in predictions.items()}
    for s, v in scores.items():
        if set(v) != ids:
            raise ValueError(f"{split}/{s}: {len(ids - set(v))} questions missing, {len(set(v) - ids)} unknown")
    groups = {"subject": {q["id"]: q.get("subject") or "?" for q in questions},
              "negated": {q["id"]: "negated" if NEGATED.search(q["question"]) else "other" for q in questions}}
    if any(q.get("difficulty") for q in questions):
        groups["difficulty"] = {q["id"]: q.get("difficulty") or "?" for q in questions}
    gold = Counter(q["answer"] for q in questions)
    report = {"split": split, "n": len(ids), "majority_label": max(gold.values()) / len(ids), "systems": {}, "pairs": {}}
    for s, v in scores.items():
        low, high = interval([v[i] for i in sorted(v)])
        by_run = defaultdict(list)
        for r in predictions[s]:
            by_run[r["run"]].append(r["pred"] == r["answer"])
        row = {"accuracy": float(np.mean(list(v.values()))), "low": low, "high": high,
               "sd_runs": float(np.std([np.mean(x) for x in by_run.values()], ddof=1)) if len(by_run) > 1 else 0.0,
               "macro_f1": macro_f1(predictions[s]),
               "unreadable": float(np.mean([r["pred"] is None for r in predictions[s]])), "groups": {}}
        for name, member in groups.items():
            parts = defaultdict(list)
            for i, x in v.items():
                parts[member[i]].append(x)
            row["groups"][name] = {g: [float(np.mean(x)), len(x)] for g, x in sorted(parts.items())}
        ctx = (contexts or {}).get(s)
        if ctx:
            row["context_tokens"] = float(np.mean([c["n_tokens"] for c in ctx.values()]))
            row["empty_contexts"] = float(np.mean([not c["context"] for c in ctx.values()]))
        report["systems"][s] = row
    pairs = [(a, b) for a, b in PAIRS if a in scores and b in scores]
    tests = {f"{a}-{b}": compare(scores[a], scores[b]) for a, b in pairs}
    for test, p in zip(tests.values(), holm([t["p"] for t in tests.values()])):
        test["p_holm"] = p
    report["pairs"] = tests
    return report


def latex_table(reports: Sequence[dict], names: dict[str, str]) -> str:
    """Accuracy (%) with 95% intervals: one row per system, one column per split; best value in bold."""
    systems = [s for s in names if any(s in r["systems"] for r in reports)]
    lines = [r"\begin{tabular}{l" + "c" * len(reports) + "}", r"\toprule",
             " & ".join(["System"] + [r["split"].replace("_", r"\_") for r in reports]) + r" \\",
             " & ".join(["$n$"] + [str(r["n"]) for r in reports]) + r" \\", r"\midrule"]
    best = {r["split"]: max(x["accuracy"] for x in r["systems"].values()) for r in reports}
    for s in systems:
        cells = [names[s]]
        for r in reports:
            x = r["systems"].get(s)
            if x is None:
                cells.append("--")
                continue
            value = f"{100 * x['accuracy']:.1f}"
            value = rf"\textbf{{{value}}}" if round(x["accuracy"], 3) == round(best[r["split"]], 3) else value
            cells.append(rf"{value} {{\scriptsize [{100 * x['low']:.1f}, {100 * x['high']:.1f}]}}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def error_sheet(questions: Sequence[dict], scores: dict[str, dict[str, float]], contexts: dict[str, dict],
                people: Sequence[str], n_errors: int = 80, n_flips: int = 20, seed: int = 42) -> list[dict]:
    """Questions to read by hand: random S4 errors shared out between the people, and random questions
    that only S4 or only S1 gets right. "Right" means more than half of the runs."""
    q = {x["id"]: x for x in questions}
    right = {s: {i: v > 0.5 for i, v in scores[s].items()} for s in ("S1", "S4")}
    pick = lambda ids, n: random.Random(seed).sample(sorted(ids), min(n, len(ids)))
    wrong = pick([i for i in q if not right["S4"][i]], n_errors)
    only_s4 = pick([i for i in q if right["S4"][i] and not right["S1"][i]], n_flips)
    only_s1 = pick([i for i in q if right["S1"][i] and not right["S4"][i]], n_flips)
    rows = []
    for kind, ids in (("S4 wrong", wrong), ("only S4 right", only_s4), ("only S1 right", only_s1)):
        for k, i in enumerate(ids):
            rows.append({"set": kind, "reader": people[k % len(people)], "id": i, "question": q[i]["question"],
                         "options": " | ".join(f"{a}. {t}" for a, t in q[i]["options"].items()), "answer": q[i]["answer"],
                         **{f"acc_{s}": round(scores[s][i], 2) for s in sorted(scores)},
                         "negated": bool(NEGATED.search(q[i]["question"])),
                         "context_S4": contexts.get(i, {}).get("context", ""), "cause": "", "note": ""})
    return rows


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:      # utf-8-sig: opens correctly in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def load_contexts(split: str, system: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_shards(PROCESSED / "contexts" / split, system)}


def load_split(split: str) -> tuple[list[dict], dict[str, list[dict]], dict[str, dict[str, dict]]]:
    predictions = load_predictions(split)
    return load_questions(split), predictions, {s: load_contexts(split, s) for s in predictions}
