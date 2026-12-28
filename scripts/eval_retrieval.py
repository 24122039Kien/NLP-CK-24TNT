"""Precision@3 of the RAG retrieval, labelled by a machine and reviewed by a person (plan GĐ 3a).

    python scripts/eval_retrieval.py sample --split vm14k_eval --n 50
        -> data/processed/retrieval_label_<split>.csv, one row per retrieved passage, with the
           passage exactly as the RAG expert saw it. Existing labels of the same (id, rank, doc_id)
           are kept.
    python scripts/eval_retrieval.py machine --labels labels.json
        -> fills `relevant_machine` and `machine_reason` from a JSON list of
           {id, rank, relevant, reason}, and copies the label into `relevant` where it is empty.
    python scripts/eval_retrieval.py review --split vm14k_eval
        -> data/processed/retrieval_review_<split>.html: a page to review the labels question by
           question in a browser, offline; its "Xuất CSV" button downloads the reviewed sheet.
    python scripts/eval_retrieval.py score --split vm14k_eval [--reviewer NAME] [--sheet CSV]
        -> results/rag_stats.json["manual_<split>"]: the machine scores, and, with --reviewer,
           the scores of the reviewed column `relevant` and the number of labels the reviewer changed.
           --sheet takes the CSV downloaded from the review page and, once it passes the checks,
           copies it over data/processed/retrieval_label_<split>.csv.

Rubric: a passage is relevant (1) when it states a fact needed to choose or exclude an option of
the question, else 0. To review: use the review page, or open the CSV in Excel (wrap text), read
`machine_reason`, and correct `relevant` where you disagree; write why in `note`.

The CSV holds VM14K question text, so it stays in data/processed/ (not committed): the VM14K
licence is not confirmed (data/README.md). Only the scores are committed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from vicamec.data import MCQItem, read_jsonl
from vicamec.experts.rag import label_metrics, split_context, update_stats

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["id", "rank", "doc_id", "score", "question", "document", "relevant_machine", "machine_reason",
          "relevant", "note"]


def sheet_path(split: str) -> Path:
    return ROOT / f"data/processed/retrieval_label_{split}.csv"


def read_sheet(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: (r.get(k) or "") for k in FIELDS} for r in csv.DictReader(f)]


def write_sheet(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:      # BOM: Excel opens it as UTF-8
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def sample(split: str, n: int) -> None:
    items = [MCQItem.from_dict(d) for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")][:n]
    ctx = {d["id"]: d for d in read_jsonl(ROOT / f"data/processed/context_rag_{split}.jsonl")}
    path = sheet_path(split)
    old = {(r["id"], r["rank"], r["doc_id"]): r for r in read_sheet(path)} if path.exists() else {}
    rows = []
    for it in items:
        blocks = split_context(ctx[it.id]["context"])
        for rank, (hit, block) in enumerate(zip(ctx[it.id]["docs"], blocks), 1):
            prev = old.get((it.id, str(rank), hit["id"]), {})
            rows.append({"id": it.id, "rank": rank, "doc_id": hit["id"], "score": hit["score"],
                         "question": it.format_prompt() if rank == 1 else "", "document": block,
                         **{k: prev.get(k, "") for k in ("relevant_machine", "machine_reason", "relevant", "note")}})
    write_sheet(path, rows)
    kept = sum(1 for r in rows if r["relevant"] != "")
    print(f"{path}: {len(items)} questions, {len(rows)} passages, {kept} labels kept")


def machine(split: str, labels: Path) -> None:
    path = sheet_path(split)
    rows = read_sheet(path)
    given = {(str(d["id"]), str(d["rank"])): d for d in json.loads(labels.read_text(encoding="utf-8"))}
    for r in rows:
        d = given.get((r["id"], r["rank"]))
        if d is not None:
            r["relevant_machine"], r["machine_reason"] = str(int(d["relevant"])), d.get("reason", "")
            if r["relevant"] == "":
                r["relevant"] = r["relevant_machine"]
    write_sheet(path, rows)
    print(f"{path}: {sum(1 for r in rows if r['relevant_machine'] != '')} of {len(rows)} rows have a machine label")


def check_rows(split: str, rows: list[dict]) -> dict[str, list[dict]]:
    """Every labelled row is a question of the split and the passage retrieved for it at that rank."""
    split_ids = {d["id"] for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")}
    ctx = {d["id"]: d for d in read_jsonl(ROOT / f"data/processed/context_rag_{split}.jsonl")}
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        if r["id"] not in split_ids:
            raise SystemExit(f"{r['id']} is not in {split}")
        docs = ctx[r["id"]]["docs"]
        rank = int(r["rank"])
        if not 1 <= rank <= len(docs) or docs[rank - 1]["id"] != r["doc_id"]:
            raise SystemExit(f"{r['id']} rank {rank}: {r['doc_id']} is not the passage retrieved at that rank")
        by_q.setdefault(r["id"], []).append(r)
    for qid, rs in by_q.items():
        if sorted(int(r["rank"]) for r in rs) != list(range(1, len(ctx[qid]["docs"]) + 1)):
            raise SystemExit(f"{qid}: ranks {[r['rank'] for r in rs]} instead of one row per retrieved passage")
    return by_q


def labels_of(by_q: dict[str, list[dict]], column: str) -> dict[str, list[int]]:
    out = {}
    for qid, rs in by_q.items():
        vals = [r[column].strip() for r in sorted(rs, key=lambda r: int(r["rank"]))]
        if any(v not in ("0", "1") for v in vals):
            raise SystemExit(f"{qid}: `{column}` must be 0 or 1 on every row")
        out[qid] = [int(v) for v in vals]
    return out


def review(split: str) -> None:
    rows = read_sheet(sheet_path(split))
    gold = {d["id"]: d["answer"] for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")}
    data = {"split": split, "fields": FIELDS, "rows": rows, "gold": {r["id"]: gold[r["id"]] for r in rows}}
    page = (ROOT / "scripts/retrieval_review.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = ROOT / f"data/processed/retrieval_review_{split}.html"
    out.write_text(page.replace("__DATA__", payload), encoding="utf-8")
    print(f"{out}: {len({r['id'] for r in rows})} questions, {len(rows)} passages")


def score(split: str, reviewer: str | None, labelled_by: str | None, sheet: Path | None = None) -> None:
    if sheet is not None:
        rows = read_sheet(sheet)
        check_rows(split, rows)
        write_sheet(sheet_path(split), rows)
    by_q = check_rows(split, read_sheet(sheet_path(split)))
    stats_path = ROOT / "results/rag_stats.json"
    stats: dict = {"questions": len(by_q), "ids_checked": True}
    if any(r["relevant_machine"] for rs in by_q.values() for r in rs):
        stats["machine"] = label_metrics(labels_of(by_q, "relevant_machine"))
        if labelled_by is None and stats_path.exists():     # keep the earlier note on who labelled
            old = json.loads(stats_path.read_text(encoding="utf-8")).get(f"manual_{split}") or {}
            labelled_by = (old.get("machine") or {}).get("labelled_by")
        if labelled_by:
            stats["machine"]["labelled_by"] = labelled_by
    stats["reviewed"] = None
    if reviewer:
        reviewed = labels_of(by_q, "relevant")
        changed = [(qid, r["rank"]) for qid, rs in by_q.items() for r in rs
                   if r["relevant_machine"] and r["relevant"].strip() != r["relevant_machine"].strip()]
        stats["reviewed"] = {**label_metrics(reviewed), "reviewer": reviewer, "labels_changed": len(changed),
                             "questions_changed": len({q for q, _ in changed})}
    update_stats(stats_path, f"manual_{split}", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["sample", "machine", "review", "score"])
    ap.add_argument("--split", default="vm14k_eval")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--labels", type=Path, help="machine: JSON list of {id, rank, relevant, reason}")
    ap.add_argument("--reviewer", help="score: name of the person who reviewed every row of `relevant`")
    ap.add_argument("--labelled-by", help="score: who or what made the machine labels")
    ap.add_argument("--sheet", type=Path, help="score: reviewed CSV to check and copy over the label sheet")
    a = ap.parse_args()
    if a.action == "sample":
        sample(a.split, a.n)
    elif a.action == "machine":
        if a.labels is None:
            raise SystemExit("machine needs --labels")
        machine(a.split, a.labels)
    elif a.action == "review":
        review(a.split)
    else:
        score(a.split, a.reviewer, a.labelled_by, a.sheet)


if __name__ == "__main__":
    main()
