"""Manual precision@3 of the RAG retrieval (plan GĐ 3a).

    python scripts/eval_retrieval.py sample --split vm14k_eval --n 50
        -> data/processed/retrieval_label_<split>.csv, three rows per question (one per document).
           Open it in Excel or Google Sheets and put 1 in `relevant` when the document helps to
           answer the question (states a fact needed to choose or exclude an option), else 0.
    python scripts/eval_retrieval.py score --split vm14k_eval
        -> precision@3 and hit@3 in results/rag_stats.json

The CSV holds VM14K question text, so it stays in data/processed/ (not committed): the
VM14K licence is not confirmed (data/README.md). Only the scores are committed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vicamec.data import MCQItem, read_jsonl
from vicamec.experts.rag import update_stats

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["id", "rank", "doc_id", "score", "question", "document", "relevant"]


def sample(split: str, n: int) -> None:
    items = [MCQItem.from_dict(d) for d in read_jsonl(ROOT / f"data/processed/{split}.jsonl")][:n]
    ctx = {d["id"]: d for d in read_jsonl(ROOT / f"data/processed/context_rag_{split}.jsonl")}
    lang = items[0].lang
    docs = {d["id"]: d for d in read_jsonl(ROOT / f"data/indexes/docs_{lang}.jsonl")}
    out = ROOT / f"data/processed/retrieval_label_{split}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:      # BOM: Excel opens it as UTF-8
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for it in items:
            for rank, hit in enumerate(ctx[it.id]["docs"], 1):
                d = docs[hit["id"]]
                text = (f"{d['title']}\n" if d.get("title") else "") + d["text"]
                w.writerow({"id": it.id, "rank": rank, "doc_id": d["id"], "score": hit["score"],
                            "question": it.format_prompt() if rank == 1 else "", "document": text[:1200],
                            "relevant": ""})
    print(f"{out}: {len(items)} questions; fill the `relevant` column with 1 or 0, then run `score`")


def score(split: str) -> None:
    path = ROOT / f"data/processed/retrieval_label_{split}.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if bad := [r for r in rows if r["relevant"].strip() not in ("0", "1")]:
        raise SystemExit(f"{len(bad)} rows without a 0/1 label, e.g. {bad[0]['id']} rank {bad[0]['rank']}")
    by_q: dict[str, list[int]] = {}
    for r in rows:
        by_q.setdefault(r["id"], []).append(int(r["relevant"]))
    k = max(len(v) for v in by_q.values())
    stats = {"questions": len(by_q), "k": k,
             f"precision@{k}": round(sum(sum(v) / k for v in by_q.values()) / len(by_q), 4),
             f"hit@{k}": round(sum(any(v) for v in by_q.values()) / len(by_q), 4),
             "precision@1": round(sum(v[0] for v in by_q.values()) / len(by_q), 4)}
    update_stats(ROOT / "results/rag_stats.json", f"manual_{split}", stats)
    print(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["sample", "score"])
    ap.add_argument("--split", default="vm14k_eval")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    sample(a.split, a.n) if a.action == "sample" else score(a.split)


if __name__ == "__main__":
    main()
