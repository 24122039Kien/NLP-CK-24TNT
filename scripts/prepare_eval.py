"""Download VM14K + CMExam-test and write the fixed evaluation splits.

    python scripts/prepare_eval.py

Writes  data/processed/{vm14k_eval,vm14k_pool,cmexam_eval}.jsonl   (git-ignored)
        data/splits/{vm14k_eval,cmexam_eval}.txt                   (committed ids)
        results/data_stats.json                                    (committed)
If the id lists already exist they are reused, so everybody evaluates on the same
questions; pass --resample to draw them again.

SFT and RAG corpora are handled in scripts/download_data.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

from vicamec.data import read_jsonl, write_jsonl
from vicamec.data.prepare import clean_cmexam, clean_vm14k, holdout_pool, stratified_sample

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets"
FILES = {
    "vm14k/shuffled0.jsonl": f"{HF}/AnonymouseV/VM14K/resolve/main/tests/data-processed-shuffled0.jsonl",
    "cmexam/test.json": f"{HF}/fzkuji/CMExam/resolve/main/test.json",
}


def fetch(rel: str) -> Path:
    path = ROOT / "data/raw" / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(FILES[rel], tmp)
        tmp.replace(path)
    return path


def read_any(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]


def choose(clean, name: str, n: int, seed: int, resample: bool):
    ids_file = ROOT / f"data/splits/{name}.txt"
    if ids_file.exists() and not resample:
        ids = ids_file.read_text(encoding="utf-8").split()
        by_id = {it.id: it for it in clean}
        return [by_id[i] for i in ids]
    chosen = stratified_sample(clean, n, seed)
    ids_file.write_text("\n".join(it.id for it in chosen) + "\n", encoding="utf-8", newline="\n")
    return chosen


def describe(items) -> dict:
    return {
        "n": len(items),
        "difficulty": dict(Counter(str(i.difficulty) for i in items).most_common()),
        "n_options": dict(sorted(Counter(len(i.options) for i in items).items())),
        "answer": dict(sorted(Counter(i.answer for i in items).items())),
        "n_specialties": len({i.specialty for i in items}),
        "top_specialties": dict(Counter(str(i.specialty) for i in items).most_common(10)),
        "mean_question_chars": round(statistics.mean(len(i.question) for i in items), 1),
        "majority_letter_accuracy": round(max(Counter(i.answer for i in items).values()) / len(items), 4),
        "random_guess_accuracy": round(statistics.mean(1 / len(i.options) for i in items), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-vi", type=int, default=1000)
    ap.add_argument("--n-zh", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resample", action="store_true")
    a = ap.parse_args()

    vi, vi_log = clean_vm14k(list(read_jsonl(fetch("vm14k/shuffled0.jsonl"))))
    zh, zh_log = clean_cmexam(read_any(fetch("cmexam/test.json")))
    vi_eval = choose(vi, "vm14k_eval", a.n_vi, a.seed, a.resample)
    zh_eval = choose(zh, "cmexam_eval", a.n_zh, a.seed, a.resample)
    pool = holdout_pool(vi, vi_eval)

    out = ROOT / "data/processed"
    for name, items in (("vm14k_eval", vi_eval), ("vm14k_pool", pool), ("cmexam_eval", zh_eval)):
        write_jsonl(out / f"{name}.jsonl", (i.to_dict() for i in items))
    stats = {"vm14k_cleaning": vi_log, "cmexam_cleaning": zh_log, "vm14k_clean": describe(vi),
             "vm14k_eval": describe(vi_eval), "vm14k_pool": describe(pool), "cmexam_eval": describe(zh_eval)}
    (ROOT / "results/data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
