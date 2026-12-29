"""Kaggle script (GPU T4 x2, Internet on): queries and passages for the evaluation sets.

Attach the output of kaggle_build_indexes.py and a dataset with questions_<split>.jsonl. Qwen3-4B
fp16 writes the queries, one process per GPU; then three passages per corpus are retrieved. The
output /kaggle/working/processed/passages_<split>.jsonl goes to the claim extraction. To continue an
interrupted run, attach its output too: finished queries and PubMed answers are reused.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO, BRANCH = "https://github.com/24122039Kien/NLP-CK-24TNT.git", "main"
SPLITS: list[str] = []                 # empty: every questions file that is attached
LIMIT: int | None = None               # first N questions of each split, for a trial run
INPUT, WORK, CODE = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/repo")


def main() -> None:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, str(CODE)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "bm25s", "PyStemmer"], check=True)
    # The repository writes to data/processed, results and the PubMed cache: keep all three in the output.
    for inside, outside in (("data/processed", "processed"), ("results", "results"), ("data/raw/corpora/pubmed", "pubmed")):
        (WORK / outside).mkdir(parents=True, exist_ok=True)
        (CODE / inside).parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(CODE / inside, ignore_errors=True)
        (CODE / inside).symlink_to(WORK / outside)
    for pattern, outside in (("questions_*.jsonl", "processed"), ("queries_*.jsonl", "processed"),
                             ("translations_vm14k*.jsonl", "processed"), ("search.jsonl", "pubmed"),
                             ("abstracts.jsonl", "pubmed")):
        for path in INPUT.rglob(pattern):
            shutil.copy(path, WORK / outside)

    splits = SPLITS or sorted(p.stem.removeprefix("questions_") for p in (WORK / "processed").glob("questions_*.jsonl"))
    indexes = next((p.parent.parent for p in INPUT.rglob("textbooks/docs.jsonl")), None)
    if not splits or indexes is None:
        raise SystemExit(f"missing input: splits {splits}, indexes {indexes}")
    base = [sys.executable, "-m", "claims.retrieval"]
    tail = ["--split", *splits, *(["--limit", str(LIMIT)] if LIMIT else [])]
    env = dict(os.environ, PYTHONPATH=str(CODE / "src"), JAX_PLATFORMS="cpu")
    jobs = [subprocess.Popen([*base, "queries", "--shard", f"{k}/2", *tail], env=dict(env, CUDA_VISIBLE_DEVICES=str(k)))
            for k in range(2)]
    codes = [j.wait() for j in jobs]
    if any(codes):
        raise SystemExit(f"query generation failed: {codes}")
    subprocess.run([*base, "retrieve", "--root", str(indexes), *tail], env=dict(env, CUDA_VISIBLE_DEVICES="0"), check=True)


if __name__ == "__main__":
    main()
