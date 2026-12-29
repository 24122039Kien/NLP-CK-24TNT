"""Kaggle script (GPU T4 x2, Internet on): build the local corpora and their indexes.

GPU 0 embeds the textbooks and GPU 1 StatPearls, while the CPU indexes Simple Wikipedia. The output,
/kaggle/working/indexes/<corpus>/, is the input of kaggle_retrieve.py. StatPearls may not be
redistributed (MedRAG's dataset card), so keep this notebook and its output private to the group.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO, BRANCH = "https://github.com/24122039Kien/NLP-CK-24TNT.git", "feat/phat/retrieval"     # "main" once merged
STATPEARLS = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
TMP, OUT = Path("/tmp/claims"), Path("/kaggle/working/indexes")

CHECK = """
from datasets import load_dataset
from claims.io import PROCESSED, append_jsonl
rows = []
for subject in ("anatomy", "professional_medicine"):
    for i, r in enumerate(load_dataset("cais/mmlu", subject, split="validation").select(range(3))):
        rows.append({"id": f"{subject}-{i}", "question": r["question"], "options": dict(zip("ABCD", r["choices"])),
                     "answer": "ABCD"[r["answer"]], "subject": subject})
append_jsonl(PROCESSED / "questions_check.jsonl", rows)
"""


def sh(*args, gpu: str | None = None, wait: bool = True, env: dict | None = None):
    print("$", *args, flush=True)
    env = dict(env or os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    p = subprocess.Popen([str(a) for a in args], env=env, cwd=TMP)
    if wait and p.wait() != 0:
        raise SystemExit(f"failed: {args}")
    return p


def main() -> None:
    start = time.time()
    raw, repo = TMP / "raw", TMP / "repo"
    (raw / "statpearls").mkdir(parents=True, exist_ok=True)
    sh("git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, repo)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    sh(sys.executable, "-m", "pip", "install", "-q", "bm25s", "PyStemmer")

    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download("MedRAG/textbooks", repo_type="dataset", local_dir=raw / "textbooks",
                      allow_patterns=["chunk/*.jsonl"])
    snapshot_download("BAAI/bge-large-en-v1.5", allow_patterns=["*.json", "*.txt", "model.safetensors"])
    wiki = hf_hub_download("wikimedia/wikipedia", "20231101.simple/train-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=raw / "simplewiki")
    sh("curl", "-sS", "--fail", "--retry", "5", "-o", raw / "statpearls.tar.gz", STATPEARLS)
    sh("tar", "-xzf", raw / "statpearls.tar.gz", "-C", raw / "statpearls", "--wildcards", "*.nxml")
    print(f"commit {commit}; downloads done after {time.time() - start:.0f}s", flush=True)

    env = dict(os.environ, PYTHONPATH=str(repo / "src"), JAX_PLATFORMS="cpu")
    build = [sys.executable, "-m", "claims.retrieval", "build"]
    jobs = [sh(*build, name, "--raw", path, "--root", OUT, gpu=gpu, env=env, wait=False)
            for name, path, gpu in (("textbooks", raw / "textbooks/chunk", "0"), ("statpearls", raw / "statpearls", "1"),
                                    ("wikipedia", wiki, ""))]
    codes = [j.wait() for j in jobs]
    print(f"build exit codes {codes} after {time.time() - start:.0f}s", flush=True)
    if any(codes):
        raise SystemExit("index build failed")

    # Check: six MMLU validation questions, without rewriting or HyDE.
    sh(sys.executable, "-c", CHECK, env=env)
    sh(sys.executable, "-m", "claims.retrieval", "retrieve", "--split", "check", "--plain-query", "--root", OUT,
       gpu="0", env=env)
    for line in (repo / "data/processed/passages_check.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        print("==", row["id"], *(f"\n   {p['pid']} | {p['title'][:50]} | {p['text'][:90]}" for p in row["passages"]))
    meta = {d.parent.name: json.loads(d.read_text()) for d in sorted(OUT.glob("*/meta.json"))}
    summary = {"commit": commit, "minutes": round((time.time() - start) / 60, 1), "corpora": meta}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
