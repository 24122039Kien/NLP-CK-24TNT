"""Kaggle script (GPU T4 x2, Internet on): build the retrieval corpora and indexes of CLAIMS.

GPU 0 embeds the textbooks and GPU 1 StatPearls with bge-large-en-v1.5, while the CPU builds the
BM25 indexes and Simple Wikipedia. Everything goes to /kaggle/working/indexes/<corpus>/, which is
the notebook output that the retrieval run reads. At the end a few MMLU validation questions are
retrieved from the three corpora as a check.

StatPearls may not be redistributed (MedRAG's dataset card), so keep this notebook and its output
private to the team.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/24122039Kien/NLP-CK-24TNT.git"
BRANCH = os.environ.get("CLAIMS_BRANCH", "feat/phat/retrieval")
STATPEARLS_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
TMP = Path("/tmp/claims")
OUT = Path("/kaggle/working/indexes")


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    t0 = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    repo = TMP / "repo"
    sh(f"git clone --depth 1 -b {BRANCH} {REPO} {repo}")
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sh(f"{sys.executable} -m pip install -q bm25s PyStemmer")
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), TOKENIZERS_PARALLELISM="false")

    from huggingface_hub import hf_hub_download, snapshot_download

    raw = TMP / "raw"
    books = Path(snapshot_download("MedRAG/textbooks", repo_type="dataset", local_dir=raw / "textbooks",
                                   allow_patterns=["chunk/*.jsonl"])) / "chunk"
    wiki = hf_hub_download("wikimedia/wikipedia", "20231101.simple/train-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=raw / "simplewiki")
    sp_tar = raw / "statpearls.tar.gz"
    sh(f"curl -sS --retry 5 -o {sp_tar} {STATPEARLS_URL}")
    sp_dir = raw / "statpearls"
    sp_dir.mkdir(parents=True, exist_ok=True)
    sh(f"tar -xzf {sp_tar} -C {sp_dir} --wildcards '*.nxml'")
    sp_tar.unlink()
    n_articles = sum(1 for _ in sp_dir.rglob("*.nxml"))
    print(f"downloads done in {time.time() - t0:.0f}s; {n_articles} StatPearls articles", flush=True)

    n_gpu = int(subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                               capture_output=True, text=True).stdout.strip() or 0)
    print("GPUs:", n_gpu, flush=True)
    if n_gpu == 0:
        raise SystemExit("no GPU: choose the T4 x2 accelerator")
    second = f"cuda:{n_gpu - 1}"
    build = [sys.executable, "-m", "claims.retrieval", "build"]
    jobs = [subprocess.Popen(build + ["textbooks", "--raw", str(books), "--dense", "--device", "cuda:0",
                                      "--batch-size", "128", "--root", str(OUT)], env=env),
            subprocess.Popen(build + ["statpearls", "--raw", str(sp_dir), "--dense", "--device", second,
                                      "--batch-size", "128", "--root", str(OUT)], env=env)]
    subprocess.run(build + ["wikipedia", "--raw", str(wiki), "--root", str(OUT)], env=env, check=True)
    for job in jobs:
        if job.wait() != 0:
            raise SystemExit(f"index build failed: {job.args}")

    # Check: retrieve a few MMLU validation questions from the three local corpora.
    from datasets import load_dataset

    val = load_dataset("cais/mmlu", "anatomy", split="validation")
    qfile = TMP / "questions_check.jsonl"
    with open(qfile, "w", encoding="utf-8") as f:
        for i, row in enumerate(val.select(range(5))):
            f.write(json.dumps({"id": f"mmlu-anatomy-val-{i}", "question": row["question"],
                                "options": dict(zip("ABCD", row["choices"])), "answer": "ABCD"[row["answer"]]}) + "\n")
    subprocess.run([sys.executable, "-m", "claims.retrieval", "retrieve", "--set", "check", "--questions", str(qfile),
                    "--no-pubmed", "--root", str(OUT)], env=env, check=True, cwd=TMP)
    for line in open(TMP / "data/processed/passages_check.jsonl", encoding="utf-8"):
        row = json.loads(line)
        print("==", row["id"])
        for p in row["passages"]:
            print("  ", p["pid"], round(p["score"], 4), "|", p["text"][:120].replace("\n", " "))

    summary = {"commit": commit, "branch": BRANCH, "minutes": round((time.time() - t0) / 60, 1),
               "corpora": {d.name: json.loads((d / "meta.json").read_text()) for d in sorted(OUT.iterdir())
                           if (d / "meta.json").exists()}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
