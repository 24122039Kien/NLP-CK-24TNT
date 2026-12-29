"""Kaggle script (GPU T4 x2, Internet on): queries and passages for every evaluation set.

Inputs, attached to the notebook:
- the output of kaggle_build_indexes.py (indexes/<corpus>/);
- a dataset with questions_<set>.jsonl files (data.py).

1. Qwen3-4B fp16 rewrites each question and drafts a HyDE answer, one vLLM process per GPU.
2. Three passages per corpus are retrieved, leaks removed, and written to
   /kaggle/working/data/processed/passages_<set>.jsonl for the claim extraction.

SETS picks the sets (default: every questions file found); LIMIT keeps the first N questions.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/24122039Kien/NLP-CK-24TNT.git"
BRANCH = os.environ.get("CLAIMS_BRANCH", "main")
SETS = os.environ.get("CLAIMS_SETS", "")
LIMIT = os.environ.get("CLAIMS_LIMIT", "")
INPUT, WORK, CODE = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/repo")


def run(args: list[str], env: dict, wait: bool = True):
    print("$", " ".join(args), flush=True)
    p = subprocess.Popen(args, env=env, cwd=WORK)
    if wait and p.wait() != 0:
        raise SystemExit(f"failed: {args}")
    return p


def main() -> None:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, str(CODE)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "bm25s", "PyStemmer", "pyyaml",
                    "sentence-transformers"], check=True)
    env = dict(os.environ, PYTHONPATH=str(CODE / "src"), TOKENIZERS_PARALLELISM="false")

    indexes = next((p.parent.parent for p in INPUT.rglob("textbooks/docs.jsonl")), None)
    files = {p.stem.removeprefix("questions_"): p for p in sorted(INPUT.rglob("questions_*.jsonl"))}
    sets = [s for s in SETS.split(",") if s] or list(files)
    if indexes is None or not sets or any(s not in files for s in sets):
        raise SystemExit(f"missing inputs: indexes={indexes}, questions={sorted(files)}, wanted={sets}")
    processed = WORK / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    for s in sets:
        shutil.copy(files[s], processed)

    py = [sys.executable, "-m", "claims.retrieval"]
    limit = ["--limit", LIMIT] if LIMIT else []
    workers = [run(py + ["queries", "--set", ",".join(sets), "--config", str(CODE / "configs/claims.yaml"),
                         "--shard", f"{i}/2"] + limit, dict(env, CUDA_VISIBLE_DEVICES=str(i)), wait=False)
               for i in range(2)]
    if any([w.wait() != 0 for w in workers]):            # a list, so both processes are waited for
        raise SystemExit("query generation failed")
    for s in sets:
        out = processed / f"queries_{s}.jsonl"
        out.write_text("".join((processed / f"queries_{s}_s{i}.jsonl").read_text(encoding="utf-8") for i in range(2)),
                       encoding="utf-8")
        run(py + ["retrieve", "--set", s, "--queries", str(out), "--root", str(indexes)] + limit, env)


if __name__ == "__main__":
    main()
