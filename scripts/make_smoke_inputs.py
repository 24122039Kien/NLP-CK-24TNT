"""Small real inputs for a laptop test of the pipeline, before retrieval and extraction are ready.

    python scripts/make_smoke_inputs.py --n 8 --backend ollama

Takes MMLU validation questions, finds textbook passages with the public search endpoint of the
Hugging Face dataset viewer, and extracts claims in one pass. Writes split "smoke" in
data/processed/. This is NOT the retrieval or the extraction of the project: no HyDE, no dense
search, one corpus, no second pass. Never report numbers from it.
"""

from __future__ import annotations

import argparse
import re

import requests

from claims.io import PROCESSED, append_jsonl, load_config
from claims.llm import ModelEngine

API = "https://datasets-server.huggingface.co"
SUBJECTS = ["anatomy", "clinical_knowledge", "college_biology", "college_medicine", "medical_genetics",
            "professional_medicine"]
PROMPT = """Extract the claims from this medical text as independent statements. Each claim must be atomic (one relation) and decontextualized (full entity names, understandable on its own). For each claim also give its single most important relationship as a triple.
Write one claim per line, exactly in this format:
CLAIM: <sentence> | SUBJECT: <entity> | PREDICATE: <relation> | OBJECT: <entity>

Text: """
LINE = re.compile(r"CLAIM:\s*(.+?)\s*\|\s*SUBJECT:\s*(.+?)\s*\|\s*PREDICATE:\s*(.+?)\s*\|\s*OBJECT:\s*(.+?)\s*$")


def get(path: str, **params) -> dict:
    r = requests.get(f"{API}/{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--passages", type=int, default=8)
    ap.add_argument("--backend", default="ollama", choices=("vllm", "ollama"))
    args = ap.parse_args()
    questions, passages, texts = [], [], {}
    for i in range(args.n):
        subject = SUBJECTS[i % len(SUBJECTS)]
        row = get("rows", dataset="cais/mmlu", config=subject, split="validation", offset=i // len(SUBJECTS),
                  length=1)["rows"][0]["row"]
        questions.append({"id": f"{subject}-val-{i // len(SUBJECTS)}", "question": row["question"],
                          "options": dict(zip("ABCD", row["choices"])), "answer": "ABCD"[row["answer"]],
                          "subject": subject})
        query = re.sub(r"[^\w\s]", " ", " ".join([row["question"], *row["choices"]]))[:400]
        hits = get("search", dataset="MedRAG/textbooks", config="default", split="train", query=query,
                   length=args.passages)["rows"]
        found = [{"pid": h["row"]["id"], "source": "textbooks", "text": h["row"]["content"], "score": -k}
                 for k, h in enumerate(hits)]
        passages.append({"id": questions[-1]["id"], "passages": found})
        texts.update({p["pid"]: p["text"] for p in found})
    engine = ModelEngine(load_config(), args.backend)
    pids = list(texts)
    replies = engine.generate([PROMPT + texts[p] for p in pids], 900)
    claims, bad = [], 0
    for pid, reply in zip(pids, replies):
        lines = [x for x in reply.splitlines() if "CLAIM:" in x]
        found = [m.groups() for m in map(LINE.search, lines) if m]
        bad += len(lines) - len(found)
        claims.append({"pid": pid, "claims": [{"cid": f"{pid}#{k}", "text": t, "subj": s, "pred": p, "obj": o}
                                              for k, (t, s, p, o) in enumerate(found)]})
    for name, rows in (("questions_smoke", questions), ("passages_smoke", passages), ("claims.smoke", claims)):
        path = PROCESSED / f"{name}.jsonl"
        path.unlink(missing_ok=True)
        append_jsonl(path, rows)
    print(f"{len(questions)} questions, {len(pids)} passages, {sum(len(c['claims']) for c in claims)} claims, "
          f"{bad} malformed lines")


if __name__ == "__main__":
    main()
