"""Build the RAG corpora and FAISS indexes (plan GĐ 3a). Needs a GPU for the embeddings.

    python scripts/build_rag_index.py --lang vi          # ViMedAQA + ViHealthQA + vietnamese-medical-qa
    python scripts/build_rag_index.py --lang zh          # 50k pairs of huatuo_encyclopedia_qa (seed 42)

Writes data/indexes/faiss_<lang>.index and docs_<lang>.jsonl (row i = vector i), and the
corpus statistics in results/rag_stats.json. Run scripts/prepare_eval.py first: documents
that contain an evaluation question are removed, by word 8-grams (data/leakage.py rule) and
by embedding (cosine > 0.95 between the document and the question).
Then write the expert contexts with  python -m vicamec.experts.rag --split <split>.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from vicamec.data.hf import load_rows

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "vi": [("tmnam20/ViMedAQA", "all", ("train", "validation", "test")),
           ("tarudesu/ViHealthQA", "default", ("train", "validation", "test")),
           ("hungnm/vietnamese-medical-qa", "default", ("train",))],
    "zh": [("FreedomIntelligence/huatuo_encyclopedia_qa", "default", ("train",))],
}
EVAL_SPLIT = {"vi": "vm14k_eval", "zh": "cmexam_eval"}


def build_docs(lang: str, n_zh: int, seed: int) -> tuple[list[dict], dict]:
    from vicamec.experts.rag import docs_from_qa, docs_from_vimedaqa

    docs, log = [], {}
    for dataset, config, splits in SOURCES[lang]:
        rows = load_rows(dataset, config, splits, ROOT / "data/raw/hf")
        if dataset.endswith("ViMedAQA"):
            part = docs_from_vimedaqa(rows)
        elif dataset.endswith("huatuo_encyclopedia_qa"):
            # parquet gives numpy arrays: questions = [[question, paraphrases...]], answers = [answer]
            rows = [{"question": [list(x) for x in r["questions"]], "answer": list(r["answers"]), "id": i}
                    for i, r in enumerate(rows)]
            random.Random(seed).shuffle(rows)
            part = docs_from_qa(rows[: int(n_zh * 1.1)], "huatuo", "zh")[:n_zh]
        else:
            part = docs_from_qa(rows, "vihealthqa" if "ViHealthQA" in dataset else "vnmedqa", "vi")
        log[dataset] = {"rows": len(rows), "documents": len(part)}
        docs += part
    return docs, log


def previous_vectors(lang: str, model: str, max_length: int) -> dict:
    """{document text: vector} from the index already on disk, when it was built with the same
    model and length. Changing a filter then only embeds the documents it lets back in."""
    import faiss

    from vicamec.data import read_jsonl
    from vicamec.experts.rag import doc_text

    index_path, docs_path = ROOT / f"data/indexes/faiss_{lang}.index", ROOT / f"data/indexes/docs_{lang}.jsonl"
    stats_path = ROOT / "results/rag_stats.json"
    if not (index_path.exists() and docs_path.exists() and stats_path.exists()):
        return {}
    built = json.loads(stats_path.read_text(encoding="utf-8")).get(f"corpus_{lang}", {})
    if (built.get("embedding_model"), built.get("max_length")) != (model, max_length):
        return {}
    index = faiss.read_index(str(index_path))
    docs = list(read_jsonl(docs_path))
    if index.ntotal != len(docs):
        return {}
    vecs = index.reconstruct_n(0, index.ntotal) if hasattr(index, "reconstruct_n") else None
    if vecs is None:
        return {}
    return {doc_text(d): v for d, v in zip(docs, vecs)}


def main() -> None:
    import numpy as np

    from vicamec.data import MCQItem, read_jsonl, write_jsonl
    from vicamec.embedding import DEFAULT_MODEL, Embedder
    from vicamec.experts.rag import build_index, dedup, doc_text, find_leaking_docs, update_stats

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["vi", "zh"], required=True)
    ap.add_argument("--n-zh", type=int, default=50_000, help="huatuo pairs to sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--index", choices=["auto", "flat", "ivf"], default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--near-dup", type=float, default=0.95, help="cosine above which a document duplicates a question")
    a = ap.parse_args()

    t0 = time.time()
    docs, log = build_docs(a.lang, a.n_zh, a.seed)
    docs, n_dup = dedup(docs)
    print(f"{len(docs)} documents after removing {n_dup} duplicates", flush=True)

    eval_path = ROOT / "data/processed" / f"{EVAL_SPLIT[a.lang]}.jsonl"
    if not eval_path.exists():
        raise SystemExit(f"{eval_path} missing; run scripts/prepare_eval.py first")
    evals = [MCQItem.from_dict(d) for d in read_jsonl(eval_path)]
    leaks = find_leaking_docs(docs, {i.id: i.question for i in evals}, a.lang,
                              {i.id: list(i.options.values()) for i in evals})
    docs = [d for d in docs if d["id"] not in leaks]
    print(f"removed {len(leaks)} documents overlapping {EVAL_SPLIT[a.lang]} (8-grams)", flush=True)

    emb = Embedder(a.model, max_length=a.max_length, batch_size=a.batch_size)
    texts = [doc_text(d) for d in docs]
    old = previous_vectors(a.lang, a.model, a.max_length)
    todo = [i for i, t in enumerate(texts) if t not in old]
    print(f"{len(texts) - len(todo)} vectors reused from the previous index, {len(todo)} to embed", flush=True)
    new = emb.encode_docs([texts[i] for i in todo]) if todo else None
    dim = new.shape[1] if new is not None else len(next(iter(old.values())))
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        if t in old:
            vecs[i] = old[t]
    if todo:
        vecs[todo] = new
    q = emb.encode_docs([i.question for i in evals])
    near = set()
    for start in range(0, len(docs), 20_000):              # (questions x documents) in slices
        _, cols = np.nonzero(q @ vecs[start : start + 20_000].T > a.near_dup)
        near |= {docs[start + c]["id"] for c in cols}
    keep = [i for i, d in enumerate(docs) if d["id"] not in near]
    docs, vecs = [docs[i] for i in keep], vecs[keep]
    print(f"removed {len(near)} documents with cosine > {a.near_dup} to an evaluation question", flush=True)

    import faiss

    index = build_index(vecs, a.index)
    out = ROOT / "data/indexes"
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / f"faiss_{a.lang}.index"))
    write_jsonl(out / f"docs_{a.lang}.jsonl", docs)

    lengths = [len(d["text"]) for d in docs]
    stats = {
        "sources": log, "duplicates_removed": n_dup, "leaks_removed_ngram": len(leaks),
        "leaks_removed_embedding": len(near), "documents": len(docs),
        "documents_by_source": dict(Counter(d["source"] for d in docs).most_common()),
        "mean_chars": round(sum(lengths) / len(lengths), 1), "embedding_model": a.model,
        "max_length": a.max_length, "index": type(index).__name__, "dim": int(vecs.shape[1]),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    update_stats(ROOT / "results/rag_stats.json", f"corpus_{a.lang}", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
