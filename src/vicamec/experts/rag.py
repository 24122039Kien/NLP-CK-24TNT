"""RAG expert (CAMEC §3.3.2): Qwen3-Embedding-0.6B + FAISS, top-k = 3, cite [1]–[3].

The prompt is in prompts.py. This module builds the corpus and the index (called by
scripts/build_rag_index.py) and writes what the pipeline reads:

    python -m vicamec.experts.rag --split vm14k_eval
    python -m vicamec.experts.rag --split cmexam_eval

-> data/processed/context_rag_<split>.jsonl, one row per question:
   {"id", "context": "[1] ...\\n\\n[2] ...\\n\\n[3] ...", "docs": [{"id", "score"}, ...]}
   and the retrieval statistics in results/rag_stats.json.

Differences from CAMEC (Appendix D.1), to be stated in the report:
  * FAISS instead of Milvus. IndexFlatIP (exact search) below 50k documents, IVF-Flat
    (nlist 1024, nprobe 16, as in the paper) above;
  * Vietnamese corpus: ViMedAQA passages (keyword + section title + passage) and the QA
    pairs of ViHealthQA and vietnamese-medical-qa (question + answer). CAMEC concatenates
    QA pairs of huatuo_encyclopedia_qa; we keep that for Chinese (50k-pair sample);
  * the query is the question *and its options*, with the Qwen3-Embedding instruction prefix;
  * each document is cut to a token budget so the three fit in about 1,500 tokens.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from ..data import MCQItem, read_jsonl, write_jsonl
from ..data.leakage import ngrams, normalize
from ..embedding import TokenBudget

SOURCE_NAMES = {"vimedaqa": "ViMedAQA", "vihealthqa": "ViHealthQA", "vnmedqa": "vietnamese-medical-qa",
                "huatuo": "huatuo_encyclopedia_qa"}
NO_DOCS = {"vi": "(không tìm thấy tài liệu liên quan)", "zh": "（未检索到相关资料）"}
FLAT_MAX = 50_000

# Greetings, sign-offs and hospital advertising in consultation answers: no medical content.
_BOILERPLATE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in (
    # only when the greeting is the whole line, e.g. "Chào bác sĩ," or "Chào bạn Lan,"
    r"^\s*chào (bạn|bác sĩ|bác sỹ|bs|anh|chị|em|cháu|cô|chú|anh/chị|anh chị)(\s+\w+){0,3}\s*[,.!]?\s*$",
    r"để trả lời câu hỏi trên,? bác sĩ xin (được )?giải đáp như sau:?",
    r"^\s*trân trọng[!.]?\s*$",
    r"^\s*(em|cháu|tôi|mình|con)( xin)? (chân thành )?cảm ơn[^\n]{0,30}$",
    r"(nếu còn thắc mắc|để đặt lịch khám|quý khách (có thể|vui lòng)|xin cảm ơn bạn đã gửi câu hỏi)[\s\S]*$",
)]
_BLANKS = re.compile(r"\n\s*\n+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text or "")).replace("\r", "")
    for pat in _BOILERPLATE:
        text = pat.sub("", text)
    return _BLANKS.sub("\n", text).strip()


# ---------------------------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------------------------

def docs_from_vimedaqa(rows: Iterable[dict]) -> list[dict]:
    """One document per distinct passage; several ViMedAQA questions share a passage."""
    out, seen = [], set()
    for r in rows:
        ctx = clean_text(r["context"])
        key = normalize(ctx)
        if not key or key in seen:
            continue
        seen.add(key)
        title = " — ".join(x for x in (str(r.get("keyword") or "").strip(), str(r.get("title") or "").strip()) if x)
        out.append({"id": f"vimedaqa:{r['question_idx']}", "source": "vimedaqa", "lang": "vi",
                    "title": title, "text": ctx, "url": r.get("article_url", "")})
    return out


def docs_from_qa(rows: Iterable[dict], source: str, lang: str = "vi") -> list[dict]:
    """Question + answer pairs (ViHealthQA, vietnamese-medical-qa, huatuo_encyclopedia_qa)."""
    q_label, a_label = ("Hỏi: ", "Đáp: ") if lang == "vi" else ("问：", "答：")
    out = []
    for i, r in enumerate(rows):
        q, a = r["question"], r["answer"]
        if isinstance(q, list):            # huatuo: [[q, paraphrase, ...]], [answer]
            q = q[0][0] if q and isinstance(q[0], list) else (q[0] if q else "")
        if isinstance(a, list):
            a = a[0] if a else ""
        q, a = clean_text(q), clean_text(a)
        if len(q) < 4 or len(a) < 10:
            continue
        # row position, not the dataset's own id: ViHealthQA restarts its ids in every split
        out.append({"id": f"{source}:{i}", "source": source, "lang": lang, "title": "",
                    "text": f"{q_label}{q}\n{a_label}{a}", "url": r.get("link", "")})
    return out


def doc_text(doc: dict) -> str:
    """What gets embedded and what the expert reads."""
    return f"{doc['title']}\n{doc['text']}" if doc.get("title") else doc["text"]


def dedup(docs: list[dict]) -> tuple[list[dict], int]:
    out, seen = [], set()
    for d in docs:
        key = normalize(doc_text(d))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out, len(docs) - len(out)


def _toks(text: str, lang: str) -> list[str]:
    norm = normalize(text)
    return [c for c in norm if not c.isspace()] if lang == "zh" else norm.split()


MIN_GRAMS = {"vi": 5, "zh": 20}        # below this, 8-grams alone do not identify a question
MIN_OPTION_CHARS = {"vi": 4, "zh": 2}


def find_leaking_docs(docs: Sequence[dict], eval_texts: dict[str, str], lang: str,
                      options: dict[str, Sequence[str]] | None = None, n: int = 8,
                      min_ratio: float = 0.5) -> dict[str, str]:
    """{doc_id: eval_id} for documents that contain an evaluation question.

    Long questions (MIN_GRAMS word 8-grams; character 8-grams for Chinese): the rule of
    data/leakage.py, i.e. at least `min_ratio` of them occur in the document. Short questions
    share their few 8-grams with any leaflet ("Amlodipin được chỉ định trong các trường hợp sau:",
    "HMG-CoA还原酶抑制剂药理作用为"), so they also need two of their options in the document,
    i.e. a copy of the exam item. Indexed on the evaluation side, so 50k documents stay cheap.
    """
    owners: dict[tuple, set[str]] = {}
    size: dict[str, int] = {}
    exact = {normalize(t): i for i, t in eval_texts.items()}
    short = {}
    for i, t in eval_texts.items():
        grams = ngrams(_toks(t, lang), n)
        size[i] = len(grams)
        if size[i] < MIN_GRAMS[lang]:
            short[i] = normalize(t)
        for g in grams:
            owners.setdefault(g, set()).add(i)
    opts = {i: [o for o in map(normalize, (options or {}).get(i, ())) if len(o) >= MIN_OPTION_CHARS[lang]]
            for i in short}

    def copied(i: str, norm: str) -> bool:
        return sum(o in norm for o in opts[i]) >= 2

    out = {}
    for d in docs:
        norm = normalize(doc_text(d))
        if norm in exact:
            out[d["id"]] = exact[norm]
            continue
        hits: Counter = Counter()
        for g in ngrams(_toks(norm, lang), n):
            for i in owners.get(g, ()):
                hits[i] += 1
        found = next((i for i, h in hits.items()
                      if h / size[i] >= min_ratio and (i not in short or copied(i, norm))), None)
        if found is None:      # questions shorter than n words have no full 8-gram at all
            found = next((i for i, q in short.items() if q and q in norm and copied(i, norm)), None)
        if found is not None:
            out[d["id"]] = found
    return out


# ---------------------------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------------------------

def build_index(vecs, kind: str = "auto", nlist: int = 1024):
    """Inner-product FAISS index over L2-normalised vectors (inner product = cosine)."""
    import faiss

    n, dim = vecs.shape
    if kind == "auto":
        kind = "flat" if n < FLAT_MAX else "ivf"
    if kind == "flat":
        index = faiss.IndexFlatIP(dim)
    elif kind == "ivf":
        nlist = min(nlist, max(1, n // 39))     # FAISS wants >= 39 training points per list
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vecs)
    else:
        raise ValueError(f"unknown index kind {kind!r}")
    index.add(vecs)
    return index


def docs_path_for(index_path: str | Path) -> Path:
    """data/indexes/faiss_vi.index -> data/indexes/docs_vi.jsonl (row i = vector i)."""
    p = Path(index_path)
    return p.with_name(p.stem.replace("faiss", "docs") + ".jsonl")


class Retriever:
    def __init__(self, index, docs: list[dict], embedder, nprobe: int = 16) -> None:
        if index.ntotal != len(docs):
            raise ValueError(f"index has {index.ntotal} vectors but there are {len(docs)} documents")
        if hasattr(index, "nprobe"):
            index.nprobe = nprobe
        self.index, self.docs, self.embedder = index, docs, embedder

    @classmethod
    def load(cls, index_path: str | Path, embedder, nprobe: int = 16) -> "Retriever":
        import faiss

        return cls(faiss.read_index(str(index_path)), list(read_jsonl(docs_path_for(index_path))), embedder, nprobe)

    def search(self, queries: Sequence[str], k: int = 3) -> list[list[tuple[dict, float]]]:
        if not queries:
            return []
        scores, ids = self.index.search(self.embedder.encode_queries(queries), k)
        return [[(self.docs[j], float(s)) for j, s in zip(row_ids, row_s) if j >= 0]
                for row_ids, row_s in zip(ids, scores)]

    def retrieve(self, question: str, k: int = 3) -> list[tuple[dict, float]]:
        return self.search([question], k)[0]


def query_text(item: MCQItem) -> str:
    """The options name the candidate diseases or drugs, so they help retrieval."""
    return item.format_prompt()


def format_context(hits: Sequence[tuple[dict, float]], lang: str, budget: TokenBudget,
                   max_doc_tokens: int = 420) -> str:
    """[i] source · title, then the document text cut to `max_doc_tokens`."""
    if not hits:
        return NO_DOCS[lang]
    blocks = []
    for i, (d, _) in enumerate(hits, 1):
        head = " · ".join(x for x in (SOURCE_NAMES.get(d["source"], d["source"]), d.get("title")) if x)
        blocks.append(f"[{i}] ({head})\n{budget.cut(d['text'], max_doc_tokens)}")
    return "\n\n".join(blocks)


_BLOCK = re.compile(r"\n\n(?=\[\d+\] )")


def split_context(context: str) -> list[str]:
    """The passages of a format_context string, as the expert saw them ('[i] (source · title)\\ntext')."""
    return _BLOCK.split(context) if context.strip() else []


def label_metrics(labels: dict[str, list[int]]) -> dict:
    """{question id: [0/1 per rank]} -> precision@k, hit@k, precision@1 (k = documents per question)."""
    k = max(len(v) for v in labels.values())
    n = len(labels)
    return {"questions": n, "k": k,
            f"precision@{k}": round(sum(sum(v) / k for v in labels.values()) / n, 4),
            f"hit@{k}": round(sum(any(v) for v in labels.values()) / n, 4),
            "precision@1": round(sum(v[0] for v in labels.values()) / n, 4)}


def answer_support(item: MCQItem, context: str) -> dict:
    """Does the gold option's text appear in the retrieved text, and how many distractors do?

    A cheap automatic signal to read next to the manual precision@3; options shorter than
    four characters (numbers, "A và B") are skipped.
    """
    ctx = normalize(context)
    found = {k: (len(normalize(v)) >= 4 and normalize(v) in ctx) for k, v in item.options.items()}
    return {"gold": found[item.answer], "distractors": sum(v for k, v in found.items() if k != item.answer),
            "checkable": len(normalize(item.options[item.answer])) >= 4}


# ---------------------------------------------------------------------------------------------
# CLI: write context_rag_<split>.jsonl
# ---------------------------------------------------------------------------------------------

def update_stats(path: Path, key: str, value: dict) -> None:
    stats = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    stats[key] = value
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    from ..config import load_config
    from ..embedding import Embedder
    from ..eval.run import load_split

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--split", default="vm14k_eval")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-doc-tokens", type=int, default=420)
    args = ap.parse_args()

    cfg = load_config(args.config)
    rc = cfg["experts"]["rag"]
    items = load_split(cfg, args.split, args.limit)
    lang = items[0].lang
    embedder = Embedder(rc["embedding_model"])
    retriever = Retriever.load(rc[f"index_{lang}"], embedder, rc["nprobe"])
    budget = TokenBudget(embedder.tokenizer)

    hits = retriever.search([query_text(i) for i in items], rc["top_k"])
    rows, support, sizes = [], [], []
    for item, h in zip(items, hits):
        ctx = format_context(h, lang, budget, args.max_doc_tokens)
        rows.append({"id": item.id, "context": ctx, "docs": [{"id": d["id"], "score": round(s, 4)} for d, s in h]})
        support.append(answer_support(item, ctx))
        sizes.append(budget.count(ctx))
    out = Path(cfg["data"]["processed_dir"]) / f"context_rag_{args.split}.jsonl"
    write_jsonl(out, rows)

    checkable = [s for s in support if s["checkable"]]
    n = len(items)
    stats = {
        "n": n, "top_k": rc["top_k"], "index": str(rc[f"index_{lang}"]), "corpus_size": len(retriever.docs),
        "mean_top1_score": round(sum(h[0][1] for h in hits if h) / n, 4),
        "mean_context_tokens": round(sum(sizes) / n, 1), "max_context_tokens": max(sizes),
        "sources_in_top_k": dict(Counter(d["source"] for h in hits for d, _ in h).most_common()),
        "gold_option_in_context": round(sum(s["gold"] for s in checkable) / max(1, len(checkable)), 4),
        "mean_distractors_in_context": round(sum(s["distractors"] for s in checkable) / max(1, len(checkable)), 4),
        "checkable_questions": len(checkable),
    }
    if args.limit is None:
        update_stats(Path(cfg["results_dir"]) / "rag_stats.json", f"retrieval_{args.split}", stats)
    print(f"{out}: {n} rows", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
