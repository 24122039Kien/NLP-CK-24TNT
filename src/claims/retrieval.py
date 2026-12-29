"""Retrieval step of CLAIMS (paper §3.1 and App. A.1; plan 2.2-2.3).

For each question the query is the rewritten question, the answer options and a HyDE candidate
answer with its explanation (Prompt 3). Three passages come from each corpus:

    textbooks, statpearls   BM25 + dense (bge-large-en-v1.5), fused with Reciprocal Rank Fusion
    wikipedia               BM25
    pubmed                  NCBI E-utilities search on the rewritten question, then the abstracts
                            are ranked by dense similarity to the full query (the paper used the
                            GLKB dense API, which we cannot call)

Leakage (plan 2.3): a passage holding at least half of the question's word 8-grams is dropped, and
for PubMedQA the source article (PMID = question id) is never returned. Both are counted.

    python -m claims.retrieval build textbooks --raw data/raw/corpora/textbooks/chunk --dense
    python -m claims.retrieval build statpearls --raw <dir with .nxml> --dense --device cuda:1
    python -m claims.retrieval build wikipedia --raw <simple wiki parquet>
    python -m claims.retrieval queries --set mmlu_val          (needs claims.llm; fp16 on Kaggle)
        -> data/processed/queries_<set>.jsonl: {id, rewrite, hyde}
    python -m claims.retrieval retrieve --set mmlu_val --queries data/processed/queries_mmlu_val.jsonl
        -> data/processed/passages_<set>.jsonl: {id, passages: [{pid, source, title, text, score}]}

Without --queries the query is the question and its options only (no rewrite, no HyDE): enough to
test the indexes, not for the reported runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .corpora import clean, read_docs, write_docs

INDEX_DIR = Path("data/indexes")
PROCESSED = Path("data/processed")
DENSE_MODEL = "BAAI/bge-large-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
HYBRID = ("textbooks", "statpearls")        # BM25 + dense; the others are BM25 only (App. A.1)
CORPORA = ("textbooks", "statpearls", "wikipedia")
PER_SOURCE = 3                                # passages kept from each corpus (App. A.1)
CANDIDATES = 20                               # taken from each retriever before fusion and filtering
RRF_K = 60
LEAK_N, LEAK_RATIO = 8, 0.5
REWRITE_TOKENS, HYDE_TOKENS = 64, 384

# --- queries ---------------------------------------------------------------------------------

# Prompt 3 of the paper, word for word.
HYDE_PROMPT = """Consider the following question and answer options. Choose the correct response and explain your decision.
Question: {question}
Answer Options: {answer_options}
Answer:"""

# The paper rewrites the question (Ma et al., 2023) but does not print its prompt. Ours asks for a
# keyword query, which BM25 and the PubMed search engine both handle better than a full sentence.
REWRITE_PROMPT = """Rewrite the following medical question as a short search query for finding relevant passages in medical textbooks and PubMed. Keep the key medical terms, drop filler words, and do not answer the question. Reply with the query only, on one line.
Question: {question}
Answer Options: {answer_options}
Search query:"""

_THINK = re.compile(r"<think>.*?</think>", re.S)


def format_options(options: dict | Sequence) -> str:
    if isinstance(options, dict):
        return "\n".join(f"{k}. {v}" for k, v in options.items())
    return "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(options))


def query_prompts(question: str, options: dict | Sequence) -> tuple[str, str]:
    opts = format_options(options)
    return (REWRITE_PROMPT.format(question=question, answer_options=opts),
            HYDE_PROMPT.format(question=question, answer_options=opts))


def clean_generation(text: str, one_line: bool = False) -> str:
    text = _THINK.sub("", text).strip()
    if one_line:
        text = next((ln.strip().strip('"') for ln in text.splitlines() if ln.strip()), "")
    return text


def llm_generate(llm) -> Callable[[list[str]], list[str]]:
    """Adapter for claims.llm.CachedLLM: a rewrite is one line, a HyDE answer a short explanation."""
    from .llm import Request

    def generate(prompts: list[str]) -> list[str]:
        reqs = [Request(prompt=p, max_new_tokens=REWRITE_TOKENS if p.endswith("Search query:") else HYDE_TOKENS)
                for p in prompts]
        return [g.text for g in llm.generate(reqs)]

    return generate


def make_queries(questions: list[dict], generate: Callable[[list[str]], list[str]]) -> list[dict]:
    """`generate` maps prompts to completions, in order."""
    prompts = [p for q in questions for p in query_prompts(q["question"], q["options"])]
    outs = generate(prompts)
    rows = []
    for i, q in enumerate(questions):
        rewrite = clean_generation(outs[2 * i], one_line=True) or q["question"]
        rows.append({"id": q["id"], "rewrite": rewrite, "hyde": clean_generation(outs[2 * i + 1])})
    return rows


def build_query(question: dict, rewrite: str | None = None, hyde: str | None = None) -> str:
    """Rewritten question + answer options + candidate answer (paper §3.1)."""
    parts = [rewrite or question["question"], format_options(question["options"])]
    if hyde:
        parts.append(hyde)
    return "\n".join(parts)


# --- leakage ---------------------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def leak_ratio(question: str, text: str, n: int = LEAK_N) -> float:
    """Share of the question's word n-grams found in `text`; 0 for questions shorter than n words."""
    q = word_ngrams(question, n)
    return len(q & word_ngrams(text, n)) / len(q) if q else 0.0


def source_pmid(question_id: str) -> str | None:
    """PubMedQA ids are the PMID of the article the question was written from."""
    digits = re.sub(r"\D", "", str(question_id))
    return digits or None


# --- fusion ----------------------------------------------------------------------------------

def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): sum of 1 / (k + rank), rank from 1."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


# --- indexes ---------------------------------------------------------------------------------

def index_text(doc: dict) -> str:
    """What BM25 and the embedder see: title and text, like MedRAG's `contents`."""
    title, text = doc.get("title", ""), doc["text"]
    if not title:
        return text
    return f"{title}{'' if title.endswith(('.', '?', '!')) else '.'} {text}"


class BM25Index:
    def __init__(self, retriever):
        self.retriever = retriever

    @staticmethod
    def _stemmer():
        import Stemmer

        return Stemmer.Stemmer("english")

    @classmethod
    def build(cls, texts: list[str], save_dir: Path) -> "BM25Index":
        import bm25s

        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=cls._stemmer(), show_progress=False)
        retriever = bm25s.BM25()
        retriever.index(tokens, show_progress=False)
        retriever.save(str(save_dir), show_progress=False)
        return cls(retriever)

    @classmethod
    def load(cls, save_dir: Path) -> "BM25Index":
        import bm25s

        return cls(bm25s.BM25.load(str(save_dir), mmap=True, show_progress=False))

    def search(self, queries: list[str], k: int) -> list[list[int]]:
        import bm25s

        tokens = bm25s.tokenize(queries, stopwords="en", stemmer=self._stemmer(), return_ids=False,
                                show_progress=False)
        tokens = [t or ["_"] for t in tokens]          # an empty query matches nothing
        k = min(k, int(self.retriever.scores["num_docs"]))
        docs, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return [[int(d) for d, s in zip(row, srow) if s > 0] for row, srow in zip(docs, scores)]


class Embedder:
    def __init__(self, model: str = DENSE_MODEL, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model, device=device)
        self.model.max_seq_length = 512
        if self.model.device.type == "cuda":
            self.model.half()
        self.batch_size = batch_size
        self.instruction = QUERY_INSTRUCTION if "bge" in model.lower() else ""

    def passages(self, texts: list[str], progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=progress).astype(np.float16)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.instruction + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)


def dense_search(matrix: np.ndarray, queries: np.ndarray, k: int, block: int = 65536) -> list[list[int]]:
    """Exact inner-product top-k (same as a FAISS IndexFlatIP), on the GPU when there is one."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    q = torch.from_numpy(queries).to(device, dtype)
    best_s = torch.full((len(queries), 0), -1e4, device=device, dtype=dtype)
    best_i = torch.zeros((len(queries), 0), dtype=torch.long, device=device)
    for start in range(0, len(matrix), block):
        m = torch.from_numpy(matrix[start:start + block]).to(device, dtype)
        s = q @ m.T
        top = min(k, s.shape[1])
        vs, ix = s.topk(top, dim=1)
        best_s = torch.cat([best_s, vs], 1)
        best_i = torch.cat([best_i, ix + start], 1)
        keep = best_s.topk(min(k, best_s.shape[1]), dim=1)
        best_s, best_i = keep.values, best_i.gather(1, keep.indices)
    return best_i.cpu().tolist()


class Corpus:
    """docs.jsonl + bm25/ (+ dense.npy) under data/indexes/<name>/."""

    def __init__(self, name: str, root: Path = INDEX_DIR):
        self.name, self.dir = name, Path(root) / name
        self.docs = read_docs(self.dir / "docs.jsonl")
        self.bm25 = BM25Index.load(self.dir / "bm25")
        dense = self.dir / "dense.npy"
        self.dense = np.load(dense, mmap_mode="r") if dense.exists() else None

    def candidates(self, queries: list[str], qvecs: np.ndarray | None, k: int = CANDIDATES) -> list[list[tuple[int, float]]]:
        sparse = self.bm25.search(queries, k)
        if self.dense is None or qvecs is None:
            return [[(d, 1.0 / (RRF_K + r)) for r, d in enumerate(row, 1)] for row in sparse]
        dense = dense_search(self.dense, qvecs, k)
        return [rrf([s, d]) for s, d in zip(sparse, dense)]


def build_corpus(name: str, docs, root: Path = INDEX_DIR, embedder: Embedder | None = None) -> dict:
    out = Path(root) / name
    t0 = time.time()
    n = write_docs(out / "docs.jsonl", docs)
    docs = read_docs(out / "docs.jsonl")
    texts = [index_text(d) for d in docs]
    BM25Index.build(texts, out / "bm25")
    meta = {"name": name, "passages": n, "bm25_seconds": round(time.time() - t0, 1)}
    if embedder is not None:
        t1 = time.time()
        np.save(out / "dense.npy", embedder.passages(texts, progress=True))
        meta.update(dense_model=embedder.name, dense_seconds=round(time.time() - t1, 1))
    words = [len(t.split()) for t in texts]
    meta.update(mean_words=round(float(np.mean(words)), 1), max_words=int(max(words)))
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# --- PubMed ----------------------------------------------------------------------------------

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_STOP = set("a an the of in on for to and or with without by from as at is are was were be been "
            "which what who whom whose when where why how most least following this that these those "
            "patient patients".split())


def parse_pubmed_xml(xml: str) -> dict[str, dict]:
    """efetch XML -> {pmid: {title, text}} with the abstract sections joined."""
    out = {}
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            body = "".join(ab.itertext()).strip()
            label = ab.get("Label")
            parts.append(f"{label}: {body}" if label and body else body)
        text = " ".join(p for p in parts if p)
        if pmid and text:
            out[pmid] = {"title": clean(title), "text": clean(text)}
    return out


def or_query(term: str, limit: int = 12) -> str:
    words = [w for w in _WORD.findall(term.lower()) if w not in _STOP and len(w) > 2]
    return " OR ".join(dict.fromkeys(words[:limit]))


class PubMed:
    """NCBI E-utilities with a disk cache. 3 requests/s, or 10 with NCBI_API_KEY in the environment.
    No e-mail is sent; the requests identify themselves only by the `tool` name."""

    def __init__(self, cache: Path = Path("data/raw/corpora/pubmed_cache.json"), retmax: int = 20):
        self.cache_path, self.retmax = Path(cache), retmax
        self.cache = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        self.cache.setdefault("search", {})
        self.cache.setdefault("abstracts", {})
        self.key = os.environ.get("NCBI_API_KEY", "")
        self.gap = 0.11 if self.key else 0.34
        self._last = 0.0

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")

    def _get(self, endpoint: str, **params) -> str:
        params.update(tool="nlp-ck-24tnt-claims", **({"api_key": self.key} if self.key else {}))
        url = EUTILS + endpoint + "?" + urllib.parse.urlencode(params)
        for attempt in range(5):
            wait = self._last + self.gap - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    return r.read().decode("utf-8")
            except Exception:                     # 429 / network hiccup: back off and retry
                time.sleep(2 ** attempt)
        raise RuntimeError(f"PubMed request failed: {endpoint}")

    def search(self, term: str, min_hits: int = 5) -> list[str]:
        """PubMed's default search (terms ANDed); when it finds fewer than `min_hits` articles, the
        terms ORed fill the list. A PubMedQA question is often its article's title, so the AND search
        alone may return only the source article, which is then removed."""
        if term in self.cache["search"]:
            return self.cache["search"][term]
        ids: list[str] = []
        for t in (term, or_query(term)):
            if not t or len(ids) >= min_hits:
                continue
            data = json.loads(self._get("esearch.fcgi", db="pubmed", term=t, retmax=self.retmax,
                                        sort="relevance", retmode="json"))
            ids.extend(i for i in data.get("esearchresult", {}).get("idlist", []) if i not in ids)
        ids = ids[: self.retmax]
        self.cache["search"][term] = ids
        return ids

    def fetch(self, pmids: list[str]) -> dict[str, dict]:
        todo = [p for p in dict.fromkeys(pmids) if p not in self.cache["abstracts"]]
        for i in range(0, len(todo), 200):
            batch = todo[i:i + 200]
            got = parse_pubmed_xml(self._get("efetch.fcgi", db="pubmed", id=",".join(batch),
                                             rettype="abstract", retmode="xml"))
            for p in batch:
                self.cache["abstracts"][p] = got.get(p)      # None: no abstract
        return {p: self.cache["abstracts"][p] for p in pmids if self.cache["abstracts"].get(p)}


# --- retrieval -------------------------------------------------------------------------------

def keep_top(question: str, ranked: list[tuple[dict, float]], n: int, stats: dict,
             banned: set[str] = frozenset()) -> list[dict]:
    out = []
    for doc, score in ranked:
        if doc["pid"] in banned:
            stats["source_article_removed"] += 1
            continue
        if leak_ratio(question, doc["text"]) >= LEAK_RATIO:
            stats["leaked_removed"] += 1
            stats.setdefault("leaked_pids", []).append(doc["pid"])
            continue
        out.append({"pid": doc["pid"], "source": doc["source"], "title": doc.get("title", ""),
                    "text": doc["text"], "score": round(float(score), 6)})
        if len(out) == n:
            break
    return out


def retrieve(questions: list[dict], queries: dict[str, dict], corpora: list[Corpus],
             embedder: Embedder | None, pubmed: PubMed | None, pubmedqa: bool = False,
             per_source: int = PER_SOURCE) -> tuple[list[dict], dict]:
    texts = [build_query(q, **{k: queries.get(q["id"], {}).get(k) for k in ("rewrite", "hyde")}) for q in questions]
    qvecs = embedder.queries(texts) if embedder is not None else None
    rows = [{"id": q["id"], "passages": []} for q in questions]
    stats: dict = {}
    for corpus in corpora:
        st = stats[corpus.name] = {"returned": 0, "leaked_removed": 0, "source_article_removed": 0}
        for row, q, cands in zip(rows, questions, corpus.candidates(texts, qvecs)):
            kept = keep_top(q["question"], [(corpus.docs[i], s) for i, s in cands], per_source, st)
            row["passages"].extend(kept)
            st["returned"] += len(kept)
    if pubmed is not None:
        st = stats["pubmed"] = {"returned": 0, "leaked_removed": 0, "source_article_removed": 0,
                                "no_hits": 0}
        vecs = qvecs if qvecs is not None else [None] * len(rows)
        for n, (row, q, qvec) in enumerate(zip(rows, questions, vecs), 1):
            if n % 100 == 0:
                pubmed.save()
            term = queries.get(q["id"], {}).get("rewrite") or q["question"]
            hits = pubmed.fetch(pubmed.search(term))
            if not hits:
                st["no_hits"] += 1
                continue
            docs = [{"pid": f"pubmed:{p}", "source": "pubmed", **a} for p, a in hits.items()]
            if embedder is not None:
                sims = embedder.passages([index_text(d) for d in docs]).astype(np.float32) @ qvec.astype(np.float32)
                ranked = sorted(zip(docs, sims), key=lambda x: -x[1])
            else:
                ranked = [(d, 1.0 / (RRF_K + r)) for r, d in enumerate(docs, 1)]
            banned = {f"pubmed:{source_pmid(q['id'])}"} if pubmedqa else set()
            kept = keep_top(q["question"], ranked, per_source, st, banned)
            row["passages"].extend(kept)
            st["returned"] += len(kept)
        pubmed.save()
    return rows, stats


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    from . import corpora as C

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="chunk a corpus and index it")
    b.add_argument("corpus", choices=CORPORA)
    b.add_argument("--raw", type=Path, required=True)
    b.add_argument("--dense", action="store_true", help="also embed (textbooks, statpearls)")
    b.add_argument("--device")
    b.add_argument("--model", default=DENSE_MODEL)
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--limit", type=int, help="first N passages only (smoke test)")
    b.add_argument("--root", type=Path, default=INDEX_DIR)
    g = sub.add_parser("queries", help="rewrite the questions and draft HyDE answers with the LLM")
    g.add_argument("--set", required=True, help="one or more sets, comma-separated")
    g.add_argument("--config", default="configs/claims.yaml")
    g.add_argument("--backend", choices=["vllm", "ollama"])
    g.add_argument("--limit", type=int)
    g.add_argument("--shard", default="0/1", help="i/n: every n-th question from i, one process per GPU")
    r = sub.add_parser("retrieve", help="retrieve passages for an evaluation set")
    r.add_argument("--set", required=True, help="reads data/processed/questions_<set>.jsonl")
    r.add_argument("--questions", type=Path, help="override the questions file")
    r.add_argument("--queries", type=Path, help="jsonl {id, rewrite, hyde} from the LLM")
    r.add_argument("--corpora", default=",".join(CORPORA))
    r.add_argument("--no-pubmed", action="store_true")
    r.add_argument("--device")
    r.add_argument("--model", default=DENSE_MODEL)
    r.add_argument("--root", type=Path, default=INDEX_DIR)
    r.add_argument("--limit", type=int)
    a = ap.parse_args()

    if a.cmd == "build":
        loaders = {"textbooks": C.load_textbooks, "statpearls": C.load_statpearls, "wikipedia": C.load_wikipedia}
        docs = loaders[a.corpus](a.raw)
        if a.limit:
            docs = (d for i, d in zip(range(a.limit), docs))
        emb = Embedder(a.model, a.device, a.batch_size) if a.dense else None
        print(json.dumps(build_corpus(a.corpus, docs, a.root, emb)))
        return

    if a.cmd == "queries":
        from .llm import build_llm, load_config

        i, n = map(int, a.shard.split("/"))
        part = f"_s{i}" if n > 1 else ""
        llm = build_llm(load_config(a.config), backend_override=a.backend,
                        cache_path=f"results/cache/queries{part}.jsonl")
        for name in a.set.split(","):                    # several sets, so the model is loaded once
            questions = read_jsonl(PROCESSED / f"questions_{name}.jsonl")[: a.limit][i::n]
            out = PROCESSED / f"queries_{name}{part}.jsonl"
            write_jsonl(out, make_queries(questions, llm_generate(llm)))
            print(f"{out}: {len(questions)} questions", flush=True)
        return

    qpath = a.questions or PROCESSED / f"questions_{a.set}.jsonl"
    questions = read_jsonl(qpath)[: a.limit]
    queries = {d["id"]: d for d in read_jsonl(a.queries)} if a.queries else {}
    missing = [q["id"] for q in questions if q["id"] not in queries]
    if a.queries and missing:
        raise SystemExit(f"{a.queries}: no query for {len(missing)} questions, e.g. {missing[:3]}")
    names = [n for n in a.corpora.split(",") if n]
    corpora = [Corpus(n, a.root) for n in names]
    need_dense = any(c.dense is not None for c in corpora) or not a.no_pubmed
    emb = Embedder(a.model, a.device) if need_dense else None
    pubmed = None if a.no_pubmed else PubMed()
    rows, stats = retrieve(questions, queries, corpora, emb, pubmed, pubmedqa=a.set.startswith("pubmedqa"))
    out = PROCESSED / f"passages_{a.set}.jsonl"
    write_jsonl(out, rows)
    stats = {"questions": len(rows), "query": "rewrite+options+hyde" if queries else "question+options",
             "mean_passages": round(sum(len(r["passages"]) for r in rows) / max(len(rows), 1), 2), **stats}
    for s in stats.values():
        if isinstance(s, dict) and "leaked_pids" in s:
            s["leaked_pids"] = sorted(set(s["leaked_pids"]))
    path = Path("results/retrieval_stats.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    allstats = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allstats[a.set] = stats
    path.write_text(json.dumps(allstats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out, json.dumps({k: v for k, v in stats.items()}, ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
