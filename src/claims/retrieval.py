"""Retrieval (paper Section 3 and Appendix A.1; plan 2.2 and 2.3).

    python -m claims.retrieval build textbooks --raw data/raw/corpora/textbooks/chunk
    python -m claims.retrieval queries  --split mmlu_val mmlu_test --shard 0/2
    python -m claims.retrieval retrieve --split mmlu_val mmlu_test

The query is the rewritten question, the options and a HyDE answer with its explanation. Each corpus
gives three passages:

    textbooks, statpearls   BM25 and dense vectors, fused with Reciprocal Rank Fusion
    wikipedia               BM25
    pubmed                  PubMed search on the rewritten question; its abstracts are then ranked by
                            dense similarity to the full query (the paper calls the GLKB dense API)

A passage that holds half of the question's word 8-grams is dropped, and PubMedQA never gets back the
article its question was written from. Texts over `max_words` and a text the question already has are
skipped too. All four are counted in results/retrieval_stats.json.
"""

from __future__ import annotations

import argparse
from http.client import IncompleteRead
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import corpora as C
from . import prompts, translation
from .io import (PROCESSED, RESULTS, ROOT, append_jsonl, load_config, load_questions, parse_shard, read_jsonl,
                 read_shards, shard_name)

# bm25s uses JAX when it is installed, as on Kaggle, and JAX then reserves 75% of the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

INDEX_DIR = ROOT / "data" / "indexes"
PUBMED_CACHE = ROOT / "data" / "raw" / "corpora" / "pubmed"
LOADERS = {"textbooks": C.load_textbooks, "statpearls": C.load_statpearls, "wikipedia": C.load_wikipedia}
DENSE = ("textbooks", "statpearls")         # Appendix A.1: Simple Wikipedia is searched with BM25 only
BGE_QUERY = "Represent this sentence for searching relevant passages: "     # bge v1.5 model card

_WORD = re.compile(r"\w+")
_SOURCE = re.compile(r"(?:\b(?:in|from)\s+)?(?:\bmedical\s+)?\b(?:textbooks?|pubmed)\b(?:\s+(?:and|or)\b)?", re.IGNORECASE)


# --- queries -----------------------------------------------------------------------------------

def clean_rewrite(raw: str) -> str:
    """First line of the answer. In 8% of the validation questions the model repeats the sources named in the
    prompt ("... in medical textbooks and PubMed"), which would then be searched for, so they are cut."""
    line = next((ln for ln in raw.splitlines() if ln.strip()), "")
    return re.sub(r"\s+", " ", _SOURCE.sub(" ", line)).strip(" .,;:\"'")


def make_queries(questions: list[dict], engine, opt: dict) -> list[dict]:
    rewrites = engine.generate([prompts.rewrite(q["question"], q["options"]) for q in questions], opt["rewrite_tokens"])
    answers = engine.generate([prompts.hyde(q["question"], q["options"]) for q in questions], opt["hyde_tokens"])
    return [{"id": q["id"], "rewrite": clean_rewrite(rewrite) or q["question"], "hyde": answer.strip()}
            for q, rewrite, answer in zip(questions, rewrites, answers)]


def full_query(question: dict, query: dict | None) -> str:
    """Rewritten question, options, candidate answer. Without `query`: the question and its options."""
    query = query or {}
    parts = [query.get("rewrite") or question["question"], prompts.option_lines(question["options"]), query.get("hyde")]
    return "\n".join(p for p in parts if p)


# --- leakage -----------------------------------------------------------------------------------

def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def leak_ratio(question: str, text: str, n: int) -> float:
    """Share of the question's word n-grams found in `text`; 0 for a question shorter than n words."""
    q = ngrams(question, n)
    return len(q & ngrams(text, n)) / len(q) if q else 0.0


def source_pmid(question_id: str) -> str:
    """The PubMed id of the article a PubMedQA question comes from; it is the question's id. A wrong id
    would silently switch the leakage filter off, so it is an error."""
    m = re.search(r"(?<!\d)(\d{6,8})$", str(question_id))
    if not m:
        raise ValueError(f"PubMedQA id {question_id!r} does not end with a PubMed id")
    return m.group(1)


# --- indexes -----------------------------------------------------------------------------------

def index_text(doc: dict) -> str:
    """Title and text, like MedRAG's `contents`: what both retrievers see."""
    title = doc.get("title", "")
    return doc["text"] if not title else f"{title}{'' if title[-1] in '.?!' else '.'} {doc['text']}"


def rrf(rankings: Sequence[Sequence[int]], k: int) -> list[int]:
    """Reciprocal Rank Fusion: documents by the sum of 1 / (k + rank)."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def _tokenize(texts: list[str], **kw):
    import bm25s
    import Stemmer

    return bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False, **kw)


def dense_search(matrix: np.ndarray, queries: np.ndarray, k: int, block: int = 65536) -> list[list[int]]:
    """Exact inner-product search in blocks, on the GPU when there is one."""
    import torch

    device, dtype = ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)
    q = torch.from_numpy(np.ascontiguousarray(queries)).to(device, dtype)
    scores, ids = [], []
    for start in range(0, len(matrix), block):
        part = torch.from_numpy(np.array(matrix[start:start + block])).to(device, dtype)
        top = (q @ part.T).topk(min(k, len(part)), dim=1)
        scores.append(top.values)
        ids.append(top.indices + start)
    all_scores, all_ids = torch.cat(scores, 1), torch.cat(ids, 1)
    best = all_scores.topk(min(k, all_scores.shape[1]), dim=1).indices
    return all_ids.gather(1, best).cpu().tolist()


def build_corpus(name: str, docs: Iterable[dict], engine=None, root: Path = INDEX_DIR) -> dict:
    """Write docs.jsonl, bm25/ and, with an engine, dense.npy (float16 unit vectors)."""
    import bm25s

    folder = Path(root) / name
    start = time.time()
    n = C.write_docs(folder / "docs.jsonl", docs)
    texts = [index_text(d) for d in C.read_docs(folder / "docs.jsonl")]
    bm25 = bm25s.BM25()
    bm25.index(_tokenize(texts), show_progress=False)
    bm25.save(str(folder / "bm25"), show_progress=False)
    words = [len(t.split()) for t in texts]
    meta = {"passages": n, "mean_words": round(float(np.mean(words)), 1), "max_words": max(words),
            "bm25_seconds": round(time.time() - start, 1)}
    if engine is not None:
        start = time.time()
        np.save(folder / "dense.npy", engine.embed(texts).astype(np.float16))
        meta |= {"dense_model": engine.cfg["models"]["embedding"], "dense_seconds": round(time.time() - start, 1)}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


class Corpus:
    def __init__(self, name: str, root: Path = INDEX_DIR) -> None:
        import bm25s

        folder = Path(root) / name
        self.name = name
        self.docs = C.read_docs(folder / "docs.jsonl")
        self.bm25 = bm25s.BM25.load(str(folder / "bm25"), mmap=True, show_progress=False)
        self.dense = np.load(folder / "dense.npy", mmap_mode="r") if (folder / "dense.npy").exists() else None
        if name in DENSE and self.dense is None:
            print(f"warning: {name} has no dense.npy, so it is searched with BM25 only", flush=True)
        if self.dense is not None and len(self.dense) != len(self.docs):
            raise ValueError(f"{name}: {len(self.dense)} vectors for {len(self.docs)} passages")

    def search(self, queries: list[str], vectors: np.ndarray | None, k: int, rrf_k: int) -> list[list[dict]]:
        k = min(k, len(self.docs))
        ids, scores = self.bm25.retrieve([t or ["_"] for t in _tokenize(queries, return_ids=False)], k=k,
                                         show_progress=False)
        rankings = [[[int(d) for d, s in zip(row, srow) if s > 0]] for row, srow in zip(ids, scores)]
        if self.dense is not None and vectors is not None:
            for ranking, near in zip(rankings, dense_search(self.dense, vectors, k)):
                ranking.append(near)
        return [[self.docs[i] for i in rrf(ranking, rrf_k)] for ranking in rankings]


# --- PubMed ------------------------------------------------------------------------------------

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
STOP = set("a an the of in on for to and or with without by from as at is are was were be been does do which what "
           "who when where why how most least following this that these those patient patients".split())


def parse_pubmed_xml(xml: str) -> dict[str, dict]:
    """efetch XML -> {pmid: {title, text}}; articles without an abstract are left out."""
    out = {}
    for article in ET.fromstring(xml).iter("PubmedArticle"):
        pmid, title = article.findtext("./MedlineCitation/PMID"), article.find(".//ArticleTitle")
        parts = []
        for ab in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
            body = "".join(ab.itertext()).strip()
            if body:
                parts.append(f"{ab.get('Label')}: {body}" if ab.get("Label") else body)
        if pmid and parts:
            out[pmid] = {"title": C.clean("".join(title.itertext())) if title is not None else "",
                         "text": C.clean(" ".join(parts))}
    return out


def or_query(term: str, limit: int = 12) -> str:
    words = [w for w in _WORD.findall(term.lower()) if w not in STOP and len(w) > 2]
    return " OR ".join(list(dict.fromkeys(words))[:limit])


class PubMed:
    """NCBI E-utilities, at most 3 requests per second (10 with NCBI_API_KEY). Answers are appended to a
    cache, so an interrupted run continues. Requests carry a tool name and no e-mail address."""

    def __init__(self, cache: Path = PUBMED_CACHE, retmax: int = 20, min_hits: int = 5) -> None:
        self.retmax, self.min_hits = retmax, min_hits
        self.files = {"search": Path(cache) / "search.jsonl", "abstracts": Path(cache) / "abstracts.jsonl"}
        self.found = {r["term"]: r["pmids"] for r in self._read("search")}
        self.abstracts = {r["pmid"]: r for r in self._read("abstracts")}
        self.key = os.environ.get("NCBI_API_KEY", "")
        self.gap = 0.11 if self.key else 0.35
        self._lock, self._next = threading.Lock(), 0.0

    def _read(self, name: str) -> list[dict]:
        return read_jsonl(self.files[name]) if self.files[name].exists() else []

    def _get(self, endpoint: str, **params) -> str:
        params |= {"db": "pubmed", "tool": "nlp-ck-24tnt-claims"} | ({"api_key": self.key} if self.key else {})
        url = f"{EUTILS}{endpoint}?{urllib.parse.urlencode(params)}"
        for attempt in range(6):
            with self._lock:                                  # one shared clock for all threads
                at = max(time.monotonic(), self._next)
                self._next = at + self.gap
            time.sleep(max(0.0, at - time.monotonic()))
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return r.read().decode("utf-8")
            except (urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504):
                    raise
                error = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"PubMed did not answer {endpoint}: {error}")

    def _search(self, term: str) -> list[str]:
        """All terms (PubMed's default). When that finds few articles, any term. A PubMedQA question is
        often its article's title, so the first search alone may return only the article we must drop."""
        pmids: list[str] = []
        for query in (term, or_query(term)):
            if query and len(pmids) < self.min_hits:
                data = json.loads(self._get("esearch.fcgi", term=query, retmax=self.retmax, sort="relevance",
                                            retmode="json"), strict=False)
                pmids += [p for p in data["esearchresult"].get("idlist", []) if p not in pmids]
        return pmids[:self.retmax]

    def search(self, terms: Sequence[str]) -> list[list[dict]]:
        """For each term, its articles as passages."""
        todo = [t for t in dict.fromkeys(terms) if t not in self.found]
        with ThreadPoolExecutor(6) as pool:
            for start in range(0, len(todo), 60):
                part = todo[start:start + 60]
                rows = [{"term": t, "pmids": p} for t, p in zip(part, pool.map(self._search, part))]
                append_jsonl(self.files["search"], rows)
                self.found |= {r["term"]: r["pmids"] for r in rows}
        missing = [p for p in dict.fromkeys(p for t in terms for p in self.found[t]) if p not in self.abstracts]
        # Large chunked XML responses were cut off in the VM14K run on Kaggle.
        batch = 50
        for start in range(0, len(missing), batch):
            part = missing[start:start + batch]
            got = parse_pubmed_xml(self._get("efetch.fcgi", id=",".join(part), rettype="abstract", retmode="xml"))
            rows = [{"pmid": p, **got.get(p, {"title": "", "text": ""})} for p in part]
            append_jsonl(self.files["abstracts"], rows)
            self.abstracts |= {r["pmid"]: r for r in rows}
        return [[C.passage("pubmed", p, self.abstracts[p]["title"], self.abstracts[p]["text"])
                 for p in self.found[t] if self.abstracts[p]["text"]] for t in terms]


# --- retrieval ---------------------------------------------------------------------------------

def keep(question: str, ranked: Iterable[dict], opt: dict, stats: dict, banned: str = "") -> list[dict]:
    """The first `per_source` passages that do not leak the question, repeat a text or exceed `max_words`."""
    out: list[dict] = []
    for doc in ranked:
        if len(out) == opt["per_source"]:
            break
        if doc["pid"] == banned:
            stats["source_article_removed"] += 1
        elif leak_ratio(question, index_text(doc), opt["leak_ngram"]) >= opt["leak_ratio"]:
            stats["leaks_removed"].append(doc["pid"])
        elif len(doc["text"].split()) > opt["max_words"]:
            stats["too_long"] += 1
        elif any(doc["text"] == p["text"] for p in out):
            stats["repeated_text"] += 1
        else:
            out.append({**doc, "score": round(1 / (len(out) + 1), 4)})      # rank within its corpus
    stats["returned"] += len(out)
    stats["questions_short"] += len(out) < opt["per_source"]
    return out


def retrieve(split: str, questions: list[dict], queries: dict[str, dict], corpora: Sequence[Corpus], engine,
             pubmed: PubMed | None, opt: dict) -> tuple[list[dict], dict]:
    texts = [full_query(q, queries.get(q["id"])) for q in questions]
    vectors = engine.embed([BGE_QUERY + t for t in texts]) if engine is not None else None
    ranked = {c.name: c.search(texts, vectors, opt["candidates"], opt["rrf_k"]) for c in corpora}
    if pubmed is not None:
        hits = pubmed.search([queries.get(q["id"], {}).get("rewrite") or q["question"] for q in questions])
        if engine is not None:
            docs = {d["pid"]: d for row in hits for d in row}
            where = {pid: i for i, pid in enumerate(docs)}
            matrix = engine.embed([index_text(d) for d in docs.values()]) if docs else None
            hits = [sorted(row, key=lambda d: -float(v @ matrix[where[d["pid"]]])) for row, v in zip(hits, vectors)]
        ranked["pubmed"] = hits
    stats = {name: {"returned": 0, "questions_short": 0, "source_article_removed": 0, "too_long": 0,
                    "repeated_text": 0, "leaks_removed": []}
             for name in ranked}
    rows = []
    for i, q in enumerate(questions):
        banned = f"pubmed:{source_pmid(q['id'])}" if split.startswith("pubmedqa") else ""
        rows.append({"id": q["id"], "passages": [p for name, lists in ranked.items()
                                                 for p in keep(q["question"], lists[i], opt, stats[name], banned)]})
    for s in stats.values():
        s["leaks_removed"] = {"count": len(s["leaks_removed"]), "pids": sorted(set(s["leaks_removed"]))}
    return rows, stats


# --- command line ------------------------------------------------------------------------------

def run_build(args, cfg) -> None:
    from .llm import ModelEngine

    docs = LOADERS[args.corpus](args.raw)
    if args.limit:
        docs = (d for _, d in zip(range(args.limit), docs))
    engine = ModelEngine(cfg, "vllm") if args.corpus in DENSE and not args.bm25_only else None
    print(args.corpus, json.dumps(build_corpus(args.corpus, docs, engine, args.root)), flush=True)


def run_queries(args, cfg) -> None:
    from .llm import ModelEngine

    engine = ModelEngine(cfg, args.backend)
    k, n = parse_shard(args.shard)
    for split in args.split:
        done = {r["id"] for r in read_shards(PROCESSED, f"queries_{split}")}
        questions = load_questions(split)[:args.limit][k::n]
        if split == "vm14k":
            if args.backend != "vllm":
                raise SystemExit("Use vLLM for VM14K to keep laptop translations out of the evaluation cache.")
            questions = translation.english(questions, engine=engine, shard=args.shard,
                                            block=min(args.block, 32), max_tokens=cfg["translation"]["max_new_tokens"])
        todo = [q for q in questions if q["id"] not in done]
        for start in range(0, len(todo), args.block):
            append_jsonl(PROCESSED / shard_name(f"queries_{split}", args.shard),
                         make_queries(todo[start:start + args.block], engine, cfg["retrieval"]))
        print(f"{split} {args.shard}: {len(todo)} queries written", flush=True)


def run_retrieve(args, cfg) -> None:
    from .llm import ModelEngine

    corpora = [Corpus(name, args.root) for name in args.corpora if name != "pubmed"]
    pubmed = PubMed() if "pubmed" in args.corpora else None
    engine = ModelEngine(cfg, "vllm")                     # only its embedding model is loaded
    path = RESULTS / "retrieval_stats.json"
    for split in args.split:
        questions = load_questions(split)[:args.limit]
        if split == "vm14k":
            if not args.limit:
                translation.review_sheet(questions, cfg["seed"], cfg["translation"]["human_check"])
            questions = translation.english(questions)
        queries = {} if args.plain_query else {r["id"]: r for r in read_shards(PROCESSED, f"queries_{split}")}
        lost = [q["id"] for q in questions if q["id"] not in queries]
        if lost and not args.plain_query:
            raise SystemExit(f"{split}: {len(lost)} questions have no query yet (e.g. {lost[:3]}). Run `queries` first.")
        rows, stats = retrieve(split, questions, queries, corpora, engine, pubmed, cfg["retrieval"])
        out = PROCESSED / f"passages_{split}.jsonl"
        out.unlink(missing_ok=True)
        append_jsonl(out, rows)
        report = {"questions": len(rows), "query": "question + options" if args.plain_query else "rewrite + options + HyDE",
                  "mean_passages": round(sum(len(r["passages"]) for r in rows) / len(rows), 2),
                  "distinct_passages": len({p["pid"] for r in rows for p in r["passages"]}), "corpora": stats}
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        path.write_text(json.dumps({**old, split: report}, indent=1) + "\n", encoding="utf-8")
        print(split, json.dumps({k: v for k, v in report.items() if k != "corpora"}), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build", help="chunk and index one corpus")
    b.add_argument("corpus", choices=list(LOADERS))
    b.add_argument("--raw", type=Path, required=True, help="downloaded files of the corpus")
    b.add_argument("--bm25-only", action="store_true")
    q = sub.add_parser("queries", help="rewrite the questions and draft the HyDE answers")
    q.add_argument("--shard", default="0/1", help="k/n: this process does every n-th question")
    q.add_argument("--block", type=int, default=256, help="questions per block (saved after each)")
    q.add_argument("--backend", default="vllm", choices=("vllm", "ollama"))
    r = sub.add_parser("retrieve", help="write passages_<split>.jsonl")
    r.add_argument("--corpora", nargs="+", default=[*LOADERS, "pubmed"], choices=[*LOADERS, "pubmed"])
    r.add_argument("--plain-query", action="store_true", help="no rewrite and no HyDE; to test the indexes only")
    for p in (q, r):
        p.add_argument("--split", nargs="+", required=True)
    for p in (b, r):
        p.add_argument("--root", type=Path, default=INDEX_DIR)
    for p in (b, q, r):
        p.add_argument("--limit", type=int, help="first N passages or questions only")
        p.add_argument("--config", default=str(ROOT / "configs" / "claims.yaml"))
    args = ap.parse_args(argv)
    {"build": run_build, "queries": run_queries, "retrieve": run_retrieve}[args.step](args, load_config(args.config))


if __name__ == "__main__":
    main()
