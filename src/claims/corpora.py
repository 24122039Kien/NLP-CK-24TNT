"""The local retrieval corpora of CLAIMS (paper App. A.1), as one passage per line.

Every corpus is written to data/indexes/<name>/docs.jsonl with lines {pid, source, title, text}.
`pid` is "<name>:<id>" and stays fixed, because the claim file of the next step is keyed by it.

- textbooks: the 125,847 MedRAG snippets (18 USMLE textbooks, at most 1,000 characters each).
  The paper re-chunked the books into 1,000 tokens; we keep MedRAG's chunks (plan 2.2).
- statpearls: NCBI Bookshelf NBK430685, chunked like MedRAG's src/data/statpearls.py (one
  paragraph per snippet, headings as title, short paragraphs and lists merged up to 1,000 characters).
- wikipedia: Simple English Wikipedia 20231101, chunked into about 1,000 tokens with 200 tokens of
  overlap, at sentence boundaries, as LlamaIndex's SentenceSplitter does in the paper.

PubMed is searched online (retrieval.PubMed), so it has no file here.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path

# One token of the paper's splitter is about 0.75 English words.
WIKI_CHUNK_WORDS = 750
WIKI_OVERLAP_WORDS = 150
MIN_WORDS, MAX_WORDS = 5, 750      # StatPearls snippets outside this range are dropped or split

_SPACE = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def clean(text: str) -> str:
    """Drop control characters and collapse whitespace (the paper removes special characters)."""
    return _SPACE.sub(" ", _CONTROL.sub(" ", text)).strip()


def passage(source: str, local_id: str, title: str, text: str) -> dict:
    return {"pid": f"{source}:{local_id}", "source": source, "title": clean(title), "text": clean(text)}


def write_docs(path: Path, docs: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            if d["text"]:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                n += 1
    return n


def read_docs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# --- textbooks -------------------------------------------------------------------------------

def load_textbooks(chunk_dir: Path) -> Iterator[dict]:
    """MedRAG/textbooks: chunk/<book>.jsonl with {id, title, content}."""
    for path in sorted(Path(chunk_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                yield passage("textbooks", d["id"], d["title"].replace("_", " "), d["content"])


# --- StatPearls ------------------------------------------------------------------------------
# Port of MedRAG's src/data/statpearls.py (NCBI, public domain), so our snippets match theirs.

def _text(el: ET.Element) -> str:
    out = (el.text or "").strip()
    for child in el:
        part = _text(child)
        if part:
            out += (" " if out else "") + part
        if child.tail and child.tail.strip():
            out += (" " if out else "") + child.tail.strip()
    return out.strip()


def _is_subtitle(el: ET.Element) -> bool:
    kids = list(el)
    return (el.tag == "p" and len(kids) == 1 and kids[0].tag == "bold"
            and not (kids[0].tail and kids[0].tail.strip()))


def statpearls_snippets(nxml: Path) -> list[dict]:
    """Snippets of one StatPearls article: {id, title, content} as in MedRAG."""
    name = Path(nxml).stem
    root = ET.parse(nxml).getroot()
    title_el = root.find(".//title")
    title = (title_el.text or "").strip() if title_el is not None else name
    out: list[dict] = []
    j = 0
    for sec in root.findall(".//sec"):
        sec_title_el = sec.find("./title")
        sec_title = _text(sec_title_el) if sec_title_el is not None else ""
        prefix = " -- ".join([title, sec_title])
        last: dict | None = None          # the snippet a short paragraph may still be merged into
        prev: ET.Element | None = None
        for ch in sec:
            if _is_subtitle(ch):
                last = None
                prefix = " -- ".join(prefix.split(" -- ")[:2] + [_text(ch)])
            elif ch.tag == "p":
                cur = _text(ch)
                if len(cur) < 200 and last is not None and len(last["content"] + cur) < 1000:
                    last["content"] = " ".join([last["content"], cur])
                else:
                    last = {"id": f"{name}_{j}", "title": prefix, "content": cur}
                    out.append(last)
                    j += 1
            elif ch.tag == "list":
                items = [_text(c) for c in ch]
                joined = " ".join(items)
                if last is not None and len(joined + last["content"]) < 1000:
                    last["content"] = " ".join([last["content"]] + items)
                elif len(joined) < 1000:
                    last = {"id": f"{name}_{j}", "title": prefix, "content": joined}
                    out.append(last)
                    j += 1
                else:
                    last = None
                    for item in items:
                        out.append({"id": f"{name}_{j}", "title": prefix, "content": item})
                        j += 1
                if prev is not None and _is_subtitle(prev):
                    prefix = " -- ".join([title, sec_title])
            prev = ch
    return out


def load_statpearls(nxml_dir: Path) -> Iterator[dict]:
    """MedRAG's snippets, minus the "Review Questions" link of every article and snippets too short to
    hold a claim ("Sacrum"). The few longer than a passage may be (App. A.1: 1,024 tokens) are split."""
    for path in sorted(Path(nxml_dir).rglob("*.nxml")):
        for s in statpearls_snippets(path):
            n = len(s["content"].split())
            if n < MIN_WORDS or " -- Review Questions" in s["title"]:
                continue
            if n <= MAX_WORDS:
                yield passage("statpearls", s["id"], s["title"], s["content"])
            else:
                for k, part in enumerate(chunk_words(s["content"], MAX_WORDS, 0)):
                    yield passage("statpearls", f"{s['id']}.{k}", s["title"], part)


# --- Simple Wikipedia ------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            out.extend(s.strip() for s in _SENTENCE_END.split(para) if s.strip())
    return out


def chunk_words(text: str, size: int = WIKI_CHUNK_WORDS, overlap: int = WIKI_OVERLAP_WORDS) -> list[str]:
    """Pack whole sentences into chunks of at most `size` words; each chunk repeats about `overlap`
    words of the previous one. A sentence longer than `size` is cut by words."""
    sents: list[list[str]] = []
    for s in split_sentences(text):
        words = s.split()
        for i in range(0, len(words), size):
            sents.append(words[i:i + size])
    chunks: list[list[str]] = []
    cur: list[list[str]] = []
    n = 0
    for s in sents:
        if cur and n + len(s) > size:
            chunks.append([w for x in cur for w in x])
            keep: list[list[str]] = []      # carry whole sentences back as overlap
            m = 0
            for x in reversed(cur):
                if m + len(x) > overlap:
                    break
                keep.insert(0, x)
                m += len(x)
            cur, n = keep, m
        cur.append(s)
        n += len(s)
    if cur:                                 # always holds a sentence the last chunk did not have
        chunks.append([w for x in cur for w in x])
    return [" ".join(c) for c in chunks]


def load_wikipedia(parquet: Path) -> Iterator[dict]:
    """wikimedia/wikipedia 20231101.simple: rows {id, url, title, text}."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(parquet)
    for batch in table.iter_batches(columns=["id", "title", "text"], batch_size=2000):
        for row in batch.to_pylist():
            for k, chunk in enumerate(chunk_words(row["text"])):
                yield passage("wikipedia", f"{row['id']}_{k}", row["title"], chunk)
