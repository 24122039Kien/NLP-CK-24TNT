"""Build the five evaluation files from pinned public sources. Run python -m claims.data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .io import PROCESSED, ROOT, load_config

SUBJECTS = {"anatomy": 135, "clinical_knowledge": 265, "college_biology": 144, "college_medicine": 173,
            "medical_genetics": 100, "professional_medicine": 272}
HF = "https://huggingface.co/datasets"
MMLU = f"{HF}/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe"
SOURCES = {
    f"{subject}_{part}.parquet": f"{MMLU}/{subject}/{part}-00000-of-00001.parquet"
    for subject in SUBJECTS for part in ("validation", "test")
}
SOURCES.update({
    "pubmedqa.parquet": f"{HF}/qiaojin/PubMedQA/resolve/9001f2853fb87cab8d220904e0de81ac6973b318/"
                        "pqa_labeled/train-00000-of-00001.parquet",
    "test_ground_truth.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/"
                              "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data/test_ground_truth.json",
    "medqa.jsonl": f"{HF}/GBaker/MedQA-USMLE-4-options/resolve/0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18/"
                   "phrases_no_exclude_test.jsonl",
    "vm14k.jsonl": f"{HF}/AnonymouseV/VM14K/resolve/f0c2a5372d91922620fdfb541fdb3cd284523e67/"
                   "tests/data-processed-shuffled0.jsonl",
})
RAW = ROOT / "data" / "raw" / "claims"
SPLITS = ROOT / "data" / "splits"


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        path = folder / name
        if path.exists():
            return
        with requests.Session() as s:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            s.mount("https://", HTTPAdapter(max_retries=retry))
            response = s.get(SOURCES[name], timeout=90)
            response.raise_for_status()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(response.content)
            tmp.replace(path)
            print("Downloaded", name, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, SOURCES))


LETTERS = "ABCDEFGHIJ"
DECISIONS = ["yes", "no", "maybe"]
PLACEHOLDERS = {"option" + letter.lower() for letter in LETTERS}


def question(qid, text, choices, answer, subject, **extra):
    options = dict(zip(LETTERS, (s.strip() for s in choices)))
    if not (2 <= len(choices) <= len(LETTERS) and text.strip() and all(options.values()) and answer in options):
        raise ValueError(f"{qid}: invalid question, choices or label")
    return dict(id=qid, question=text.strip(), options=options, answer=answer, subject=subject, **extra)


def signature(q):
    """Match stems with the same choices even when their order differs."""
    def norm(s):
        return " ".join(s.casefold().split())
    return norm(q["question"]), tuple(sorted(norm(s) for s in q["options"].values()))


def pubmed(rows, gold):
    by_id = {str(r["pubid"]): r for r in rows}
    if len(by_id) != len(rows) or gold.keys() - by_id.keys():
        raise ValueError("Missing or duplicate PubMed IDs")
    result = []
    for pmid, label in gold.items():
        if by_id[pmid]["final_decision"] != label:
            raise ValueError(f"PubMedQA label mismatch for {pmid}")
        result.append(question(pmid, by_id[pmid]["question"], DECISIONS, LETTERS[DECISIONS.index(label)], "pubmedqa"))
    return result


_KEY_IN_STEM = re.compile(r"[;:\s]*\[\{'content'.*$", re.DOTALL)
_LABEL = re.compile(r"^\[?[A-J]\]?\s*[.:)]+\s*(?=[^\W\d_a-z])")
_LETTER = r"(?<![\w'’-])[A-J](?![\w'’])"
_CITES_OPTION = re.compile(rf"{_LETTER}\s*(?:[,+&/;-]|và|hoặc|đúng|sai|đều)\s*(?:{_LETTER}|đúng|sai)|"
                           r"(?i:\b(?:câu|đáp án|ý|phương án|cả))\s+[A-J]{1,4}(?!\w)")


def vm_clean(q):
    """Repair scraping faults of the source. Applied after sampling, so it never changes which IDs are drawn.

    1. Some stems end with the raw answer record, e.g. "...;[{'content': 'b. Sai', 'isCorrect': True}]", which
       gives the key away. 2. Some options keep an old label ("D. Siêu âm"). 3. Options such as "A và B đúng" cite
       other options by letter: `fixed_order` tells the answer step not to shuffle them."""
    options = {a: _LABEL.sub("", t) for a, t in q["options"].items()}
    out = {**q, "question": _KEY_IN_STEM.sub("", q["question"]).strip(), "options": options}
    if "isCorrect" in str(out):
        raise ValueError(f"{q['id']}: the answer key is still in the text")
    if any(_CITES_OPTION.search(t) for t in options.values()):
        out["fixed_order"] = True
    return out


def vm_sample(rows, size, seed):
    """Largest-remainder quotas from the original difficulty distribution, then sample valid unique items."""
    counts = Counter(r["difficulty_level"] for r in rows)
    quotas = {d: n * size // len(rows) for d, n in counts.items()}
    order = sorted(counts, key=lambda d: (-(counts[d] * size % len(rows)), d))
    for d in order[:size - sum(quotas.values())]:
        quotas[d] += 1
    seen, pools, skipped = set(), defaultdict(list), Counter()
    for r in rows:
        options = [" ".join(s.casefold().split()) for s in r["options"]]
        if len(options) < 2 or not all(options) or not r["question"].strip():
            skipped["missing"] += 1
            continue
        if PLACEHOLDERS.intersection(options):
            skipped["placeholder"] += 1
            continue
        if len(set(options)) != len(options):
            skipped["repeated choice"] += 1
            continue
        q = question(r["id"], r["question"], r["options"], r["answer"],
                     ", ".join(r["medical_topic"]) or "vm14k", difficulty=r["difficulty_level"])
        if LETTERS.index(q["answer"]) != r["answer_index"]:
            raise ValueError(f"VM14K label mismatch for {q['id']}")
        key = signature(q)
        if key in seen:
            skipped["repeated item"] += 1
            continue
        seen.add(key)
        pools[q["difficulty"]].append(q)
    rng = random.Random(seed)
    sample = [q for d in sorted(quotas) for q in rng.sample(pools[d], quotas[d])]
    rng.shuffle(sample)
    sample = [vm_clean(q) for q in sample]
    print("VM14K options in fixed order:", sum("fixed_order" in q for q in sample))
    print("VM14K exclusions:", dict(skipped), "eligible:", len(seen), "sample:", quotas)
    return sample


def build(folder, seed):
    import pyarrow.parquet as pq

    def read(name, n):
        path = folder / name
        if path.suffix == ".parquet":
            rows = pq.read_table(path).to_pylist()
        else:
            with path.open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != n:
            raise ValueError(f"{name}: expected {n} rows, got {len(rows)}")
        return rows

    sets = {}
    for split, part, sizes in (("mmlu_val", "validation", [14, 29, 16, 22, 11, 31]),
                               ("mmlu_test", "test", SUBJECTS.values())):
        sets[split] = []
        for subject, n in zip(SUBJECTS, sizes, strict=True):
            for i, r in enumerate(read(f"{subject}_{part}.parquet", n)):
                if r["subject"] != subject or r["answer"] not in range(4) or len(r["choices"]) != 4:
                    raise ValueError(f"Invalid MMLU row {subject}/{part}/{i}")
                sets[split].append(question(f"{split}:{subject}:{i}", r["question"], r["choices"],
                                            LETTERS[r["answer"]], subject))
    gold = json.loads((folder / "test_ground_truth.json").read_bytes())
    if Counter(gold.values()) != {"yes": 276, "no": 169, "maybe": 55}:
        raise ValueError("Unexpected official PubMedQA test distribution")
    sets["pubmedqa"] = pubmed(read("pubmedqa.parquet", 1000), gold)
    medqa = read("medqa.jsonl", 1273)
    sets["medqa"] = []
    for i in random.Random(seed).sample(range(len(medqa)), 500):
        r = medqa[i]
        if r["options"][r["answer_idx"]] != r["answer"]:
            raise ValueError(f"MedQA label mismatch for row {i}")
        sets["medqa"].append(question(f"medqa:{i}", r["question"], [r["options"][a] for a in "ABCD"],
                                      r["answer_idx"], "medqa"))
    sets["vm14k"] = vm_sample(read("vm14k.jsonl", 12488), 500, seed)
    return sets


def export(sets, splits, processed, freeze=False):
    # Check every lock before writing any output. Even --freeze cannot replace existing IDs.
    ids = {s: [q["id"] for q in rows] for s, rows in sets.items()}
    all_ids = [i for group in ids.values() for i in group]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate question ID")
    test = {signature(q) for q in sets["mmlu_test"]}
    ids["mmlu_val_overlap"] = [q["id"] for q in sets["mmlu_val"] if signature(q) in test]
    # Row numbers alone cannot detect reordered source files or corrected answer keys.
    contents = {s: "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in rows).encode("utf-8")
                for s, rows in sets.items()}
    ids["checksums"] = [f"{hashlib.sha256(data).hexdigest()}  questions_{s}.jsonl" for s, data in contents.items()]
    for name, values in ids.items():
        path = splits / f"{name}.txt"
        if not path.exists() and freeze:
            continue
        if not path.exists() or path.read_text(encoding="utf-8").splitlines() != values:
            raise ValueError(f"{path}: missing or changed split lock")
    splits.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    for name, values in ids.items():
        path = splits / f"{name}.txt"
        if not path.exists():
            path.write_text("".join(i + "\n" for i in values), encoding="utf-8", newline="\n")
        if name in sets:
            out = processed / f"questions_{name}.jsonl"
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(contents[name])
            tmp.replace(out)
        print(f"{name}: {len(values)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use existing files in data/raw/claims")
    parser.add_argument("--freeze", action="store_true", help="Initialize missing ID files once")
    args = parser.parse_args()
    if not args.offline:
        download(RAW)
    export(build(RAW, load_config()["seed"]), SPLITS, PROCESSED, args.freeze)


if __name__ == "__main__":
    main()
