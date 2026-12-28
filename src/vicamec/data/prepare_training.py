"""Build training pools only. Never resample or rewrite Kiên's evaluation data."""
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .embeddings import encode, near_duplicates
from .leakage import normalize, ngrams, tokens
from .prepare import clean_cmexam
from .schema import MCQItem, read_jsonl, write_jsonl

RAW = Path("data/raw")
OUT = Path("data/processed")
# Byte-for-byte outputs of prepare_eval.py at b0ff20d, including options and gold.
EXPECTED = {
    "vm14k_eval": "ef92a4526a49da2ab8e01729a047efbf3a3ae5fe7eb25a17d68d3c39204d02e4",
    "cmexam_eval": "7336b5446c87664180541069066c4e5fba7fc394ace7a5ef4003cc54a100bc23",
    "vm14k_pool": "c4bdf803398aa6bd31bdc69d4a6c91375b9a3bb82d3bb6c4822d543ed3c77959",
}


def canonical(name):
    path = OUT / f"{name}.jsonl"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED[name]:
        raise ValueError(f"Missing or incompatible {path}. Run python scripts/prepare_eval.py")
    rows = list(read_jsonl(path))
    if name.endswith("_eval"):
        ids = Path(f"data/splits/{name}.txt").read_text(encoding="utf8").splitlines()
        if ids != [r["id"] for r in rows]:
            raise ValueError(f"Unexpected ID order for {name}")
    return rows


def router_rows(rows, counter):
    seen = set()
    for row in rows:
        key = normalize(row["question"])
        if not key or len(row["options"]) > 5:
            counter["invalid"] += 1
        elif key in seen:
            counter["duplicate"] += 1
        else:
            seen.add(key)
            yield row


def chinese_train(counter):
    items, log = clean_cmexam(list(read_jsonl(RAW / "cmexam/train.json")))
    counter["invalid"] += log.get("drop_multi_answer", 0) + log.get("drop_bad_options", 0)
    counter["duplicate"] += log.get("drop_duplicate", 0)
    for item in items:
        item.id = item.id.replace("cmexam-test-", "cmexam-train-")
        item.source = "CMExam-train"
        yield item.to_dict()


def corpus(counts):
    seen = set()
    for name in ("aqa.parquet", "health.csv", "medical.parquet"):
        if name.endswith(".csv"):
            with (RAW / name).open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        else:
            rows = pq.read_table(RAW / name, columns=["question", "answer"]).to_pylist()
        source = name.split(".")[0]
        for i, row in enumerate(rows, 1):
            q, a = [(row[k] or "").strip() for k in ("question", "answer")]
            key = normalize(q)
            if not key or not a:
                counts[source]["invalid"] += 1
            elif key in seen:
                counts[source]["duplicate"] += 1
            else:
                seen.add(key)
                yield dict(id=f"{source}-{i}", source=source, question=q, answer=a)


def filter_overlap(evaluation, pools, counts):
    """Remove contributing training records when the union covers >=50% of an eval stem."""
    index = defaultdict(list)
    lengths = {}
    exact = set()
    for item in evaluation:
        exact.add(normalize(item.question))
        grams = ngrams(tokens(item.question))
        lengths[item.id] = len(grams)
        for g in grams:
            index[g].append(item.id)
    matches = defaultdict(set)
    contributors = defaultdict(set)
    drop = set()
    for pool, rows in pools.items():
        for row in rows:
            key = pool, row["id"]
            if normalize(row["question"]) in exact:
                drop.add(key)
                counts[row["source"] if pool == "qa" else pool]["exact"] += 1
                continue
            texts = [row["question"]]
            if pool == "qa":
                texts.append(row["answer"])
            for text in texts:
                for gram in ngrams(tokens(text)):
                    for uid in index.get(gram, ()):
                        matches[uid].add(gram)
                        contributors[uid].add(key)
    for uid, grams in matches.items():
        if 2 * len(grams) >= lengths[uid]:
            for key in contributors[uid] - drop:
                pool, rid = key
                counts[rid.split("-")[0] if pool == "qa" else pool]["ngram"] += 1
                drop.add(key)
    for pool, rows in pools.items():
        pools[pool] = [r for r in rows if (pool, r["id"]) not in drop]


# Exclude likely direct contact details, not a full de-identification pass.
CONTACT = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.\w+\b|(?<!\d)(?:\+84|0)[35789](?:[ .-]?\d){8}(?!\d)"
)


def filter_contacts(rows, counts):
    for row in rows:
        if CONTACT.search(row["question"]) or CONTACT.search(row["answer"]):
            counts[row["source"]]["contact"] += 1
        else:
            yield row


def save(fixed, pools, counts):
    for name, rows in pools.items():
        print(name, write_jsonl(OUT / f"{name}.jsonl", rows))
    Path("results").mkdir(exist_ok=True)
    with open("results/data_stats.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "group", "value", "count", "mean_question_chars"])
        for name, rows in {**fixed, **pools}.items():
            groups = defaultdict(list)
            for row in rows:
                length = len(row["question"])
                groups["all", "all"].append(length)
                for field in ("difficulty", "specialty", "source"):
                    if row.get(field):
                        groups[field, row[field]].append(length)
            for (field, value), lengths in sorted(groups.items()):
                writer.writerow([name, field, value, len(lengths), round(sum(lengths)/len(lengths), 2)])
    with open("results/data_filter.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = ["invalid", "duplicate", "exact", "ngram", "cosine", "contact"]
        writer.writerow(["dataset", *fields])
        for name, counter in sorted(counts.items()):
            writer.writerow([name, *(counter[k] for k in fields)])


def main():
    counts = defaultdict(Counter, {name: Counter() for name in ("aqa", "health", "medical")})
    fixed = {name: canonical(name) for name in ("vm14k_eval", "cmexam_eval")}
    evaluation = [MCQItem.from_dict(r) for rows in fixed.values() for r in rows]
    pools = {
        "qa": list(corpus(counts)),
        "router_vi": list(router_rows(canonical("vm14k_pool"), counts["router_vi"])),
        "router_zh": list(router_rows(chinese_train(counts["router_zh"]), counts["router_zh"])),
    }
    filter_overlap(evaluation, pools, counts)
    qa = pools["qa"]
    vectors = encode([i.question for i in evaluation] + [r["question"] for r in qa])
    cut = len(evaluation)
    removed = set(near_duplicates(vectors[:cut], vectors[cut:]))
    for i in removed:
        counts[qa[i]["source"]]["cosine"] += 1
    pools["qa"] = list(filter_contacts(
        (r for i, r in enumerate(qa) if i not in removed), counts))
    for name, rows in pools.items():
        if not rows:
            raise ValueError(f"Empty training pool: {name}")
    save(fixed, pools, counts)


if __name__ == "__main__":
    main()
