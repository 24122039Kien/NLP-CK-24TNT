"""Build fixed evaluation sets and clean training pools from pinned snapshots."""
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .embeddings import encode, near_duplicates
from .leakage import normalize, ngrams, tokens
from .schema import MCQItem, read_jsonl, write_jsonl

RAW = Path("data/raw")
OUT = Path("data/processed")
SEED = 42


def mcqs(rows, source, counts):
    seen = set()
    for number, row in enumerate(rows, 1):
        if source == "vm14k":
            q = row["question"].strip()
            choices = row["options"]
            answer = row["answer"]
            uid = row["id"]
            topics = row["medical_topic"]
            extra = dict(specialty=topics[0], difficulty=row["difficulty_level"],
                         meta={"topics": topics})
            lang = "vi"
        else:
            q = row["Question"].strip()
            choices = [o["value"] for o in row["Options"]]
            answer = row["Answer"]
            uid = f"{source}-{number}"
            extra = {}
            lang = "zh"
        letters = "ABCDE"[:len(choices)]
        key = normalize(q)
        if (not key or not 2 <= len(choices) <= 5 or len(answer) != 1
                or answer not in letters or not all(c and c.strip() for c in choices)
                or (lang == "vi" and row["answer_index"] != letters.index(answer))
                or (lang == "zh" and [o["key"] for o in row["Options"]] != list(letters))):
            counts["invalid"] += 1
            continue
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        yield MCQItem(uid, lang, q, dict(zip(letters, map(str.strip, choices))),
                      answer, source=source.split("-")[0], **extra)


def sample(items, size, stratify=False):
    if size > len(items):
        raise ValueError(f"Only {len(items)} eligible items for {size} requested")
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for item in items:
        groups[(item.difficulty, item.specialty) if stratify else ()].append(item)
    # Largest remainders allocate exactly size seats, including small strata.
    quotas = {k: divmod(size * len(v), len(items)) for k, v in groups.items()}
    ranked = sorted(groups, key=lambda k: -quotas[k][1])
    bonus = set(ranked[:size - sum(q for q, _ in quotas.values())])
    chosen = []
    for k, group in groups.items():
        chosen.extend(rng.sample(group, quotas[k][0] + int(k in bonus)))
    rng.shuffle(chosen)
    return chosen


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


def save(vi, zh, pools, counts):
    splits = Path("data/splits")
    splits.mkdir(parents=True, exist_ok=True)
    for name, items in (("vm14k_eval", vi), ("cmexam_eval", zh)):
        ids = "".join(i.id + "\n" for i in items)
        file = splits / f"{name}.txt"
        if file.exists() and file.read_text(encoding="utf8") != ids:
            raise ValueError(f"Unexpected split change: {file}")
        file.write_text(ids, encoding="utf8", newline="\n")
        pools[name] = [i.to_dict() for i in items]
    for name, rows in pools.items():
        print(name, write_jsonl(OUT / f"{name}.jsonl", rows))
    Path("results").mkdir(exist_ok=True)
    with open("results/data_stats.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "group", "value", "count", "mean_question_chars"])
        for name, rows in pools.items():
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
        fields = ["invalid", "duplicate", "reserved", "exact", "ngram", "cosine", "contact"]
        writer.writerow(["dataset", *fields])
        for name, counter in sorted(counts.items()):
            writer.writerow([name, *(counter[k] for k in fields)])


def main():
    counts = defaultdict(Counter)
    vi = sample(list(mcqs(read_jsonl(RAW / "vm.jsonl"), "vm14k", counts["vm14k_eval"])), 1000, True)
    zh = sample(list(mcqs(read_jsonl(RAW / "test.json"), "cmexam-test", counts["cmexam_eval"])), 500)
    reserved = {i.id for i in vi}
    train = pq.read_table(RAW / "train.parquet").to_pylist()
    pools = {"qa": list(corpus(counts)), "router_vi": [], "router_zh": []}
    for item in mcqs(train, "vm14k", counts["router_vi"]):
        if item.id in reserved:
            counts["router_vi"]["reserved"] += 1
        else:
            pools["router_vi"].append(item.to_dict())
    pools["router_zh"] = [i.to_dict() for i in mcqs(
        read_jsonl(RAW / "train.json"), "cmexam-train", counts["router_zh"])]
    evaluation = vi + zh
    filter_overlap(evaluation, pools, counts)
    qa = pools["qa"]
    vectors = encode([i.question for i in evaluation] + [r["question"] for r in qa])
    cut = len(evaluation)
    removed = set(near_duplicates(vectors[:cut], vectors[cut:]))
    for i in removed:
        counts[qa[i]["source"]]["cosine"] += 1
    pools["qa"] = list(filter_contacts(
        (r for i, r in enumerate(qa) if i not in removed), counts))
    save(vi, zh, pools, counts)


if __name__ == "__main__":
    main()
