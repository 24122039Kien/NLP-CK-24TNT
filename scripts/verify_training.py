"""Audit the generated files on disk against Kiên's split and the eval loader."""
import csv
import json
from pathlib import Path

from vicamec.data import MCQItem, read_jsonl
from vicamec.data.leakage import ngrams, normalize, tokens
from vicamec.data.prepare_training import OUT, canonical
from vicamec.eval.run import load_split


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    cfg = {"data": {"processed_dir": str(OUT)}}
    stats = json.loads(Path("results/data_stats.json").read_text(encoding="utf8"))
    with open("results/data_stats.csv", encoding="utf8") as f:
        totals = {r["dataset"]: int(r["count"]) for r in csv.DictReader(f) if r["group"] == "all"}
    evaluation = []
    for name in ("vm14k_eval", "cmexam_eval"):
        rows = canonical(name)
        loaded = load_split(cfg, name, None)
        require([x.to_dict() for x in loaded] == rows, f"{name}: loader mismatch")
        require(len(rows) == stats[name]["n"] == totals[name], f"{name}: count mismatch")
        evaluation.extend(loaded)
    ids = {x.id for x in evaluation}
    require(len(ids) == 1500 == len(evaluation), "Invalid evaluation IDs")
    stems = {normalize(x.question) for x in evaluation}
    queries = [ngrams(tokens(x.question)) for x in evaluation]
    wanted = set().union(*queries)
    hits = set()
    allowed = {r["id"]: r for r in canonical("vm14k_pool")}
    zh = list(read_jsonl("data/raw/cmexam/train.json"))
    for name in ("router_vi", "router_zh", "qa"):
        seen = set()
        for r in read_jsonl(OUT / f"{name}.jsonl"):
            uid, key = r["id"], normalize(r["question"])
            require(uid not in ids and key not in stems, f"{name}: leakage at {uid}")
            require(key and key not in seen, f"{name}: duplicate or blank at {uid}")
            ids.add(uid)
            seen.add(key)
            if name != "qa":
                MCQItem.from_dict(r)
            if name == "router_vi":
                require(allowed.get(uid) == r, f"Outside VM14K pool: {uid}")
            elif name == "router_zh":
                require(uid.startswith("cmexam-train-"), f"Invalid training ID: {uid}")
                src = zh[int(uid.removeprefix("cmexam-train-"))]
                require(src["Question"].strip() == r["question"] and
                        src["Answer"].strip() == r["answer"] and
                        {o["key"]: o["value"].strip() for o in src["Options"]} == r["options"],
                        f"CMExam source mismatch at {uid}")
            for field in (("question", "answer") if name == "qa" else ("question",)):
                hits.update(wanted.intersection(ngrams(tokens(r[field]))))
        require(len(seen) == totals[name] > 0, f"{name}: count mismatch")
        print(name, len(seen), "unique, no eval ID or normalized question overlap")
    flagged = sum(bool(q) and 2 * len(q & hits) >= len(q) for q in queries)
    require(not flagged, f"{flagged} evaluation questions at or above 50% 8-gram overlap")
    print("Verified 1,500 evaluation records. No 8-gram flags.")


if __name__ == "__main__":
    main()
