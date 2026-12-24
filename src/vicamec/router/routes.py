"""Export/import ID-only routes for Kiên and optionally join local B1 results."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..config import load_config
from ..data import read_jsonl, write_jsonl
from ..eval.run import load_split
from ..pipeline import assign_experts
from .mcs import POLICY

ROOT = Path("results/router")
SPLITS = ("vm14k_eval", "cmexam_eval")


def verify_routes(items, config, split):
    rows = list(read_jsonl(Path(config["data"]["processed_dir"]) / f"router_{split}.jsonl"))
    if [x["id"] for x in rows] != [i.id for i in items] or any(x["level"] not in POLICY for x in rows):
        raise ValueError("Router output does not match evaluation ID order or levels")
    plan, levels = assign_experts(items, config, split, None)
    if any(plan[r["id"]] != POLICY[r["level"]] or levels[r["id"]] != r["level"] for r in rows):
        raise ValueError("Pipeline policy mismatch")
    return sum(map(len, plan.values())) / len(items)


def compare_b1(path, items, routes):
    results = list(read_jsonl(path))
    gold = {i.id: i.answer for i in items}
    if len(results) != len(gold) or {r["id"] for r in results} != set(gold):
        raise ValueError("B1 must contain exactly the evaluation IDs")
    groups = {k: [] for k in POLICY}
    for r in results:
        if r["gold"] != gold[r["id"]] or type(r["correct"]) is not bool:
            raise ValueError("Invalid B1 record")
        groups[routes[r["id"]]].append(r["correct"])
    return {k: dict(n=len(v), accuracy=sum(v)/len(v) if v else None) for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Publish only ID and level from a local run")
    ap.add_argument("--b1", type=Path, help="Local VM14K B1 predictions.jsonl")
    args = ap.parse_args()
    config = load_config("configs/full.yaml")
    data = Path(config["data"]["processed_dir"])
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifest.json"
    hashes = {} if args.export else json.loads(manifest.read_text(encoding="utf8"))
    validated = {}
    for split in SPLITS:
        items = load_split(config, split, None)
        digest = hashlib.sha256((data / f"{split}.jsonl").read_bytes()).hexdigest()
        csv_path = ROOT / f"{split}.csv"
        if args.export:
            from ..data.prepare_training import canonical
            canonical(split)
            verify_routes(items, config, split)
            hashes[split] = {"eval": digest}
            rows = list(read_jsonl(data / f"router_{split}.jsonl"))
            with csv_path.open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["id", "level"])
                writer.writerows((r["id"], r["level"]) for r in rows)
            hashes[split]["routes"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        else:
            if hashes[split]["routes"] != hashlib.sha256(csv_path.read_bytes()).hexdigest():
                raise ValueError(f"{split}: unexpected routing CSV")
            if hashes[split]["eval"] != digest:
                raise ValueError(f"{split}: incompatible evaluation data")
            with csv_path.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f))
        if ([r["id"] for r in rows] != [i.id for i in items] or
                any(set(r) != {"id", "level"} or r["level"] not in POLICY for r in rows)):
            raise ValueError(f"Invalid route table for {split}")
        validated[split] = items, rows
    if args.export:
        manifest.write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf8")
    for split, (items, rows) in validated.items():
        if not args.export:
            write_jsonl(data / f"router_{split}.jsonl", rows)
        mean = verify_routes(items, config, split)
        print(split, len(items), dict(Counter(r["level"] for r in rows)), mean)
        if args.b1 and split == "vm14k_eval":
            print(compare_b1(args.b1, items, {r["id"]: r["level"] for r in rows}))


if __name__ == "__main__":
    main()
