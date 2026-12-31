"""English view of VM14K for retrieval, graph construction and the translated S0 control."""

from __future__ import annotations

import json
import random

from . import io, prompts
from .evaluate import write_csv

STEM = "translations_vm14k"


def checked(q, item):
    """Restore source order even when the model reordered the JSON keys. Never import a model label."""
    if not isinstance(item, dict) or not isinstance(item.get("options"), dict) or item["options"].keys() != q["options"].keys():
        raise ValueError(f"{q['id']}: translation changed the option labels")
    fields = [item.get("question"), *item["options"].values()]
    if not all(isinstance(t, str) and t.strip() for t in fields):
        raise ValueError(f"{q['id']}: empty or malformed translation")
    return {"id": q["id"], "question": item["question"].strip(),
            "options": {a: item["options"][a].strip() for a in q["options"]}}


def translate_batch(questions, engine, max_tokens):
    requests = [prompts.translate(q["question"], q["options"]) for q in questions]
    rows = []
    for q, raw in zip(questions, engine.generate(requests, max_tokens), strict=True):
        try:
            item = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            rows.append(checked(q, item))
        except ValueError:
            # Retry as separate fragments so even a malformed JSON reply cannot permute the labels.
            fields = [q["question"], *q["options"].values()]
            # An empty reply keeps the source text: it must not stop a run that has hours of work behind it.
            replies = engine.generate([prompts.translate_field(t) for t in fields], max_tokens)
            stem, *choices = [new.strip() or old for new, old in zip(replies, fields, strict=True)]
            rows.append(checked(q, {"question": stem, "options": dict(zip(q["options"], choices, strict=True))}))
    return rows


def english(questions, *, engine=None, shard="0/1", block=32, max_tokens=None):
    """Only query generation may fill missing translations. Other consumers require the same saved text."""
    saved = {}
    for r in io.read_shards(io.PROCESSED, STEM):
        if saved.setdefault(r["id"], r) != r:
            raise ValueError(f"Conflicting translations for {r['id']}")
    missing = [q for q in questions if q["id"] not in saved]
    if missing and engine is None:
        raise ValueError(f"Missing {len(missing)} translations. Run claims.retrieval queries --split vm14k first.")
    for start in range(0, len(missing), block):
        rows = translate_batch(missing[start:start + block], engine, max_tokens)
        io.append_jsonl(io.PROCESSED / io.shard_name(STEM, shard), rows)
        saved.update((r["id"], r) for r in rows)
    return [{**q, **checked(q, saved[q["id"]])} for q in questions]


def review_rows(questions, seed, n):
    sample = random.Random(seed).sample(questions, n)
    return [{"id": q["id"], "difficulty": q["difficulty"], "vi": q["question"],
             "options_vi": prompts.option_lines(q["options"]), "en": t["question"],
             "options_en": prompts.option_lines(t["options"]), "meaning_error": "", "note": ""}
            for q, t in zip(sample, english(sample), strict=True)]


def review_sheet(questions, seed, n):
    path = io.PROCESSED / "errors" / "vm14k_translation.csv"
    if not path.exists() and len(questions) >= n:
        write_csv(path, review_rows(questions, seed, n))
