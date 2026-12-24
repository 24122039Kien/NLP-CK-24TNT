"""Clean VM14K / CMExam and build the fixed evaluation splits (plan GĐ 1a).

VM14K (AnonymouseV/VM14K, file shuffled0) needs cleaning before sampling: it holds
repeated questions, some of them with contradicting gold answers, placeholder
options ("optionE") and items with a single option. Every rule is counted so the
numbers can go into the report.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict

from .leakage import normalize
from .schema import MCQItem

LETTERS = "ABCDEFGH"
_PLACEHOLDER = re.compile(r"^option[A-Z]$")
_IMAGE = ("hình dưới", "hình bên", "hình sau", "hình ảnh dưới", "hình vẽ")


def norm_option(text: str) -> str:
    """Light normalisation: symbols such as < > + - carry meaning in options."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split()).rstrip(" .;,")


def clean_vm14k(rows: list[dict]) -> tuple[list[MCQItem], dict]:
    """Return (clean items, counts of what each rule removed)."""
    log: Counter = Counter(raw=len(rows))
    kept: list[MCQItem] = []
    for r in rows:
        gold = r["options"][r["answer_index"]].strip()
        opts = [o.strip() for o in r["options"] if not _PLACEHOLDER.match(o.strip())]
        if len(opts) < len(r["options"]):
            log["placeholder_options_stripped"] += 1
        if gold not in opts or len(opts) < 2:
            log["drop_fewer_than_2_options"] += 1
            continue
        if len({norm_option(o) for o in opts}) < len(opts):
            log["drop_repeated_option"] += 1
            continue
        if any(k in r["question"].lower() for k in _IMAGE):
            log["drop_needs_image"] += 1
            continue
        topics = list(r.get("medical_topic") or [])
        kept.append(MCQItem(
            id=r["id"], lang="vi", question=r["question"].strip(),
            options={LETTERS[i]: o for i, o in enumerate(opts)},
            answer=LETTERS[opts.index(gold)],
            specialty=topics[0] if topics else None,
            difficulty=r["difficulty_level"], source="VM14K", meta={"topics": topics}))

    groups: dict = defaultdict(list)
    for it in kept:
        groups[item_key(it)].append(it)
    out = []
    for g in groups.values():
        if len({norm_option(it.options[it.answer]) for it in g}) > 1:
            log["drop_conflicting_gold"] += len(g)
            continue
        log["drop_duplicate"] += len(g) - 1
        out.append(g[0])
    log["clean"] = len(out)
    return out, dict(log)


def item_key(it: MCQItem) -> tuple:
    """Question + unordered options: equal keys mean the same exam item."""
    return normalize(it.question), tuple(sorted(norm_option(o) for o in it.options.values()))


def clean_cmexam(rows: list[dict]) -> tuple[list[MCQItem], dict]:
    """Keep single-answer items; ids are the row position in the test file."""
    log: Counter = Counter(raw=len(rows))
    out, seen = [], set()
    for i, r in enumerate(rows):
        opts = {o["key"]: str(o["value"]).strip() for o in r["Options"]}
        ans = str(r["Answer"]).strip()
        if len(ans) != 1 or ans not in opts:
            log["drop_multi_answer"] += 1
            continue
        if len(opts) < 2 or any(not v for v in opts.values()) or len(set(opts.values())) < len(opts):
            log["drop_bad_options"] += 1
            continue
        it = MCQItem(id=f"cmexam-test-{i}", lang="zh", question=str(r["Question"]).strip(),
                     options=opts, answer=ans, source="CMExam-test")
        if item_key(it) in seen:
            log["drop_duplicate"] += 1
            continue
        seen.add(item_key(it))
        out.append(it)
    log["clean"] = len(out)
    return out, dict(log)


def stratified_sample(items: list[MCQItem], n: int, seed: int = 42) -> list[MCQItem]:
    """Proportional by difficulty; within a difficulty, evenly spread over specialties.

    Quotas use largest remainders, so they sum to exactly n. Within a stratum the
    items are shuffled, ordered by specialty and picked at a regular step
    (systematic sampling), which keeps specialty shares close to the population.
    """
    if n > len(items):
        raise ValueError(f"asked for {n} items, only {len(items)} available")
    rng = random.Random(seed)
    strata: dict = defaultdict(list)
    for it in sorted(items, key=lambda x: x.id):
        strata[it.difficulty].append(it)
    exact = {d: n * len(v) / len(items) for d, v in strata.items()}
    quota = {d: int(x) for d, x in exact.items()}
    for d in sorted(exact, key=lambda d: (quota[d] - exact[d], str(d)))[: n - sum(quota.values())]:
        quota[d] += 1
    picked = []
    for d in sorted(strata, key=str):
        pool = strata[d][:]
        rng.shuffle(pool)
        pool.sort(key=lambda x: str(x.specialty))
        k = quota[d]
        if k:
            step = len(pool) / k
            start = rng.random() * step
            picked += [pool[min(len(pool) - 1, int(start + i * step))] for i in range(k)]
    rng.shuffle(picked)
    return picked


def holdout_pool(items: list[MCQItem], evaluation: list[MCQItem]) -> list[MCQItem]:
    """Items usable for router labelling: not in the eval set and sharing no question text."""
    ids = {it.id for it in evaluation}
    questions = {normalize(it.question) for it in evaluation}
    return [it for it in items if it.id not in ids and normalize(it.question) not in questions]
