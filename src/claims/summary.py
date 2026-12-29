"""Contexts of the systems S1-S4, all built from the same passages (paper, sections 3.2-3.3).

    S1  passages, best first                                  (paper: HyDE, Table 13)
    S2  claims, best first                                    (paper: Claim, Table 13)
    S3  one summary per claim of interest + similar claims    (paper: semantic communities, Table 5)
    S4  one layerwise graph summary per claim of interest     (CLAIMS)

S3 and S4 share the claims of interest, the summary prompt, the claim cap and the order of the
summaries. The only difference is which claims surround a claim of interest and in how many
steps they are summarised.
"""

from __future__ import annotations

from math import ceil
from typing import Callable, Sequence

import numpy as np
from sklearn.cluster import KMeans

from . import prompts
from .graph import ClaimGraph, merge_entities, normalize_entity
from .io import Claim
from .steps import Embed, Generate, Rank, Task

SYSTEMS = ("S1", "S2", "S3", "S4")


def ranking_query(question: str, options: dict[str, str]) -> str:
    """The options are part of the query: many exam questions say nothing specific without them."""
    return question + "\n" + "; ".join(options.values())


def unique_claims(claims: Sequence[Claim]) -> list[Claim]:
    """Drop claims with an empty field or a text already seen."""
    out, seen = [], set()
    for c in claims:
        key = normalize_entity(c.text)
        if key and normalize_entity(c.subj) and normalize_entity(c.obj) and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def fit(texts: Sequence[str], max_tokens: int, count: Callable[[str], int]) -> tuple[str, int, int]:
    """Join texts in order while they fit the budget -> (context, tokens, texts used).

    A text that does not fit ends the context, so a lower-ranked one never replaces it. The first
    text is always kept.
    """
    used, tokens = [], 0
    for text in texts:
        n = count(text)
        if used and tokens + n > max_tokens:
            break
        used.append(text)
        tokens += n
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(used, 1)), tokens, len(used)


def build_contexts(question: dict, passages: Sequence[dict], claims: Sequence[Claim], cfg: dict,
                   count: Callable[[str], int], systems: Sequence[str] = SYSTEMS) -> Task:
    """Task for one question. Returns {system: {context, n_tokens, n_used, ...}, "graph": stats}."""
    budget, opt = cfg["context"]["max_tokens"], cfg["summary"]
    query = ranking_query(question["question"], question["options"])
    out: dict = {}

    def pack(texts: Sequence[str], **extra) -> dict:
        context, tokens, used = fit(texts, budget, count)
        return {"context": context, "n_tokens": tokens, "n_used": used, "n_available": len(texts), **extra}

    if "S1" in systems:
        scores = yield Rank(query, [p["text"] for p in passages])
        order = sorted(range(len(passages)), key=lambda i: (-scores[i], i))
        out["S1"] = pack([passages[i]["text"] for i in order])

    claims = unique_claims(claims)
    if not claims or not set(systems) & {"S2", "S3", "S4"}:
        out.update({s: pack([]) for s in systems if s != "S1"})
        return out

    scores = yield Rank(query, [c.text for c in claims])
    by_score = sorted(range(len(claims)), key=lambda i: (-scores[i], i))
    if "S2" in systems:
        out["S2"] = pack([claims[i].text for i in by_score])
    if not set(systems) & {"S3", "S4"}:
        return out

    names = sorted({normalize_entity(x) for c in claims for x in (c.subj, c.obj)})
    graph = ClaimGraph(claims, merge_entities(names, (yield Embed(names)), cfg["graph"]["merge_threshold"]), scores)
    out["graph"] = graph.stats()
    roots, n_test = yield from claims_of_interest(graph, by_score[: opt["n_interest"]], question["question"], query, opt)

    if "S3" in systems:
        vectors = yield Embed([c.text for c in claims])
        summaries, calls = yield from semantic_summaries(graph, vectors, roots, opt, count)
        out["S3"] = pack(summaries, calls=calls + n_test)
    if "S4" in systems:
        summaries, info = yield from layerwise_summaries(graph, roots, opt, count)
        out["S4"] = pack(summaries, **{**info, "calls": info["calls"] + n_test})
    return out


def claims_of_interest(graph: ClaimGraph, top: Sequence[int], question: str, query: str, opt: dict) -> Task:
    """Re-rank the top claims by a trial summary of their 1-hop neighbourhood, then drop every
    claim that touches a better one. Returns (claims of interest, model calls)."""
    trial = yield Generate([prompts.test_summary(question, graph.claims[i].text,
                                                 [graph.claims[j].text for j in graph.neighbours(i)[: opt["max_claims"]]])
                            for i in top], opt["max_new_tokens"])
    scores = yield Rank(query, trial)
    kept: list[int] = []
    for _, i in sorted(zip(scores, top), key=lambda x: (-x[0], x[1])):
        if not set(graph.neighbours(i)) & set(kept):
            kept.append(i)
    return kept, len(top)


def semantic_summaries(graph: ClaimGraph, vectors: np.ndarray, roots: Sequence[int], opt: dict,
                       count: Callable[[str], int]) -> Task:
    """S3: summarise each claim of interest with the claims whose cosine similarity is above the threshold."""
    vectors = np.asarray(vectors)
    groups = {}
    for r in roots:
        sim = vectors @ vectors[r]
        near = [int(j) for j in np.argsort(-sim, kind="stable") if j != r and sim[j] > opt["semantic_threshold"]]
        groups[r] = [graph.claims[j].text for j in near[: opt["max_claims"]]]
    return (yield from _summarise({r: (graph.claims[r].text, groups[r]) for r in roots}, opt, count))


def layerwise_summaries(graph: ClaimGraph, roots: Sequence[int], opt: dict, count: Callable[[str], int]) -> Task:
    """S4: from the outermost layer inwards, each claim is summarised with the summaries of the claims
    it touches one layer further out. A claim with nothing further out stands for itself."""
    layers = {r: graph.layers(r, opt["max_layers"], opt["max_claims"]) for r in roots}
    text: dict[tuple[int, int], str] = {}       # (root, claim) -> its current summary
    calls = 0
    for depth in range(max(map(len, layers.values()), default=0) - 1, -1, -1):
        jobs = {}
        for r in roots:
            outer = set(layers[r][depth + 1]) if depth + 1 < len(layers[r]) else set()
            for i in layers[r][depth] if depth < len(layers[r]) else []:
                jobs[(r, i)] = (graph.claims[i].text, [text[(r, j)] for j in graph.neighbours(i) if j in outer])
        summaries, n = yield from _summarise(jobs, opt, count)
        text.update(zip(jobs, summaries))
        calls += n
    whole = {r: sum(map(len, graph.layers(r))) for r in roots}
    kept = {r: sum(map(len, layers[r])) for r in roots}
    info = {"calls": calls, "roots": [graph.claims[r].cid for r in roots],
            "layers": [len(layers[r]) - 1 for r in roots],
            "claims_kept": [kept[r] for r in roots], "claims_connected": [whole[r] for r in roots],
            "passages_kept": [len({graph.claims[i].pid for layer in layers[r] for i in layer}) for r in roots]}
    return [text[(r, r)] for r in roots], info


def _summarise(jobs: dict, opt: dict, count: Callable[[str], int]) -> Task:
    """{key: (claim, context texts)} -> (one text per job, model calls). No context: the claim itself."""
    context = {k: list(texts) for k, (_, texts) in jobs.items() if texts}
    calls = yield from _compress(context, opt, count)
    keys = list(context)
    answers = (yield Generate([prompts.layer_summary(jobs[k][0], context[k]) for k in keys],
                              opt["max_new_tokens"])) if keys else []
    done = dict(zip(keys, answers))
    return [(done.get(k) or "").strip() or claim for k, (claim, _) in jobs.items()], calls + len(keys)


def _compress(context: dict, opt: dict, count: Callable[[str], int]) -> Task:
    """Shorten, in place, every context above `compress_tokens`: KMeans clusters of the texts, one summary
    per cluster, repeated until it fits (paper, Appendix A.5). Returns the number of model calls."""
    calls = 0
    while True:
        size = {k: sum(count(t) for t in texts) for k, texts in context.items()}
        long = [k for k in context if size[k] > opt["compress_tokens"] and len(context[k]) > 1]
        if not long:
            return calls
        vectors = yield Embed([t for k in long for t in context[k]])
        prompts_, owner, start = [], [], 0
        for k in long:
            texts, v = context[k], np.asarray(vectors[start:start + len(context[k])])
            start += len(texts)
            # always fewer clusters than texts, so the loop ends
            n = min(ceil(size[k] / opt["compress_tokens"]), len(texts) - 1)
            labels = KMeans(n, n_init=3, random_state=0).fit_predict(v)
            context[k] = []
            for label in dict.fromkeys(labels.tolist()):
                members = [t for t, x in zip(texts, labels) if x == label]
                if len(members) == 1:
                    context[k].append(members[0])
                else:
                    prompts_.append(prompts.compress(members))
                    owner.append(k)
        for k, summary in zip(owner, (yield Generate(prompts_, opt["max_new_tokens"]))):
            context[k].append(summary.strip())
        calls += len(prompts_)
