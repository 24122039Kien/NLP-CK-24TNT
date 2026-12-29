import copy

import numpy as np
import pytest

from claims.io import Claim, load_config
from claims.steps import Embed, Generate, Rank, run_all
from claims.summary import build_contexts, fit, unique_claims

CFG = load_config()


class FakeEngine:
    """Deterministic models: a summary lists the claim ids it was given; relevance is read from the text."""

    def __init__(self):
        self.batches = []

    def generate(self, prompts, max_tokens):
        self.batches.append(("generate", len(prompts)))
        out = []
        for p in prompts:
            if "claim to contextualize is:" in p:
                context, claim = p.split("The claim to contextualize is:")
                out.append(f"S({ids(claim.split('Maintain')[0])}|{ids(context)})")
            else:
                out.append("T " + p.split("Main Claim:")[-1].split("\n")[0] if "Main Claim" in p else "short")
        return out

    def rank(self, pairs):
        self.batches.append(("rank", len(pairs)))
        return [float(t.split("#")[1].split()[0]) if "#" in t else 0.0 for _, t in pairs]

    def embed(self, texts):
        self.batches.append(("embed", len(texts)))
        vocabulary = sorted(set(texts))
        return np.eye(len(vocabulary))[[vocabulary.index(t) for t in texts]]

    def count_tokens(self, text):
        return len(text.split())


def ids(text):
    return "".join(w for w in text.replace("|", " ").replace("(", " ").replace(")", " ").split() if w.startswith("k"))


def claim(name, a, b, score, pid="p"):
    return Claim(name, pid, f"{name} #{score}", a, "r", b)


QUESTION = {"id": "q", "question": "Which fibre fatigues first?", "options": {"A": "I", "B": "IIx"}}
# k1 -a- k2 -b- k3 -c- k4, and k9 alone
CHAIN = [claim("k1", "s", "a", 9, "p1"), claim("k2", "a", "b", 5, "p1"), claim("k3", "b", "c", 3, "p2"),
         claim("k4", "c", "d", 2, "p3"), claim("k9", "x", "y", 1, "p4")]
PASSAGES = [{"pid": "p1", "text": "low #1"}, {"pid": "p2", "text": "high #7"}]


def build(claims=CHAIN, passages=PASSAGES, cfg=CFG, engine=None, **kw):
    engine = engine or FakeEngine()
    return run_all({"q": build_contexts(QUESTION, passages, claims, cfg, engine.count_tokens, **kw)}, engine)["q"]


def test_passages_and_claims_are_ranked():
    out = build()
    assert out["S1"]["context"] == "[1] high #7\n\n[2] low #1"
    assert out["S2"]["context"].startswith("[1] k1 #9\n\n[2] k2 #5")


def test_layerwise_summary_runs_from_the_outside_in():
    out = build()
    # k4 is the outermost claim (no call), k3 sees k4, k2 sees the summary of k3, k1 sees that of k2.
    s4 = out["S4"]
    assert s4["context"].startswith("[1] S(k1|k2k3k4)")
    assert s4["roots"][0] == "k1" and s4["layers"][0] == 3
    assert s4["claims_kept"][0] == s4["claims_connected"][0] == 4
    assert s4["passages_kept"][0] == 3


def test_neighbours_of_a_better_claim_are_dropped():
    out = build()
    # order k1, k2, k3, k4, k9: k2 touches k1; k3 does not touch k1; k4 touches k3; k9 is alone
    assert out["S4"]["roots"] == ["k1", "k3", "k9"]


def test_isolated_claim_costs_no_summary_call():
    out = build([claim("k9", "x", "y", 1)])
    assert out["S4"]["context"] == "[1] k9 #1" and out["S4"]["calls"] == 1       # only the trial summary


def test_semantic_neighbourhood_uses_similarity_not_links():
    # orthogonal embeddings: no claim is similar to another, so S3 keeps the bare claims
    out = build()
    assert out["S3"]["context"] == "[1] k1 #9\n\n[2] k3 #3\n\n[3] k9 #1"


def test_cap_is_reported():
    cfg = copy.deepcopy(CFG)
    cfg["summary"].update(max_layers=1)
    s4 = build(cfg=cfg)["S4"]
    assert s4["layers"][0] == 1 and s4["claims_kept"][0] == 2 and s4["claims_connected"][0] == 4


def test_no_claims_gives_empty_contexts():
    out = build(claims=[])
    assert out["S4"]["context"] == out["S2"]["context"] == "" and out["S1"]["n_used"] == 2


def test_long_context_is_compressed_and_terminates():
    cfg = copy.deepcopy(CFG)
    cfg["summary"].update(compress_tokens=6)
    hub = [claim("k0", "hub", "z", 99)] + [claim(f"k{i}", "hub", f"e{i}", i) for i in range(1, 9)]
    out = build(hub, cfg=cfg)
    assert out["S4"]["calls"] > 10 and out["S4"]["context"]


def test_fit_respects_the_budget_and_order():
    count = lambda t: len(t.split())
    assert fit(["a b", "c d e", "f"], 3, count) == ("[1] a b", 2, 1)      # "f" may not jump the queue
    assert fit(["a b c d"], 3, count)[2] == 1                              # the first text is always kept
    assert fit([], 3, count) == ("", 0, 0)


def test_unique_claims():
    rows = [claim("k1", "a", "b", 1), claim("k1", "a", "c", 1), claim("k2", "", "b", 1)]
    assert len(unique_claims(rows)) == 1


def test_questions_share_batches():
    engine = FakeEngine()
    tasks = {i: build_contexts(QUESTION, PASSAGES, CHAIN, CFG, engine.count_tokens) for i in range(5)}
    out = run_all(tasks, engine)
    alone = build()
    assert all(out[i] == alone for i in range(5))
    single = FakeEngine()
    build(engine=single)
    assert len(engine.batches) == len(single.batches)       # same number of model batches for 5 questions as for 1


def test_wrong_result_count_is_an_error():
    class Broken(FakeEngine):
        def rank(self, pairs):
            return [0.0]
    with pytest.raises(RuntimeError):
        build(engine=Broken())


def test_run_all_mixes_request_types():
    def a():
        x = yield Generate(["Main Claim: k1\n"], 5)
        y = yield Embed(["u", "v"])
        return x, len(y)

    def b():
        return (yield Rank("q", ["#3"]))

    def c():
        return "nothing"
        yield

    assert run_all({"a": a(), "b": b(), "c": c()}, FakeEngine()) == {"a": (["T  k1"], 2), "b": [3.0], "c": "nothing"}
