import numpy as np
import pytest

from claims.graph import ClaimGraph, is_numeric, merge_entities, normalize_entity
from claims.io import Claim


def chain(*pairs, scores=None):
    claims = [Claim(f"c{i}", f"p{i}", f"{a} -> {b}", a, "r", b) for i, (a, b) in enumerate(pairs)]
    names = sorted({x for p in pairs for x in p})
    return ClaimGraph(claims, {n: i for i, n in enumerate(names)}, scores or [0.0] * len(claims))


def test_merge_uses_average_linkage():
    # a-b are 0.9 similar. c is 0.85 to b but 0.55 to a: average 0.70, so c stays apart at 0.8
    # (single linkage would merge all three).
    sim = np.array([[1, .9, .55], [.9, 1, .85], [.55, .85, 1]])
    vectors = np.linalg.cholesky(sim + 1e-9 * np.eye(3))
    node = merge_entities(["a", "b", "c"], vectors, 0.8)
    assert node["a"] == node["b"] != node["c"]
    assert len(set(merge_entities(["a", "b", "c"], vectors, 0.65).values())) == 1


def test_numeric_entities_never_merge():
    assert is_numeric("15 mg") is False      # 2 digits of 4 characters: not more than half
    assert is_numeric("150 mg") and is_numeric("15%")
    same = np.ones((3, 4))
    node = merge_entities(["15%", "150%", "mmhg"], same, 0.8)
    assert len(set(node.values())) == 3


def test_merge_edge_cases():
    assert merge_entities([], np.zeros((0, 4))) == {}
    assert merge_entities(["x"], np.ones((1, 4))) == {"x": 0}
    with pytest.raises(ValueError):
        merge_entities(["x", "x"], np.ones((2, 4)))


def test_normalize():
    assert normalize_entity("  Type  IIx\nfibers. ") == "type iix fibers"


def test_layers_are_hop_distances():
    g = chain(("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("x", "y"))
    assert g.layers(0) == [[0], [1], [2], [3]]
    assert g.layers(1) == [[1], [0, 2], [3]]
    assert g.layers(0, max_layers=2) == [[0], [1], [2]]
    assert g.layers(4) == [[4]]
    assert g.components() == [[0, 1, 2, 3], [4]]


def test_layers_with_a_cycle_visit_each_claim_once():
    g = chain(("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"))
    flat = [i for layer in g.layers(0) for i in layer]
    assert sorted(flat) == [0, 1, 2, 3] and len(set(flat)) == 4
    assert g.layers(0) == [[0], [1, 2], [3]]


def test_claim_cap_keeps_the_most_relevant_and_connected():
    g = chain(("a", "b"), ("b", "c"), ("b", "d"), ("d", "e"), ("c", "f"), scores=[0, 1, 5, 2, 9])
    # room for two: both of layer 1. Room for one: claim 2 (score 5), then nothing deeper.
    assert g.layers(0, max_claims=2) == [[0], [2, 1]]
    assert g.layers(0, max_claims=1) == [[0], [2]]
    assert g.layers(0, max_claims=0) == [[0]]


def test_dropped_claim_does_not_reappear_further_out():
    # 1 and 2 are both one hop from 0 and touch each other through c
    g = chain(("a", "b"), ("b", "c"), ("b", "c"), ("c", "d"), scores=[0, 5, 1, 0])
    layers = g.layers(0, max_claims=2)
    assert layers == [[0], [1, 2]]
    assert g.layers(0, max_claims=1) == [[0], [1]]


def test_parallel_edges_and_self_loop():
    g = chain(("a", "b"), ("a", "b"), ("b", "b"))
    assert g.neighbours(0) == [1, 2] and g.neighbours(2) == [0, 1]


def test_stats():
    g = chain(("a", "b"), ("b", "c"), ("x", "y"))
    s = g.stats()
    assert (s["claims"], s["entities"], s["components"], s["passages"]) == (3, 5, 2, 3)
    assert s["cross_doc_entities"] == 0.2      # only b is seen in two passages
    assert ClaimGraph([], {}, []).stats()["claims"] == 0
