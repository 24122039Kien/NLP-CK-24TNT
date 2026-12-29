"""Local claim graph (paper, section 3.2): nodes are merged entities, edges are claims."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .io import Claim


def normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip(" \t\n.,;:\"'").lower()


def is_numeric(name: str) -> bool:
    """More than half of the characters are digits (paper, Appendix A.4)."""
    chars = [c for c in name if not c.isspace()]
    return bool(chars) and sum(c.isdigit() for c in chars) > len(chars) / 2


def merge_entities(names: Sequence[str], vectors: np.ndarray, threshold: float = 0.8) -> dict[str, int]:
    """Entity name -> node id, by average-linkage clustering (UPGMA) of the embeddings.

    Two clusters merge while their average cosine similarity is at least `threshold`.
    Mostly numeric names never merge: their embeddings are close whatever they measure.
    """
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("names must be unique")
    node = {n: i for i, n in enumerate(names)}
    words = [i for i, n in enumerate(names) if not is_numeric(n)]
    if len(words) > 1:
        v = np.asarray(vectors, dtype=np.float64)[words]
        v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
        dist = np.clip(1.0 - v @ v.T, 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        labels = fcluster(linkage(squareform(dist, checks=False), "average"), 1.0 - threshold + 1e-9, "distance")
        first: dict[int, int] = {}
        for i, label in zip(words, labels):
            node[names[i]] = first.setdefault(int(label), i)
    return node


class ClaimGraph:
    """Claims are the edges, so distances are between claims: one hop = one shared entity."""

    def __init__(self, claims: Sequence[Claim], node: dict[str, int], scores: Sequence[float]) -> None:
        if len(claims) != len(scores):
            raise ValueError("one score per claim is needed")
        self.claims = list(claims)
        self.scores = [float(s) for s in scores]
        self.ends = [(node[normalize_entity(c.subj)], node[normalize_entity(c.obj)]) for c in claims]
        self.at_node: dict[int, list[int]] = defaultdict(list)
        for i, ends in enumerate(self.ends):
            for n in set(ends):
                self.at_node[n].append(i)

    def neighbours(self, i: int) -> list[int]:
        """Claims one hop away, best relevance first."""
        found = {j for n in self.ends[i] for j in self.at_node[n]} - {i}
        return sorted(found, key=lambda j: (-self.scores[j], j))

    def layers(self, root: int, max_layers: int | None = None, max_claims: int | None = None) -> list[list[int]]:
        """[[root], claims at 1 hop, claims at 2 hops, ...] (paper, Definition 1).

        `max_claims` counts the claims around the root. Near layers are filled first and, inside a
        layer, the most relevant claims. Only kept claims are expanded, so every kept claim of
        layer i touches a kept claim of layer i-1.
        """
        layers, seen, room = [[root]], {root}, float("inf") if max_claims is None else max_claims
        while layers[-1] and room > 0 and (max_layers is None or len(layers) <= max_layers):
            found = {j for i in layers[-1] for j in self.neighbours(i)} - seen
            kept = sorted(found, key=lambda j: (-self.scores[j], j))
            kept = kept if room == float("inf") else kept[: int(room)]
            seen.update(found)      # a dropped claim must not come back at a wrong distance
            room -= len(kept)
            layers.append(kept)
        return [layer for layer in layers if layer]

    def components(self) -> list[list[int]]:
        out, seen = [], set()
        for i in range(len(self.claims)):
            if i not in seen:
                part = [j for layer in self.layers(i) for j in layer]
                seen.update(part)
                out.append(sorted(part))
        return out

    def stats(self) -> dict:
        """Structure of the graph; `cross_doc_entities` is what makes multi-document links possible."""
        if not self.claims:
            return {"claims": 0, "entities": 0, "components": 0, "largest_component": 0.0,
                    "cross_doc_entities": 0.0, "passages": 0}
        parts = self.components()
        cross = sum(len({self.claims[i].pid for i in at}) > 1 for at in self.at_node.values())
        return {"claims": len(self.claims), "entities": len(self.at_node), "components": len(parts),
                "largest_component": round(max(map(len, parts)) / len(self.claims), 4),
                "cross_doc_entities": round(cross / len(self.at_node), 4),
                "passages": len({c.pid for c in self.claims})}
