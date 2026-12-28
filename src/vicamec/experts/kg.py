"""KG expert (CAMEC §3.3.3): entity linking -> radius-1 subgraph -> text (<= 30 edges).

Vietnamese KG: triples extracted by an LLM API from ViMedAQA / ViHealthQA documents,
relations: trieu_chung, nguyen_nhan, xet_nghiem, dieu_tri, thuoc, bien_chung,
chuyen_khoa, phong_ngua. Stored with NetworkX (scripts/build_kg.py).
The prompt is already in prompts.py; what the pipeline needs from here is
data/processed/context_kg_<split>.jsonl (format: data/README.md).
"""

from __future__ import annotations


def link_entities(question: str):
    raise NotImplementedError("GĐ 3b — [P]")


def subgraph_text(entities, radius: int = 1, max_edges: int = 30) -> str:
    raise NotImplementedError("GĐ 3b — [P]")
