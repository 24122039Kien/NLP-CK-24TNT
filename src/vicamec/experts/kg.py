"""KG expert (CAMEC §3.3.3): entity linking -> radius-1 subgraph -> text (<= 30 edges).

Graphs (built by scripts/build_kg.py, NetworkX MultiDiGraph, saved as gzipped JSON):
  * kg_vi: triples extracted by an LLM from ViMedAQA disease and drug articles;
  * kg_zh: medical.json of the open-source QASystemOnMedicalKG project.
Both use the relation codes of RELATIONS; the label shown to the model follows the language.

The prompt is in prompts.py. This module writes what the pipeline reads:

    python -m vicamec.experts.kg --split vm14k_eval
    python -m vicamec.experts.kg --split cmexam_eval

-> data/processed/context_kg_<split>.jsonl, one row per question:
   {"id", "context": "Thực thể liên kết: ...\\nbệnh A — triệu chứng — B; C\\n...", "anchors": [...], "n_edges"}
   and graph statistics plus coverage in results/kg_stats.json.

CAMEC leaves entity linking and the radius unspecified (Appendix D.2 only mentions 16 Cypher
templates). Our choices, to be stated in the report:
  * linking = greedy longest match of entity names and aliases, on syllables (vi) or
    characters (zh), over the question *and the options*. A lone Vietnamese syllable is linked
    only if it is a disease name such as "sốt" or "lao" (VI_SINGLE_OK). When nothing matches,
    the nearest entity name by embedding, if its cosine is at least 0.8 and it shares two
    syllables/characters with the words of the question;
  * radius 1, at most 30 edges. Edges that join an entity of the question to an entity of an
    option come first; then the anchors, relations and directions take turns. Specific
    neighbours (low degree) go before hubs such as "sốt", and edges pointing at an anchor come
    one turn late, at most 5 per relation.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Iterable, Sequence

import networkx as nx

from ..data import MCQItem, write_jsonl
from ..data.leakage import normalize

# code: (Vietnamese label, Chinese label). The first eight are the plan's relation set; the
# drug relations follow CAMEC's "contraindication links"; the food ones exist only in kg_zh.
RELATIONS = {
    "trieu_chung": ("triệu chứng", "症状"),
    "nguyen_nhan": ("nguyên nhân", "病因"),
    "xet_nghiem": ("xét nghiệm", "检查"),
    "dieu_tri": ("điều trị", "治疗方式"),
    "thuoc": ("thuốc", "药品"),
    "bien_chung": ("biến chứng", "并发症"),
    "chuyen_khoa": ("chuyên khoa", "科室"),
    "phong_ngua": ("phòng ngừa", "预防"),
    "chong_chi_dinh": ("chống chỉ định", "禁忌"),
    "tac_dung_phu": ("tác dụng phụ", "不良反应"),
    "nen_an": ("nên ăn", "宜吃"),
    "kieng_an": ("kiêng ăn", "忌吃"),
}
REL_RANK = {r: i for i, r in enumerate(RELATIONS)}
# type of the tail entity of each relation (the head is a disease, or a drug for the drug relations)
TAIL_TYPE = {"trieu_chung": "symptom", "nguyen_nhan": "cause", "xet_nghiem": "check", "dieu_tri": "treatment",
             "thuoc": "drug", "bien_chung": "disease", "chuyen_khoa": "department", "phong_ngua": "prevention",
             "chong_chi_dinh": "condition", "tac_dung_phu": "symptom", "nen_an": "food", "kieng_an": "food"}
TYPE_RANK = {t: i for i, t in enumerate(("disease", "drug", "symptom", "check", "treatment", "condition",
                                         "department", "cause", "prevention", "food", "other"))}

# Names too generic to identify anything: never used as an alias.
STOP = {
    "vi": {"bệnh", "bệnh nhân", "người bệnh", "thuốc", "điều trị", "xét nghiệm", "triệu chứng", "chẩn đoán",
           "nguyên nhân", "biến chứng", "phòng ngừa", "dấu hiệu", "trẻ", "trẻ em", "người lớn", "người", "phụ nữ",
           "nam", "nữ", "tuổi", "đau", "khám", "bác sĩ", "bệnh viện", "cơ thể", "sức khỏe", "sức khoẻ", "khác",
           "các", "và", "hoặc", "có", "không", "một", "nhiều", "tình trạng", "hội chứng", "rối loạn", "viêm",
           "nhiễm trùng", "ung thư", "u", "phẫu thuật", "nghỉ ngơi", "chế độ ăn", "thay đổi lối sống"},
    "zh": {"疾病", "患者", "病人", "治疗", "检查", "症状", "药物", "药品", "医生", "医院", "手术", "疼痛", "其他",
           "并发症", "病因", "预防", "诊断", "感染", "炎症", "肿瘤", "儿童", "成人", "女性", "男性"},
}
NO_ENTITY = {"vi": "(không tìm thấy thực thể)", "zh": "（未找到相关实体）"}
NO_EDGE = {"vi": "(không có quan hệ nào trong đồ thị)", "zh": "（图谱中没有相关关系）"}
LINKED = {"vi": ("Thực thể liên kết: ", "câu hỏi", "phương án", "gần đúng", "; "),
          "zh": ("关联实体：", "题干", "选项", "近似", "；")}

_SPACE = re.compile(r"\s+")
_EDGE_PUNCT = " \t\n.,;:!?\"'“”‘’-–—·•*。，；：！？、"     # brackets kept: they hold aliases
_PAREN = re.compile(r"[(（]([^()（）]*)[)）]")
# Two spellings of the same syllable: "thuỷ"/"thủy", "khoẻ"/"khỏe", "hoà"/"hòa". In NFD the tone
# mark follows its vowel; move it to the first vowel of a final "oa", "oe", "uy" (not after q).
_TONE_MOVE = re.compile(r"(?<!q)(o)([ae])([\u0300\u0301\u0303\u0309\u0323])(?![a-z])|(?<!q)(u)(y)([\u0300\u0301\u0303\u0309\u0323])(?![a-z])")


def canon_tones(text: str) -> str:
    """Lower-case NFC text with the old tone placement ('thủy', 'khỏe', 'hòa')."""
    nfd = unicodedata.normalize("NFD", text)
    nfd = _TONE_MOVE.sub(lambda m: (m.group(1) + m.group(3) + m.group(2)) if m.group(1)
                         else (m.group(4) + m.group(6) + m.group(5)), nfd)
    return unicodedata.normalize("NFC", nfd)


# ---------------------------------------------------------------------------------------------
# names and aliases
# ---------------------------------------------------------------------------------------------

def norm_name(name: str) -> str:
    """Node id: NFC, lower case, one tone placement, single spaces, no surrounding punctuation."""
    name = canon_tones(unicodedata.normalize("NFC", str(name or "")).lower())
    return _SPACE.sub(" ", name).strip(_EDGE_PUNCT)


def link_key(text: str, lang: str) -> tuple[str, ...]:
    """Units the linker matches on: syllables for Vietnamese, characters for Chinese."""
    norm = normalize(text)
    if lang == "zh":
        return tuple(c for c in norm if not c.isspace())
    return tuple(canon_tones(norm).split())


def strip_parens(name: str) -> str:
    """'đái tháo đường (tiểu đường)' -> 'đái tháo đường' (the whole name if nothing is left)."""
    return norm_name(_PAREN.sub(" ", name)) or norm_name(name)


def name_variants(name: str, lang: str) -> set[str]:
    """'Đái tháo đường (tiểu đường)' -> {'đái tháo đường (tiểu đường)', 'đái tháo đường', 'tiểu đường'};
    'Bệnh Hirschsprung' -> also 'hirschsprung' (only when two syllables or more remain)."""
    base = norm_name(name)
    out = {base} if base else set()
    for inner in _PAREN.findall(base):
        out |= {norm_name(x) for x in re.split(r"[,;/、，]| hay | hoặc ", inner)}
    outer = strip_parens(base)
    out.add(outer)
    if lang == "vi":
        for prefix in ("bệnh ", "chứng "):
            if outer.startswith(prefix) and len(outer[len(prefix):].split()) >= 2:
                out.add(outer[len(prefix):])
    return {x for x in out if x}


def usable_alias(alias: str, lang: str) -> bool:
    key = link_key(alias, lang)
    if not key or alias in STOP[lang] or " ".join(key) in STOP[lang] or "".join(key) in STOP[lang]:
        return False
    if lang == "zh":
        return len(key) >= 2
    return len("".join(key)) >= 2 and len(key) <= 12 and not "".join(key).isdigit()


# A lone Vietnamese syllable is nearly always a common word ("cơ", "yếu", "phổi", "phút"): it stays
# in the graph but is linked only when it is one of these disease or symptom names. Foreign
# single words (drug names, "hiv", "copd") do not look like a Vietnamese syllable and are linked.
VI_SINGLE_OK = {"sốt", "ho", "nôn", "ói", "lao", "tả", "lỵ", "trĩ", "sởi", "hen", "suyễn", "sốc", "ngứa", "ghẻ",
                "lậu", "điếc", "phù", "liệt", "mụn", "nấc", "dại", "gút", "chàm", "chốc", "nhọt", "lẹo", "lác",
                "mù", "câm", "gù"}
# Everyday compounds that contain one of those names ("phù hợp" = suitable, "mô tả" = describe):
# the linker reads them as one unit and links nothing.
VI_NOT_ENTITY = {"phù hợp", "phù sa", "phù du", "phù phiếm", "phù thủy", "phù hiệu", "mạch phù", "phù sác",
                 "tiền liệt", "liệt kê", "liệt sĩ", "phân liệt", "mô tả", "miêu tả", "lao động", "lao xao",
                 "nôn nóng", "nôn nao", "sốt sắng", "dại dột", "mù quáng", "mù chữ"}
# Names that exist as entities but say nothing about a question when they are all it mentions.
LINK_STOP = {"vi": {"virus", "vi rút", "vi khuẩn", "hormone", "hoóc môn", "protein", "enzyme", "tế bào"},
             "zh": {"细菌", "病毒", "激素", "蛋白质", "细胞"}}
_VI_SYLLABLE = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?$")


def _plain(token: str) -> str:
    nfd = unicodedata.normalize("NFD", token.replace("đ", "d"))
    return "".join(c for c in nfd if not unicodedata.combining(c))


def linkable(alias: str, lang: str) -> bool:
    """Whether the linker may match this alias in a question (stricter than usable_alias)."""
    if not usable_alias(alias, lang):
        return False
    key = link_key(alias, lang)
    if ("" if lang == "zh" else " ").join(key) in LINK_STOP[lang]:
        return False
    if lang == "vi" and len(key) == 1:
        tok = key[0]
        return tok in VI_SINGLE_OK if _VI_SYLLABLE.match(_plain(tok)) else len(tok) >= 3
    return True


# ---------------------------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------------------------

def new_graph(lang: str) -> nx.MultiDiGraph:
    return nx.MultiDiGraph(lang=lang, aliases={})


def add_entity(G: nx.MultiDiGraph, name: str, etype: str = "other", aliases: Iterable[str] = ()) -> str | None:
    """Add (or find) an entity; returns its node id, or None for an unusable name.

    A name that is already the alias of a node resolves to that node, so 'tiểu đường' and
    'đái tháo đường' end up as one entity once either one lists the other as an alias.
    """
    lang = G.graph["lang"]
    nid = strip_parens(norm_name(name))
    if not nid or len(nid) > 80 or not usable_alias(nid, lang):
        return None
    amap = G.graph["aliases"]
    nid = amap.get(nid, nid)
    if nid not in G:
        shown = _SPACE.sub(" ", _PAREN.sub(" ", str(name))).strip(_EDGE_PUNCT) or nid
        G.add_node(nid, name=shown, type=etype, aliases=set())
    elif TYPE_RANK.get(etype, 99) < TYPE_RANK.get(G.nodes[nid]["type"], 99):
        G.nodes[nid]["type"] = etype
    for a in name_variants(name, lang) | set(chain.from_iterable(name_variants(x, lang) for x in aliases)):
        if usable_alias(a, lang) and a not in amap:
            amap[a] = nid
            G.nodes[nid]["aliases"].add(a)
    return nid


def merge_entities(G: nx.MultiDiGraph, keep: str, drop: str) -> None:
    """Fold node `drop` into `keep`: its edges, aliases and the better of the two types."""
    if keep == drop or drop not in G:
        return
    for u, v, rel, d in list(G.in_edges(drop, keys=True, data=True)) + list(G.out_edges(drop, keys=True, data=True)):
        u2, v2 = (keep if u == drop else u), (keep if v == drop else v)
        if u2 != v2 and not G.has_edge(u2, v2, key=rel):
            G.add_edge(u2, v2, key=rel, **d)
    if TYPE_RANK.get(G.nodes[drop]["type"], 99) < TYPE_RANK.get(G.nodes[keep]["type"], 99):
        G.nodes[keep]["type"] = G.nodes[drop]["type"]
    amap = G.graph["aliases"]
    for a, nid in amap.items():
        if nid == drop:
            amap[a] = keep
            G.nodes[keep]["aliases"].add(a)
    G.remove_node(drop)


def add_relation(G: nx.MultiDiGraph, head: str, rel: str, tail: str, tail_type: str | None = None,
                 source: str = "") -> bool:
    """head is a node id; tail a name (added if new). Duplicate (head, rel, tail) edges are skipped."""
    if rel not in RELATIONS:
        raise ValueError(f"unknown relation {rel!r}")
    t = add_entity(G, tail, tail_type or TAIL_TYPE[rel])
    if t is None or t == head or G.has_edge(head, t, key=rel):
        return False
    G.add_edge(head, t, key=rel, rel=rel, source=source)
    return True


def save_graph(G: nx.MultiDiGraph, path: str | Path) -> None:
    """Plain JSON (gzip when the name ends in .gz), not pickle: the files travel between team
    members through Kaggle datasets, and loading a pickle can run code."""
    data = {"lang": G.graph["lang"], "aliases": G.graph["aliases"],
            "nodes": [[n, d["name"], d["type"], sorted(d["aliases"])] for n, d in G.nodes(data=True)],
            "edges": [[u, d["rel"], v, d.get("source", "")] for u, v, d in G.edges(data=True)]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    G = new_graph(data["lang"])
    G.graph["aliases"] = data["aliases"]
    for n, name, etype, aliases in data["nodes"]:
        G.add_node(n, name=name, type=etype, aliases=set(aliases))
    for u, rel, v, source in data["edges"]:
        G.add_edge(u, v, key=rel, rel=rel, source=source)
    return G


def graph_stats(G: nx.MultiDiGraph) -> dict:
    return {
        "entities": G.number_of_nodes(), "relations": G.number_of_edges(),
        "aliases": len(G.graph["aliases"]),
        "entity_types": dict(Counter(d["type"] for _, d in G.nodes(data=True)).most_common()),
        "relation_types": dict(Counter(d["rel"] for *_, d in G.edges(data=True)).most_common()),
        "heads_with_edges": sum(1 for n in G if G.out_degree(n) > 0),
    }


# ---------------------------------------------------------------------------------------------
# building from sources
# ---------------------------------------------------------------------------------------------

# medical.json (QASystemOnMedicalKG) field -> relation
MEDICAL_JSON_FIELDS = {"symptom": "trieu_chung", "acompany": "bien_chung", "check": "xet_nghiem",
                       "cure_way": "dieu_tri", "common_drug": "thuoc", "recommand_drug": "thuoc",
                       "cure_department": "chuyen_khoa", "do_eat": "nen_an", "not_eat": "kieng_an"}


def add_medical_json_record(G: nx.MultiDiGraph, rec: dict) -> int:
    head = add_entity(G, rec.get("name", ""), "disease")
    if head is None:
        return 0
    n = 0
    for field, rel in MEDICAL_JSON_FIELDS.items():
        values = rec.get(field) or []
        for v in ([values] if isinstance(values, str) else values):
            n += add_relation(G, head, rel, v, source="medical.json")
    return n


def parse_json(text: str) -> dict | None:
    """The JSON object in an LLM answer: skips a <think> block and text around the object,
    and forgives trailing commas."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    raw = text[start : end + 1]
    for attempt in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
        try:
            d = json.loads(attempt)
            return d if isinstance(d, dict) else None
        except json.JSONDecodeError:
            continue
    return None


# keys of the extraction JSON (scripts/build_kg.py prompt) -> relation
DISEASE_KEYS = {k: k for k in ("trieu_chung", "nguyen_nhan", "xet_nghiem", "dieu_tri", "thuoc", "bien_chung",
                               "chuyen_khoa", "phong_ngua")}
_VAGUE = re.compile(r"^(không|chưa|tùy|tuỳ|nhiều|các|một số|khác|v\.v|vv|n/a|none|null)\b")


def clean_phrases(values, head_id: str, max_words: int = 8, limit: int = 12) -> list[str]:
    """Short, distinct phrases from one JSON list; drops vague items and the head itself."""
    if isinstance(values, str):
        values = re.split(r"[;\n]", values)
    out, seen = [], set()
    for v in values or []:
        if not isinstance(v, str):
            continue
        n = norm_name(v)
        if not n or n == head_id or n in seen or len(n.split()) > max_words or _VAGUE.match(n):
            continue
        seen.add(n)
        out.append(_SPACE.sub(" ", v).strip(_EDGE_PUNCT))
    return out[:limit]


def add_extraction(G: nx.MultiDiGraph, ext: dict, keyword: str, kind: str, source: str = "") -> int:
    """Add the JSON the LLM extracted from one ViMedAQA article.

    kind = 'disease': {ten_chuan, ten_khac, trieu_chung, nguyen_nhan, ..., phong_ngua}
    kind = 'drug':    {ten_chuan, ten_khac, chi_dinh, chong_chi_dinh, tac_dung_phu}
                      chi_dinh becomes disease --thuoc--> drug.
    """
    name = ext.get("ten_chuan") if isinstance(ext.get("ten_chuan"), str) and ext.get("ten_chuan").strip() else keyword
    aliases = [keyword] + [a for a in (ext.get("ten_khac") or []) if isinstance(a, str)]
    head = add_entity(G, name, kind, aliases)
    if head is None:
        return 0
    n = 0
    if kind == "disease":
        for key, rel in DISEASE_KEYS.items():
            for v in clean_phrases(ext.get(key), head):
                n += add_relation(G, head, rel, v, source=source)
    else:
        for v in clean_phrases(ext.get("chi_dinh"), head):
            d = add_entity(G, v, "disease")
            if d is not None and d != head and not G.has_edge(d, head, key="thuoc"):
                G.add_edge(d, head, key="thuoc", rel="thuoc", source=source)
                n += 1
        for key in ("chong_chi_dinh", "tac_dung_phu"):
            for v in clean_phrases(ext.get(key), head):
                n += add_relation(G, head, key, v, source=source)
    return n


# ---------------------------------------------------------------------------------------------
# linking
# ---------------------------------------------------------------------------------------------

class EntityLinker:
    """Greedy leftmost-longest match of aliases over syllables (vi) or characters (zh)."""

    def __init__(self, G: nx.MultiDiGraph) -> None:
        self.G, self.lang = G, G.graph["lang"]
        self.table: dict[tuple[str, ...], str | None] = {}
        for alias, nid in G.graph["aliases"].items():
            if nid in G and linkable(alias, self.lang):
                self.table.setdefault(link_key(alias, self.lang), nid)
        if self.lang == "vi":
            for phrase in VI_NOT_ENTITY:             # matched as a unit, linked to nothing
                self.table.setdefault(link_key(phrase, "vi"), None)
        self.maxlen = max((len(k) for k in self.table), default=0)

    def link(self, text: str) -> list[tuple[str, str]]:
        """[(node id, matched text)] in order of first mention, each node once."""
        toks = link_key(text, self.lang)
        out, seen, i = [], set(), 0
        while i < len(toks):
            for size in range(min(self.maxlen, len(toks) - i), 0, -1):
                span = toks[i : i + size]
                if span in self.table:
                    nid = self.table[span]
                    if nid is not None and nid not in seen:
                        seen.add(nid)
                        out.append((nid, ("" if self.lang == "zh" else " ").join(span)))
                    i += size
                    break
            else:
                i += 1
        return out


# words that cannot begin or end an entity name; candidates of the embedding fallback that do
# ("thuốc nào", "的药物", "反应是") are fragments of the sentence, not names
EDGE_WORDS = {
    "vi": {"của", "là", "và", "các", "những", "có", "không", "được", "cho", "với", "trong", "sau", "trước", "khi",
           "nào", "gì", "đây", "này", "đó", "thì", "bị", "ở", "từ", "về", "theo", "do", "để", "một", "nhất", "rất",
           "nhiều", "ít", "hay", "hoặc", "thường", "gặp", "đúng", "sai", "cần", "phải", "nên", "đã", "đang", "sẽ",
           "người", "con", "so", "vấn", "đề", "tác", "dụng", "thành", "phần", "đặc", "điểm", "trường", "hợp"},
    "zh": set("的是在和与及了为以中下上有其该等最应可时或而于对由则但之所如此这那哪什么吗呢吧不也都就被把将从向给"),
}


class EmbeddingLinker:
    """Fallback for questions without any string match: an n-gram of the question that looks
    like a name, linked to its nearest alias when the cosine reaches `threshold` (plan GĐ 3b:
    0.8) and the two share at least two syllables (vi) or characters (zh). Without that guard
    the nearest alias of short fragments ("so", "con", "40") scored 0.85-0.95 and was unrelated."""

    def __init__(self, linker: EntityLinker, embedder, threshold: float = 0.8, max_ngram: int | None = None,
                 k: int = 5) -> None:
        import faiss

        self.linker, self.embedder, self.threshold, self.k = linker, embedder, threshold, k
        self.lang = linker.lang
        self.max_ngram = max_ngram or (6 if self.lang == "zh" else 4)
        self.keys = [key for key, nid in linker.table.items() if nid is not None]
        joiner = "" if self.lang == "zh" else " "
        vecs = embedder.encode_docs([joiner.join(k) for k in self.keys], show_progress=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def candidates(self, text: str) -> list[str]:
        toks = link_key(text, self.lang)
        joiner = "" if self.lang == "zh" else " "
        edge = EDGE_WORDS[self.lang]
        out = set()
        for n in range(1, self.max_ngram + 1):
            for i in range(len(toks) - n + 1):
                span = toks[i : i + n]
                c = joiner.join(span)
                if (span[0] in edge or span[-1] in edge or any(ch.isdigit() for ch in c)
                        or len(span) < 2 and (self.lang == "zh" or _VI_SYLLABLE.match(_plain(c)))):
                    continue
                if linkable(c, self.lang):
                    out.add(c)
        return sorted(out)

    def overlap(self, cand: str, key: tuple[str, ...]) -> int:
        return len(set(link_key(cand, self.lang)) & set(key))

    def link_many(self, texts: Sequence[str], top: int = 3) -> list[list[tuple[str, str, float]]]:
        cands = [self.candidates(t) for t in texts]
        flat = [c for cs in cands for c in cs]
        if not flat:
            return [[] for _ in texts]
        scores, ids = self.index.search(self.embedder.encode_docs(flat, show_progress=True), self.k)
        out, pos = [], 0
        for cs in cands:
            best: dict[str, tuple[str, float]] = {}
            for row, c in enumerate(cs, start=pos):
                for s, j in zip(scores[row], ids[row]):
                    if s < self.threshold:
                        break
                    key = self.keys[j]
                    if self.overlap(c, key) >= min(2, len(link_key(c, self.lang))):
                        nid = self.linker.table[key]
                        if s > best.get(nid, ("", -1.0))[1]:
                            best[nid] = (c, float(s))
                        break
            pos += len(cs)
            out.append(sorted(((n, c, s) for n, (c, s) in best.items()), key=lambda x: -x[2])[:top])
        return out


def link_item(linker: EntityLinker, item: MCQItem) -> list[dict]:
    """Anchors of a question: [{"node", "text", "role": "q" | option letter}], question first."""
    anchors, seen = [], set()
    for role, text in [("q", item.question)] + sorted(item.options.items()):
        for nid, surface in linker.link(text):
            if nid not in seen:
                seen.add(nid)
                anchors.append({"node": nid, "text": surface, "role": role})
    return anchors


# ---------------------------------------------------------------------------------------------
# subgraph
# ---------------------------------------------------------------------------------------------

FOOD_RELATIONS = {"nen_an", "kieng_an"}
_DIET = {"vi": re.compile(r"\b(ăn|thức ăn|thực phẩm|kiêng|dinh dưỡng)\b", re.IGNORECASE),
         "zh": re.compile(r"吃|饮食|食物|食品|忌口|营养|膳食")}


def skipped_relations(item: MCQItem) -> set[str]:
    """Food relations only when the question is about diet: elsewhere they crowd out the rest."""
    return set() if _DIET[item.lang].search(item.format_prompt()) else set(FOOD_RELATIONS)


def select_edges(G: nx.MultiDiGraph, anchors: Sequence[dict], radius: int = 1, max_edges: int = 30,
                 skip: Iterable[str] = (), max_incoming: int = 5) -> list[tuple[str, str, str]]:
    """Edges (head, rel, tail) within `radius` hops of the anchors, best first (see module doc).

    Edges pointing at an anchor are capped at `max_incoming` per relation: a symptom such as
    "神志不清" is the tail of hundreds of diseases, and listing them crowds out everything else."""
    skip = set(skip)
    role = {a["node"]: a["role"] for a in anchors}
    order = {a["node"]: i for i, a in enumerate(anchors)}
    found: dict[tuple[str, str, str], tuple[int, str]] = {}      # edge -> (group, the anchor it hangs on)
    frontier = {a["node"]: a["node"] for a in anchors if a["node"] in G}
    visited = set(frontier)
    for hop in range(radius):
        nxt = {}
        for n, root in frontier.items():
            for u, v, rel in chain(G.out_edges(n, keys=True), G.in_edges(n, keys=True)):
                if (u, rel, v) in found or rel in skip:
                    continue
                if hop > 0:
                    group = 3
                elif u in role and v in role:
                    group = 0 if (role[u] == "q") != (role[v] == "q") else 1
                elif role[root] != "q":
                    group = 1
                else:
                    group = 2
                found[(u, rel, v)] = (group, root)
                other = v if u == n else u
                if other not in visited:
                    visited.add(other)
                    nxt[other] = root
        frontier = nxt

    def degree(e):
        other = e[2] if e[0] in order else e[0]
        return G.degree(other)

    # Question-option edges first, then every anchor (question or option) takes turns, then edges
    # beyond radius 1. Rank r of an edge = its position among edges of the same anchor, relation
    # and direction. Outgoing edges go from specific (low-degree) tails to hubs; incoming edges
    # ("X — complication — anchor") start one turn late and go from well-described heads down.
    tier = {0: 0, 1: 1, 2: 1, 3: 2}
    buckets: dict[tuple, list] = defaultdict(list)
    for e, (g, root) in found.items():
        buckets[(tier[g], root, e[1], e[0] != root)].append(e)
    keyed = []
    for (t, root, rel, incoming), edges in buckets.items():
        if incoming:
            ranked = sorted(edges, key=lambda e: (-degree(e), e))[:max_incoming]
        else:
            ranked = sorted(edges, key=lambda e: (degree(e), e))
        for r, e in enumerate(ranked, start=int(incoming)):
            keyed.append(((t, r, order.get(root, 99), REL_RANK[rel]), e))
    return [e for _, e in sorted(keyed)[:max_edges]]


def subgraph_text(G: nx.MultiDiGraph, anchors: Sequence[dict], edges: Sequence[tuple[str, str, str]],
                  fuzzy: Iterable[str] = ()) -> str:
    """Linked entities on one line, then one line per (head, relation): 'A — rel — B; C'."""
    lang = G.graph["lang"]
    if not anchors:
        return NO_ENTITY[lang]
    head_label, q_label, o_label, fuzzy_label, sep = LINKED[lang]
    fuzzy = set(fuzzy)

    def name(n):
        return G.nodes[n].get("name", n) if n in G else n

    tags = []
    for a in anchors:
        where = q_label if a["role"] == "q" else f"{o_label} {a['role']}"
        if a["node"] in fuzzy:
            where += f", {fuzzy_label}"
        tags.append(f"{name(a['node'])} ({where})" if lang == "vi" else f"{name(a['node'])}（{where}）")
    lines = [head_label + sep.join(tags)]
    grouped: dict[tuple[str, str], list[str]] = {}
    for u, rel, v in edges:
        grouped.setdefault((u, rel), []).append(name(v))
    label = 0 if lang == "vi" else 1
    lines += [f"{name(u)} — {RELATIONS[rel][label]} — {sep.join(tails)}" for (u, rel), tails in grouped.items()]
    if not edges:
        lines.append(NO_EDGE[lang])
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# CLI: write context_kg_<split>.jsonl
# ---------------------------------------------------------------------------------------------

def coverage(rows: list[dict], items: list[MCQItem]) -> dict:
    n = len(rows)
    by_id = {i.id: i for i in items}

    def frac(pred):
        return round(sum(1 for r in rows if pred(r)) / n, 4)

    def gold_linked(r):
        return any(a["role"] == by_id[r["id"]].answer for a in r["anchors"])

    return {
        "n": n,
        "linked_any": frac(lambda r: r["anchors"]),
        "linked_by_string": frac(lambda r: any(not a.get("fuzzy") for a in r["anchors"])),
        "linked_by_embedding_only": frac(lambda r: r["anchors"] and all(a.get("fuzzy") for a in r["anchors"])),
        "linked_in_question": frac(lambda r: any(a["role"] == "q" for a in r["anchors"])),
        "gold_option_linked": frac(gold_linked),
        "question_option_path": frac(lambda r: r["groups"].get("0", 0) > 0),
        "mean_anchors": round(sum(len(r["anchors"]) for r in rows) / n, 2),
        "mean_edges": round(sum(r["n_edges"] for r in rows) / n, 2),
        "no_edge": frac(lambda r: r["n_edges"] == 0),
    }


def main() -> None:
    from ..config import load_config
    from ..eval.run import load_split
    from .rag import update_stats

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--split", default="vm14k_eval")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-embedding", action="store_true", help="string matching only")
    ap.add_argument("--threshold", type=float, help="cosine for the embedding fallback (default: config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    kc = cfg["experts"]["kg"]
    items = load_split(cfg, args.split, args.limit)
    lang = items[0].lang
    G = load_graph(kc[f"graph_{lang}"])
    linker = EntityLinker(G)
    anchors = {i.id: link_item(linker, i) for i in items}

    unlinked = [i for i in items if not anchors[i.id]]
    if unlinked and not args.no_embedding:
        from ..embedding import Embedder

        threshold = args.threshold if args.threshold is not None else kc.get("embedding_threshold", 0.8)
        fb = EmbeddingLinker(linker, Embedder(cfg["experts"]["rag"]["embedding_model"]), threshold)
        for item, found in zip(unlinked, fb.link_many([i.question for i in unlinked])):
            anchors[item.id] = [{"node": n, "text": c, "role": "q", "fuzzy": round(s, 3)} for n, c, s in found]

    rows = []
    for item in items:
        a = anchors[item.id]
        edges = select_edges(G, a, kc["radius"], kc["max_edges"], skipped_relations(item))
        role = {x["node"]: x["role"] for x in a}
        groups = Counter(str(0 if (u in role and v in role and (role[u] == "q") != (role[v] == "q")) else 1)
                         for u, _, v in edges)
        rows.append({"id": item.id, "context": subgraph_text(G, a, edges, [x["node"] for x in a if x.get("fuzzy")]),
                     "anchors": a, "n_edges": len(edges), "groups": dict(groups)})
    out = Path(cfg["data"]["processed_dir"]) / f"context_kg_{args.split}.jsonl"
    write_jsonl(out, rows)
    cov = coverage(rows, items)
    if args.limit is None:
        stats_path = Path(cfg["results_dir"]) / "kg_stats.json"
        update_stats(stats_path, f"graph_{lang}", graph_stats(G))
        update_stats(stats_path, f"coverage_{args.split}", cov)
    print(f"{out}: {len(rows)} rows", json.dumps(cov, ensure_ascii=False))


if __name__ == "__main__":
    main()
