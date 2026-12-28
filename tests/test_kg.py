"""KG building, entity linking and subgraph text: no GPU, no network."""
import hashlib

import numpy as np

from vicamec.data import MCQItem
from vicamec.data.leakage import normalize
from vicamec.experts.kg import (NO_ENTITY, EmbeddingLinker, EntityLinker, skipped_relations, add_entity, add_extraction,
                                add_medical_json_record, add_relation, canon_tones, clean_phrases, graph_stats,
                                link_item, linkable, load_graph, merge_entities, name_variants, new_graph, norm_name,
                                parse_json, save_graph, select_edges, subgraph_text)


def vi_graph():
    G = new_graph("vi")
    add_extraction(G, {"ten_chuan": "Đái tháo đường", "ten_khac": ["tiểu đường"],
                       "trieu_chung": ["khát nhiều", "tiểu nhiều", "sụt cân"], "xet_nghiem": ["HbA1c"],
                       "thuoc": ["metformin", "insulin"], "bien_chung": ["bệnh thận đái tháo đường"]},
                   "Tiểu đường", "disease")
    add_extraction(G, {"ten_chuan": "Đau thắt ngực ổn định", "trieu_chung": ["đau ngực khi gắng sức"],
                       "nguyen_nhan": ["tăng huyết áp", "hút thuốc lá"], "thuoc": ["nitroglycerin"]},
                   "Đau thắt ngực", "disease")
    add_extraction(G, {"ten_chuan": "Tăng huyết áp", "ten_khac": ["cao huyết áp"], "trieu_chung": ["đau đầu"],
                       "bien_chung": ["đột quỵ"], "thuoc": ["amlodipin"]}, "Cao huyết áp", "disease")
    add_extraction(G, {"ten_chuan": "Metformin", "chi_dinh": ["đái tháo đường type 2", "tiểu đường"],
                       "chong_chi_dinh": ["suy thận nặng"], "tac_dung_phu": ["tiêu chảy"]}, "Metformin", "drug")
    return G


def test_canon_tones_and_names():
    assert canon_tones("thuỷ đậu") == canon_tones("thủy đậu") == "thủy đậu"
    assert canon_tones("khoẻ mạnh, hoà bình") == "khỏe mạnh, hòa bình"
    assert canon_tones("quý") == "quý" and canon_tones("hoàn toàn") == "hoàn toàn"
    assert norm_name("  Viêm  Gan B. ") == "viêm gan b"
    assert name_variants("Đái tháo đường (tiểu đường)", "vi") == {
        "đái tháo đường (tiểu đường)", "đái tháo đường", "tiểu đường"}
    assert "hirschsprung" not in name_variants("Bệnh Hirschsprung", "vi")       # one syllable left: too risky
    assert "trào ngược dạ dày" in name_variants("Bệnh trào ngược dạ dày", "vi")


def test_entities_merge_through_aliases():
    G = vi_graph()
    assert G.graph["aliases"]["tiểu đường"] == "đái tháo đường"
    # metformin's indication "tiểu đường" lands on the disease node, not a new one
    assert G.has_edge("đái tháo đường", "metformin", key="thuoc")
    assert G.nodes["metformin"]["type"] == "drug" and G.nodes["đái tháo đường"]["type"] == "disease"
    assert add_entity(G, "Bệnh") is None and add_entity(G, "x") is None
    assert not add_relation(G, "đái tháo đường", "thuoc", "Metformin")        # duplicate edge
    s = graph_stats(G)
    assert s["relation_types"]["thuoc"] >= 4 and s["entity_types"]["disease"] >= 3


def test_linker_longest_match_tones_and_options():
    G = vi_graph()
    linker = EntityLinker(G)
    found = linker.link("Bệnh nhân bị CAO HUYẾT ÁP, đau ngực khi gắng sức; nghi đau thắt ngực ổn định")
    assert [n for n, _ in found] == ["tăng huyết áp", "đau ngực khi gắng sức", "đau thắt ngực ổn định"]
    G2 = new_graph("vi")
    add_entity(G2, "thủy đậu", "disease")
    assert [n for n, _ in EntityLinker(G2).link("Trẻ bị thuỷ đậu")] == ["thủy đậu"]
    item = MCQItem("q", "vi", "Thuốc nào điều trị tiểu đường?", {"A": "Metformin", "B": "Amlodipin", "C": "Vitamin C"}, "A")
    anchors = link_item(linker, item)
    assert [(a["node"], a["role"]) for a in anchors] == [("đái tháo đường", "q"), ("metformin", "A"), ("amlodipin", "B")]


def test_linker_chinese_characters():
    G = new_graph("zh")
    add_medical_json_record(G, {"name": "冠心病", "symptom": ["胸痛", "心悸"], "check": ["心电图"],
                                "common_drug": ["硝酸甘油片"], "cure_department": ["内科", "心内科"]})
    assert [n for n, _ in EntityLinker(G).link("患者劳累后胸痛，怀疑冠心病，首选检查是心电图")] == ["胸痛", "冠心病", "心电图"]


def test_lone_vietnamese_syllables_link_only_when_they_are_disease_names():
    assert not linkable("cơ", "vi") and not linkable("phổi", "vi") and not linkable("phút", "vi")
    assert linkable("lao", "vi") and linkable("sốt", "vi") and linkable("insulin", "vi") and linkable("hiv", "vi")
    assert not linkable("ph", "vi") and not linkable("virus", "vi") and linkable("đau ngực", "vi")
    G = new_graph("vi")
    for name in ("lao", "cơ", "phù", "nhược cơ"):
        add_entity(G, name, "disease")
    linker = EntityLinker(G)
    assert [n for n, _ in linker.link("Cơ chế của lao động gắng sức")] == []           # "lao động" is a unit
    assert [n for n, _ in linker.link("Lao phổi, phù chân và nhược cơ")] == ["lao", "phù", "nhược cơ"]
    assert [n for n, _ in linker.link("Phác đồ nào phù hợp nhất?")] == []


def test_select_edges_puts_question_option_links_first_and_caps():
    G = vi_graph()
    item = MCQItem("q", "vi", "Thuốc nào điều trị tiểu đường?", {"A": "Metformin", "B": "Amlodipin"}, "A")
    anchors = link_item(EntityLinker(G), item)
    edges = select_edges(G, anchors, radius=1, max_edges=30)
    assert edges[0] == ("đái tháo đường", "thuoc", "metformin")
    assert len(edges) == len(set(edges)) and len(select_edges(G, anchors, max_edges=3)) == 3
    text = subgraph_text(G, anchors, edges)
    first, second = text.splitlines()[:2]
    # display names keep the first spelling seen ("metformin" came first as a drug of the disease)
    assert first == "Thực thể liên kết: Đái tháo đường (câu hỏi); metformin (phương án A); amlodipin (phương án B)"
    assert second.startswith("Đái tháo đường — thuốc — metformin")
    assert subgraph_text(G, [], []) == NO_ENTITY["vi"]
    # radius 2 reaches the neighbours of neighbours, after every radius-1 edge
    far = select_edges(G, anchors, radius=2, max_edges=100)
    assert len(far) > len(select_edges(G, anchors, radius=1, max_edges=100))


def test_question_and_option_anchors_take_turns_and_incoming_edges_are_capped():
    G = new_graph("zh")
    add_medical_json_record(G, {"name": "中风", "symptom": ["口眼歪斜", "偏瘫"], "check": ["头颅CT"]})
    for i in range(20):                                         # a hub symptom with 20 diseases
        add_medical_json_record(G, {"name": f"罕见病{i:02d}", "symptom": ["神志不清"]})
    item = MCQItem("q", "zh", "中风的鉴别要点是", {"A": "神志不清", "B": "半身不遂"}, "A")
    edges = select_edges(G, link_item(EntityLinker(G), item), max_edges=30)
    assert sum(1 for u, _, v in edges if v == "神志不清") == 5
    assert {("中风", "trieu_chung", "口眼歪斜"), ("中风", "xet_nghiem", "头颅ct")} <= set(edges[:4])


def test_merge_entities_moves_edges_and_aliases():
    G = vi_graph()
    other = add_entity(G, "Huyết áp cao lâu năm", "disease")
    add_relation(G, other, "trieu_chung", "chóng mặt")
    merge_entities(G, "tăng huyết áp", other)
    assert other not in G and G.graph["aliases"]["huyết áp cao lâu năm"] == "tăng huyết áp"
    assert G.has_edge("tăng huyết áp", "chóng mặt", key="trieu_chung")
    assert "huyết áp cao lâu năm" in G.nodes["tăng huyết áp"]["aliases"]


def test_clean_phrases_and_parse_json():
    assert clean_phrases(["Khát nhiều", "khát nhiều.", "không rõ", "một hai ba bốn năm sáu bảy tám chín", "tiểu đường", 3],
                         head_id="tiểu đường") == ["Khát nhiều"]
    assert parse_json('<think>\n\n</think>\n```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert parse_json("không có JSON") is None and parse_json("[1, 2]") is None


def test_save_and_load_roundtrip(tmp_path):
    G = vi_graph()
    save_graph(G, tmp_path / "kg.json.gz")
    H = load_graph(tmp_path / "kg.json.gz")
    assert graph_stats(H) == graph_stats(G) and H.graph["aliases"] == G.graph["aliases"]
    assert H.nodes["đái tháo đường"]["aliases"] == G.nodes["đái tháo đường"]["aliases"]


def test_food_relations_only_for_diet_questions_and_incoming_edges_later():
    G = new_graph("zh")
    add_medical_json_record(G, {"name": "痛风", "symptom": ["关节痛"], "not_eat": ["啤酒"], "do_eat": ["樱桃"]})
    add_medical_json_record(G, {"name": "肥胖症", "acompany": ["痛风"]})
    plain = MCQItem("a", "zh", "痛风的典型症状是", {"A": "关节痛", "B": "头痛"}, "A")
    diet = MCQItem("b", "zh", "痛风患者饮食应避免", {"A": "啤酒", "B": "樱桃"}, "A")
    assert skipped_relations(plain) == {"nen_an", "kieng_an"} and skipped_relations(diet) == set()
    linker = EntityLinker(G)
    rels = [r for _, r, _ in select_edges(G, link_item(linker, plain), skip=skipped_relations(plain))]
    assert "kieng_an" not in rels and "nen_an" not in rels
    assert "kieng_an" in [r for _, r, _ in select_edges(G, link_item(linker, diet), skip=skipped_relations(diet))]
    # the out-edge 痛风 -> 关节痛 joins question and option; the in-edge 肥胖症 -> 痛风 comes last
    assert select_edges(G, link_item(linker, plain), skip=skipped_relations(plain))[-1] == ("肥胖症", "bien_chung", "痛风")


class BagOfChars:
    """Hashed bag of characters: names that share characters get similar vectors."""

    def encode_docs(self, texts, show_progress=False):
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for c in normalize(t).replace(" ", ""):
                out[i, int(hashlib.md5(c.encode()).hexdigest(), 16) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_embedding_fallback_skips_sentence_fragments_and_needs_shared_characters():
    G = new_graph("zh")
    for name in ("胎心音", "沉淀反应", "医师"):
        add_entity(G, name, "check")
    fb = EmbeddingLinker(EntityLinker(G), BagOfChars(), threshold=0.5)
    cands = fb.candidates("胎心监护的药物反应是40次")
    assert "胎心" in cands and "的药物" not in cands and "反应是" not in cands and not any("4" in c for c in cands)
    [found] = fb.link_many(["产妇胎心减慢，执业资格"])
    assert [n for n, _, _ in found] == ["胎心音"]                 # "执业" shares nothing with "医师"
