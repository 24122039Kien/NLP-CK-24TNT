"""RAG corpus, index and context, with a bag-of-words embedder: no GPU, no network."""
import hashlib

import numpy as np
import pytest

from vicamec.data import MCQItem
from vicamec.data.leakage import normalize
from vicamec.embedding import TokenBudget
from vicamec.experts.rag import (NO_DOCS, Retriever, answer_support, build_index, clean_text, dedup, doc_text,
                                 docs_from_qa, docs_from_vimedaqa, docs_path_for, find_leaking_docs, format_context,
                                 label_metrics, split_context)

pytest.importorskip("faiss")


class BagOfWords:
    """Hashed bag of words, L2-normalised: similar texts get similar vectors."""
    dim = 4096

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for w in normalize(text).split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode_docs(self, texts, show_progress=False):
        return np.stack([self._vec(t) for t in texts])

    encode_queries = encode_docs


def vimed(i, ctx, kw="Viêm mống mắt", title="Triệu chứng"):
    return {"question_idx": f"disease_{i}", "question": "?", "answer": "!", "context": ctx, "keyword": kw,
            "title": title, "article_url": "u"}


def test_clean_text_drops_greetings_and_ads_but_keeps_content():
    a = ("Chào bạn,\nĐể trả lời câu hỏi trên, bác sĩ xin giải đáp như sau:\nRăng có mủ cần khám nha khoa.\n"
         "Trân trọng!")
    assert clean_text(a) == "Răng có mủ cần khám nha khoa."
    assert clean_text("Chào bác sĩ, em bị ho 3 tuần nay") == "Chào bác sĩ, em bị ho 3 tuần nay"
    b = "Cần tiêm cách 14 ngày. Nếu còn thắc mắc, bạn có thể liên hệ Vinmec để được tư vấn."
    assert clean_text(b) == "Cần tiêm cách 14 ngày."


def test_docs_from_sources():
    docs = docs_from_vimedaqa([vimed(1, "Đồng tử co nhỏ, đau mắt."), vimed(2, "Đồng tử  co nhỏ, đau mắt.")])
    assert len(docs) == 1 and docs[0]["title"] == "Viêm mống mắt — Triệu chứng"
    assert doc_text(docs[0]) == "Viêm mống mắt — Triệu chứng\nĐồng tử co nhỏ, đau mắt."
    qa = docs_from_qa([{"id": 1, "question": "Ho kéo dài?", "answer": "Nên chụp X-quang phổi."},
                       {"id": 1, "question": "Sốt cao?", "answer": "Hạ sốt bằng paracetamol."}], "vihealthqa")
    assert [d["id"] for d in qa] == ["vihealthqa:0", "vihealthqa:1"]          # ids unique across splits
    zh = docs_from_qa([{"question": [["肝癌术后饮食", "肝癌术后吃什么"]], "answer": ["多吃高蛋白、高维生素食物。"]}], "huatuo", "zh")
    assert zh[0]["text"] == "问：肝癌术后饮食\n答：多吃高蛋白、高维生素食物。"


def test_dedup():
    a = {"id": "a", "title": "", "text": "Ho, sốt."}
    docs, n = dedup([a, {**a, "id": "b", "text": "ho sốt"}, {**a, "id": "c", "text": "đau đầu"}])
    assert [d["id"] for d in docs] == ["a", "c"] and n == 1


def test_find_leaking_docs():
    q = "Bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ tiền sử tăng huyết áp mười năm"
    docs = [{"id": "leak", "title": "", "text": f"Hỏi: {q}?\nĐáp: đau thắt ngực ổn định"},
            {"id": "ok", "title": "", "text": "Hỏi: Đau thắt ngực là gì?\nĐáp: Là cơn đau do thiếu máu cơ tim."}]
    assert find_leaking_docs(docs, {"e1": q}, "vi") == {"leak": "e1"}
    # a short question shares its few 8-grams with any drug leaflet: only a copied exam item counts
    short = "Amlodipin được chỉ định trong các trường hợp sau:"
    leaflet = {"id": "leaflet", "title": "", "text": "Bart được chỉ định trong các trường hợp sau: viêm xương khớp."}
    copied = {"id": "copy", "title": "", "text": f"{short} A. Tăng huyết áp B. Đau thắt ngực C. Hen"}
    opts = {"e2": ["Tăng huyết áp", "Đau thắt ngực", "Hen phế quản"]}
    assert find_leaking_docs([leaflet, copied], {"e2": short}, "vi", opts) == {"copy": "e2"}
    zh = [{"id": "z", "title": "", "text": "问：患者男性，65岁，劳累后胸痛，休息后缓解，含服硝酸甘油有效，最可能的诊断是什么"}]
    assert find_leaking_docs(zh, {"c1": "患者男性，65岁，劳累后胸痛，休息后缓解，含服硝酸甘油有效，最可能的诊断是"}, "zh") == {"z": "c1"}
    statin = [{"id": "s", "title": "", "text": "问：辛伐他汀片药理作用 答：本品为HMG-CoA还原酶抑制剂，抑制胆固醇合成。"}]
    assert find_leaking_docs(statin, {"c2": "HMG-CoA还原酶抑制剂药理作用为"}, "zh",
                             {"c2": ["抑制体内胆固醇氧化酶", "阻断HMG-CoA转化为甲羟戊酸"]}) == {}


@pytest.mark.parametrize("kind", ["flat", "ivf"])
def test_index_and_retrieve(kind):
    emb = BagOfWords()
    texts = [f"bệnh mã{i} có triệu chứng t{i * 7} và điều trị d{i * 13}" for i in range(200)]
    docs = [{"id": f"d{i}", "source": "vimedaqa", "title": "", "text": t} for i, t in enumerate(texts)]
    index = build_index(emb.encode_docs(texts), kind, nlist=4)
    r = Retriever(index, docs, emb, nprobe=4)
    hits = r.search(["bệnh mã17 có triệu chứng t119 và điều trị d221"], k=3)[0]
    assert hits[0][0]["id"] == "d17" and hits[0][1] == pytest.approx(1.0, abs=1e-5) and len(hits) == 3
    with pytest.raises(ValueError):
        Retriever(index, docs[:-1], emb)


def test_format_context_and_budget():
    docs = [({"id": "a", "source": "vimedaqa", "title": "Lao — Điều trị", "text": "Phác đồ 6 tháng. " * 50}, 0.9),
            ({"id": "b", "source": "vihealthqa", "title": "", "text": "Hỏi: x\nĐáp: y"}, 0.8)]
    ctx = format_context(docs, "vi", TokenBudget(), max_doc_tokens=20)
    assert ctx.startswith("[1] (ViMedAQA · Lao — Điều trị)\nPhác đồ 6 tháng.")
    assert "\n\n[2] (ViHealthQA)\nHỏi: x\nĐáp: y" in ctx and ctx.count("Phác đồ") < 10 and "…" in ctx
    assert format_context([], "zh", TokenBudget()) == NO_DOCS["zh"]


def test_answer_support():
    it = MCQItem("q", "vi", "Thuốc điều trị lao?", {"A": "Isoniazid", "B": "Paracetamol", "C": "B12"}, "A")
    s = answer_support(it, "[1] Lao được điều trị bằng isoniazid và rifampicin.")
    assert s == {"gold": True, "distractors": 0, "checkable": True}


def test_paths():
    assert str(docs_path_for("data/indexes/faiss_vi.index")).replace("\\", "/") == "data/indexes/docs_vi.jsonl"


def test_split_context_gives_back_the_passages():
    hits = [({"source": "vihealthqa", "title": "", "text": "Hỏi: a\n\nĐáp: b"}, 0.9),
            ({"source": "vimedaqa", "title": "Lao", "text": "Lao lây qua đường hô hấp."}, 0.8)]
    blocks = split_context(format_context(hits, "vi", TokenBudget()))
    assert len(blocks) == 2 and blocks[0].startswith("[1] ") and blocks[1].startswith("[2] (ViMedAQA · Lao)")
    assert "Đáp: b" in blocks[0] and split_context("") == []


def test_label_metrics():
    m = label_metrics({"q1": [1, 0, 0], "q2": [0, 0, 0], "q3": [0, 1, 1]})
    assert m == {"questions": 3, "k": 3, "precision@3": round(3 / 9, 4), "hit@3": round(2 / 3, 4),
                 "precision@1": round(1 / 3, 4)}

