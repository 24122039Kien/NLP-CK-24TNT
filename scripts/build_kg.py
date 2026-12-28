"""Build the knowledge graphs of the KG expert (plan GĐ 3b).

    python scripts/build_kg.py zh
    python scripts/build_kg.py vi [--api-base URL --model NAME --workers 4 --limit N]

zh: medical.json of QASystemOnMedicalKG (github.com/liuhuanyong/QASystemOnMedicalKG), loaded
    as is. Its counts are compared with CAMEC Appendix D.2 in results/kg_stats.json.
vi: one LLM call per ViMedAQA article (disease and drug configs). The model reads the
    article's sections and returns JSON lists per relation (prompts below). Any
    OpenAI-compatible endpoint works; defaults come from .env (LLM_API_BASE, LLM_API_KEY,
    LLM_API_MODEL), e.g. DeepSeek. A local Ollama server goes through the team's
    OllamaBackend (vicamec/llm.py), which switches Qwen3 thinking off and sets num_ctx:
        --ollama http://127.0.0.1:11500 --model hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M
    (Ollama's OpenAI endpoint can do neither: Qwen3 then spends its tokens thinking, and the
    40k default context per slot does not fit in 8 GB.)
    Raw answers are cached in data/processed/kg_vi_extractions.jsonl, so an interrupted run
    resumes and the graph can be rebuilt without new calls (--rebuild).

Output: data/indexes/kg_<lang>.json.gz and the statistics in results/kg_stats.json.
Then write the expert contexts with  python -m vicamec.experts.kg --split <split>.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vicamec.data import read_jsonl
from vicamec.data.hf import load_rows
from vicamec.experts.kg import (add_entity, add_extraction, add_medical_json_record, graph_stats, merge_entities,
                                name_variants, new_graph, norm_name, parse_json, save_graph)
from vicamec.experts.rag import update_stats

ROOT = Path(__file__).resolve().parents[1]
MEDICAL_JSON = "https://raw.githubusercontent.com/liuhuanyong/QASystemOnMedicalKG/master/data/medical.json"
CAMEC_D2 = {"entities": 40276, "diseases": 8808, "symptoms": 5998, "drugs": 3828, "relations": 291503,
            "relation_types": 11}

# Formal exam terms next to everyday ones: exams write "đái tháo đường", websites "tiểu đường".
SYNONYMS_VI = [
    ["đái tháo đường", "tiểu đường", "bệnh tiểu đường", "bệnh đái tháo đường"],
    ["tăng huyết áp", "cao huyết áp", "huyết áp cao", "bệnh tăng huyết áp"],
    ["đột quỵ", "tai biến mạch máu não", "đột quỵ não"],
    ["trào ngược dạ dày thực quản", "trào ngược dạ dày", "gerd"],
    ["bệnh phổi tắc nghẽn mạn tính", "copd", "bệnh phổi tắc nghẽn mãn tính"],
    ["hen phế quản", "hen suyễn", "bệnh hen suyễn", "hen"],
    ["bệnh gút", "gút", "gout", "bệnh gout", "thống phong"],
    ["rối loạn lipid máu", "mỡ máu cao", "rối loạn mỡ máu", "tăng lipid máu", "máu nhiễm mỡ"],
    ["loét dạ dày tá tràng", "viêm loét dạ dày tá tràng", "loét dạ dày", "viêm loét dạ dày"],
    ["suy thận mạn", "bệnh thận mạn", "suy thận mạn tính", "bệnh thận mạn tính"],
    ["thủy đậu", "trái rạ"],
    ["bệnh tay chân miệng", "tay chân miệng"],
    ["sốt xuất huyết", "sốt xuất huyết dengue"],
    ["nhồi máu cơ tim", "nhồi máu cơ tim cấp", "nmct"],
    ["bệnh mạch vành", "bệnh động mạch vành"],
    ["động kinh", "kinh phong"],
    ["trầm cảm", "rối loạn trầm cảm"],
    ["viêm gan b", "viêm gan siêu vi b", "viêm gan virus b"],
    ["viêm gan c", "viêm gan siêu vi c", "viêm gan virus c"],
    ["hiv/aids", "aids", "hội chứng suy giảm miễn dịch mắc phải"],
    ["lao phổi", "bệnh lao phổi"],
    ["viêm khớp dạng thấp", "thấp khớp"],
    ["thoái hóa khớp", "thoái hoá khớp", "viêm xương khớp"],
    ["suy giáp", "nhược giáp"],
    ["cường giáp", "basedow", "bệnh basedow", "bệnh graves"],
    # pairs found as separate ViMedAQA articles (an LLM alias may not merge two articles)
    ["hạ huyết áp", "tụt huyết áp", "huyết áp thấp"],
    ["đái tháo đường thai kỳ", "tiểu đường thai kỳ"],
    ["ung thư vòm họng", "ung thư vòm mũi họng"],
    ["zona thần kinh", "zona", "giời leo"],
    ["rối loạn phổ tự kỷ", "tự kỷ"],
    ["rối loạn cương dương", "liệt dương"],
]

SYSTEM = "Bạn là trợ lý trích xuất tri thức y khoa. Chỉ trả về một đối tượng JSON hợp lệ, không thêm chữ nào khác."
RULES = ("Mỗi danh sách gồm các cụm danh từ ngắn (tối đa 6 từ), tối đa 10 cụm. Chỉ ghi điều tài liệu nêu rõ, "
         "không suy diễn, không lặp lại; để danh sách rỗng [] nếu tài liệu không nói đến. "
         "Thay mỗi chỗ <...> bằng nội dung thật, không chép lại mô tả trong <...>.")
PROMPT = {
    "disease": """Đọc các đoạn trích từ một bài viết y khoa về "{keyword}" và trích xuất tri thức thành JSON đúng mẫu sau.
{rules}

Khóa "loai" nhận đúng một giá trị: "bệnh" nếu {keyword} là một bệnh, "triệu chứng" nếu là một triệu chứng hay dấu hiệu, "khác" nếu không phải hai loại trên.

{{"loai": "<bệnh hoặc triệu chứng hoặc khác>",
 "ten_chuan": "<tên y khoa chuẩn của {keyword}>",
 "ten_khac": ["<tên gọi khác, tên viết tắt, tên tiếng Anh>"],
 "trieu_chung": ["<triệu chứng, dấu hiệu>"],
 "nguyen_nhan": ["<nguyên nhân, yếu tố nguy cơ>"],
 "xet_nghiem": ["<xét nghiệm, cận lâm sàng, phương pháp chẩn đoán>"],
 "dieu_tri": ["<phương pháp điều trị, không ghi tên thuốc>"],
 "thuoc": ["<tên thuốc hoặc nhóm thuốc dùng điều trị>"],
 "bien_chung": ["<biến chứng>"],
 "chuyen_khoa": ["<chuyên khoa khám và điều trị>"],
 "phong_ngua": ["<biện pháp phòng ngừa>"]}}

[Tài liệu]
{doc}""",
    "drug": """Đọc các đoạn trích từ một bài viết y khoa về thuốc "{keyword}" và trích xuất tri thức thành JSON đúng mẫu sau.
{rules}

{{"ten_chuan": "<tên hoạt chất hoặc tên thuốc chuẩn của {keyword}>",
 "ten_khac": ["<tên biệt dược, tên thương mại, tên gọi khác>"],
 "chi_dinh": ["<bệnh hoặc tình trạng mà thuốc được chỉ định điều trị>"],
 "chong_chi_dinh": ["<bệnh hoặc tình trạng chống chỉ định>"],
 "tac_dung_phu": ["<tác dụng phụ>"]}}

[Tài liệu]
{doc}""",
}
SECTION_ORDER = {
    "disease": ["triệu chứng", "dấu hiệu", "biểu hiện", "nguyên nhân", "yếu tố nguy cơ", "chẩn đoán", "xét nghiệm",
                "điều trị", "thuốc", "biến chứng", "phòng ngừa", "phòng bệnh", "là gì", "tổng quan"],
    "drug": ["chỉ định", "công dụng", "tác dụng", "chống chỉ định", "tác dụng phụ", "không mong muốn", "thận trọng",
             "là gì", "thành phần"],
}


# ---------------------------------------------------------------------------------------------
# zh
# ---------------------------------------------------------------------------------------------

def build_zh() -> None:
    path = ROOT / "data/raw/kg/medical.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MEDICAL_JSON, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def distinct(*fields):
        return len({v for r in recs for f in fields for v in (r.get(f) or [])})

    raw = {"diseases": len({r["name"] for r in recs}), "symptoms": distinct("symptom"),
           "drugs": distinct("common_drug", "recommand_drug"), "checks": distinct("check"),
           "departments": distinct("cure_department"), "foods": distinct("do_eat", "not_eat", "recommand_eat"),
           "drug_products": distinct("drug_detail")}
    G = new_graph("zh")
    for r in recs:
        add_medical_json_record(G, r)
    save_graph(G, ROOT / "data/indexes/kg_zh.json.gz")
    stats = {"source": MEDICAL_JSON, "records": len(recs), "raw_counts": raw, "camec_appendix_d2": CAMEC_D2,
             "graph": graph_stats(G),
             "note": "relations kept: symptom, complication, check, cure way, drugs, department, food; "
                     "not kept: recipes, drug producers, free-text fields (cause, prevention, description)"}
    update_stats(ROOT / "results/kg_stats.json", "build_zh", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------
# vi
# ---------------------------------------------------------------------------------------------

def articles(kind: str, max_chars: int) -> list[dict]:
    """ViMedAQA rows grouped by article; sections ordered by usefulness, text capped."""
    rows = load_rows("tmnam20/ViMedAQA", kind, ("train", "validation", "test"), ROOT / "data/raw/hf")
    by_url: dict[str, dict] = {}
    for r in rows:
        a = by_url.setdefault(r["article_url"], {"url": r["article_url"], "kind": kind, "keywords": Counter(),
                                                  "sections": {}})
        a["keywords"][str(r["keyword"]).strip()] += 1
        a["sections"].setdefault(str(r["context"]).strip(), str(r["title"]).strip())

    def rank(title: str) -> int:
        t = title.lower()
        return min((i for i, k in enumerate(SECTION_ORDER[kind]) if k in t), default=len(SECTION_ORDER[kind]))

    out = []
    for a in by_url.values():
        parts, size = [], 0
        for ctx, title in sorted(a["sections"].items(), key=lambda x: rank(x[1])):
            block = f"## {title}\n{ctx[:900]}"
            if size + len(block) > max_chars and parts:
                break
            parts.append(block)
            size += len(block)
        out.append({"url": a["url"], "kind": kind, "keyword": a["keywords"].most_common(1)[0][0],
                    "doc": "\n\n".join(parts)})
    return sorted(out, key=lambda a: a["url"])


def make_caller(a: argparse.Namespace, model: str):
    """prompt -> answer text, through Ollama's native API or an OpenAI-compatible one."""
    if a.ollama:
        from vicamec.llm import OllamaBackend, Request

        backend = OllamaBackend(model, a.ollama, parallel=1, num_ctx=4096, thinking=False)
        return lambda prompt: backend.generate([Request(prompt, SYSTEM, a.max_tokens, 0.0, 42)])[0].text

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    base = a.api_base or os.getenv("LLM_API_BASE")
    if not base:
        raise SystemExit("set LLM_API_BASE in .env, or pass --api-base, or --ollama")
    client = OpenAI(base_url=base, api_key=os.getenv("LLM_API_KEY") or "none", timeout=600)

    def call(prompt: str) -> str:
        r = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=a.max_tokens, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""
    return call


def extract(call, model: str, art: dict) -> dict:
    prompt = PROMPT[art["kind"]].format(keyword=art["keyword"], rules=RULES, doc=art["doc"])
    raw, parsed, t0 = "", None, time.perf_counter()
    for attempt in range(3):
        try:
            raw = call(prompt)
            parsed = parse_json(raw)
            if parsed is not None:
                break
        except Exception as e:  # network or server error: retry, then record the failure
            raw = f"ERROR {type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {"url": art["url"], "kind": art["kind"], "keyword": art["keyword"], "model": model, "raw": raw,
            "parsed": parsed, "seconds": round(time.perf_counter() - t0, 2)}


def add_synonyms(G) -> int:
    """Curated synonym groups: one node per group (merging nodes when needed), every name an alias."""
    amap, n = G.graph["aliases"], 0
    for group in SYNONYMS_VI:
        nodes = list(dict.fromkeys(amap[norm_name(x)] for x in group if norm_name(x) in amap))
        if nodes:
            n += 1
            for other in nodes[1:]:
                merge_entities(G, nodes[0], other)
            add_entity(G, G.nodes[nodes[0]]["name"], G.nodes[nodes[0]]["type"], group)
    return n


def article_heads(ok: list[dict]) -> dict[str, set[str]]:
    """Name variant -> URLs of the articles whose title or canonical name it is."""
    heads: dict[str, set[str]] = defaultdict(set)
    for d in ok:
        for name in (d["parsed"].get("ten_chuan"), d["keyword"]):
            if isinstance(name, str) and name.strip():
                for v in name_variants(name, "vi"):
                    heads[v].add(d["url"])
    return heads


def own_aliases(d: dict, heads: dict[str, set[str]]) -> dict:
    """The extraction without the aliases that name another article ("Giang mai" listed "Lậu",
    "Lang ben" listed "trĩ"): 104 such aliases, mostly wrong; real synonyms are in SYNONYMS_VI."""
    p = dict(d["parsed"])
    p["ten_khac"] = [a for a in (p.get("ten_khac") or []) if isinstance(a, str)
                     and not any(heads.get(v, set()) - {d["url"]} for v in name_variants(a, "vi"))]
    return p


def build_vi_graph(cache: Path) -> tuple:
    G = new_graph("vi")
    done = list(read_jsonl(cache))
    ok = [d for d in done if d["parsed"] is not None]
    heads = article_heads(ok)
    dropped = 0
    # disease articles first, so a drug article's indication reuses the disease's node and aliases
    for d in sorted(ok, key=lambda d: (d["kind"] != "disease", d["url"])):
        kind = d["kind"]
        parsed = own_aliases(d, heads)
        dropped += len(d["parsed"].get("ten_khac") or []) - len(parsed["ten_khac"])
        if kind == "disease":
            loai = str(parsed.get("loai", "")).lower().strip()
            # a copied template ("bệnh | triệu chứng | khác") says nothing: keep "disease"
            kind = {"triệu chứng": "symptom", "khác": "other"}.get(loai, "disease")
            # head type only; the relation keys are the disease ones whatever the head is
            add_extraction(G, parsed, d["keyword"], "disease", source=d["url"])
            head = G.graph["aliases"].get(norm_name(parsed.get("ten_chuan") or d["keyword"]))
            if head is not None and kind != "disease" and G.nodes[head]["type"] == "disease":
                G.nodes[head]["type"] = kind
        else:
            add_extraction(G, parsed, d["keyword"], "drug", source=d["url"])
    merged = add_synonyms(G)
    return G, {"articles": len(done), "parsed": len(ok), "failed": len(done) - len(ok),
               "aliases_dropped_other_article": dropped, "synonym_groups_used": merged}


def build_vi(a: argparse.Namespace) -> None:
    cache = ROOT / "data/processed/kg_vi_extractions.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not a.rebuild:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        model = a.model or os.getenv("LLM_API_MODEL")
        if not model:
            raise SystemExit("set LLM_API_MODEL in .env or pass --model")
        call = make_caller(a, model)

        arts = [x for kind in a.kinds.split(",") for x in articles(kind, a.max_chars)]
        done = {d["url"] for d in read_jsonl(cache) if d["parsed"] is not None} if cache.exists() else set()
        todo = [x for x in arts if x["url"] not in done][: a.limit]
        print(f"{len(arts)} articles, {len(done)} done, {len(todo)} to extract with {model}", flush=True)
        lock = threading.Lock()
        with ThreadPoolExecutor(a.workers) as ex, open(cache, "a", encoding="utf-8", newline="\n") as f:
            futures = [ex.submit(extract, call, model, x) for x in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                with lock:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                if k % 25 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)

    G, log = build_vi_graph(cache)
    save_graph(G, ROOT / "data/indexes/kg_vi.json.gz")
    rows = list(read_jsonl(cache))
    kinds = defaultdict(int)
    for d in rows:
        kinds[d["kind"]] += 1
    stats = {**log, "articles_by_kind": dict(kinds), "models": dict(Counter(d["model"] for d in rows)),
             "mean_seconds_per_call": round(sum(d["seconds"] for d in rows) / max(1, len(rows)), 2),
             "graph": graph_stats(G)}
    update_stats(ROOT / "results/kg_stats.json", "build_vi", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lang", choices=["vi", "zh"])
    ap.add_argument("--api-base")
    ap.add_argument("--model")
    ap.add_argument("--kinds", default="disease,drug", help="ViMedAQA configs to read")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="extract at most N new articles (for a trial run)")
    ap.add_argument("--max-chars", type=int, default=3000, help="article text given to the model")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--ollama", help="Ollama host, e.g. http://127.0.0.1:11500 (native API instead of --api-base)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the graph from the cache, no API calls")
    a = ap.parse_args()
    build_zh() if a.lang == "zh" else build_vi(a)


if __name__ == "__main__":
    main()
