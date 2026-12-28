from __future__ import annotations

import pytest

from vicamec.config import load_config
from vicamec.data.leakage import OverlapIndex
from vicamec.data.schema import MCQItem, write_jsonl
from vicamec.sft.data import (
    build_eval_overlap_index,
    convert_mcq_item,
    convert_qa_row,
    convert_reasoning_row,
    filter_records,
    mix_replay,
    translate_records_via_api,
)
from vicamec.sft.train import LR_PRESETS, format_chat_messages, resolve_stages


def test_convert_qa_and_reasoning_rows():
    qa = convert_qa_row(
        {"question": "Triệu chứng tăng huyết áp là gì?", "answer": "Thường không có triệu chứng rõ rệt, đôi khi đau đầu."},
        source="vihealthqa",
        stage="s1_domain",
    )
    assert qa is not None
    assert qa["source"] == "vihealthqa"
    assert [m["role"] for m in qa["messages"]] == ["system", "user", "assistant"]

    reas = convert_reasoning_row(
        {"Question": "A 60yo male has chest pain on exertion.", "Complex_CoT": "Exertional angina.", "Response": "Stable angina."},
        lang="en",
    )
    assert reas is not None
    assert "Reasoning:" in reas["messages"][2]["content"]
    assert "Conclusion:" in reas["messages"][2]["content"]


def test_convert_mcq_item_uses_standard_answer_marker():
    item = MCQItem(
        id="q1",
        lang="vi",
        question="Thuốc đầu tay điều trị tăng huyết áp kèm đái tháo đường?",
        options={"A": "ACEi", "B": "Chẹn beta", "C": "Digoxin", "D": "Aspirin"},
        answer="A",
        source="mcq_demo",
    )
    rec = convert_mcq_item(item)
    assert rec is not None
    assert rec["messages"][2]["content"] == "Đáp án: A"
    assert "Đáp án:" in rec["messages"][1]["content"]


def test_filter_records_drops_duplicates_long_and_leaks():
    eval_q = "Bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ tiền sử tăng huyết áp 10 năm"
    idx = OverlapIndex([eval_q], n=8)

    r_ok = convert_qa_row({"question": "Cách phòng ngừa cúm mùa ở người cao tuổi?", "answer": "Tiêm vắc xin cúm hằng năm."}, source="s", stage="s1")
    r_dup = convert_qa_row({"question": "Cách phòng ngừa cúm mùa ở người cao tuổi?", "answer": "Tiêm vắc xin cúm hằng năm."}, source="s", stage="s1")
    r_long = convert_qa_row({"question": "Câu hỏi rất dài " * 50, "answer": "Trả lời dài " * 400}, source="s", stage="s1")
    r_leak = convert_qa_row({"question": eval_q + " chẩn đoán là gì?", "answer": "Đau thắt ngực ổn định."}, source="s", stage="s1")

    kept, stats = filter_records([r_ok, r_dup, r_long, r_leak], eval_index=idx, max_chars=500)
    assert len(kept) == 1
    assert kept[0]["id"] == r_ok["id"]
    assert stats == {"input": 4, "dropped_dup": 1, "dropped_len": 1, "dropped_leak": 1, "kept": 1}


def test_mix_replay_ratio_and_determinism():
    curr = [{"id": f"c{i}", "stage": "s2"} for i in range(85)]
    prev = [{"id": f"p{i}", "stage": "s1"} for i in range(100)]
    m1 = mix_replay(curr, prev, replay_ratio=0.15, seed=42)
    m2 = mix_replay(curr, prev, replay_ratio=0.15, seed=42)
    assert m1 == m2
    n_replay = sum(1 for r in m1 if r.get("is_replay"))
    assert n_replay == 15
    assert len(m1) == 100


def test_translate_records_uses_cache(tmp_path):
    rec = convert_reasoning_row(
        {"Question": "What causes iron deficiency anemia?", "Complex_CoT": "Low iron stores.", "Response": "Blood loss or poor intake."},
        lang="en",
    )
    assert rec is not None
    calls = {"n": 0}

    def fake_translate(u: str, a: str) -> tuple[str, str]:
        calls["n"] += 1
        return "Nguyên nhân gây thiếu máu thiếu sắt là gì?", "Do mất máu hoặc thiếu sắt."

    cache = tmp_path / "cache.jsonl"
    out1 = translate_records_via_api([rec], cache_path=cache, translate_fn=fake_translate)
    out2 = translate_records_via_api([rec], cache_path=cache, translate_fn=fake_translate)
    assert calls["n"] == 1
    assert out1[0]["messages"][1]["content"] == out2[0]["messages"][1]["content"]


def test_resolve_stages_from_sft_yaml():
    cfg = load_config("configs/sft.yaml")
    plans = resolve_stages(cfg)
    assert [p["name"] for p in plans] == ["s1_domain", "s2_instruction", "s3_reasoning"]
    assert [p["init_adapter"] for p in plans] == [None, "models/sft_s1", "models/sft_s12"]
    assert plans[0]["lr"] == 1.5e-5

    high = resolve_stages(cfg, lr_preset="high")
    assert [p["lr"] for p in high] == [
        LR_PRESETS["high"]["s1_domain"],
        LR_PRESETS["high"]["s2_instruction"],
        LR_PRESETS["high"]["s3_reasoning"],
    ]

    only_s2 = resolve_stages(cfg, stage_name="s2_instruction")
    assert len(only_s2) == 1
    assert only_s2[0]["init_adapter"] == "models/sft_s1"


def test_format_chat_messages_fallback():
    class DummyTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    out = format_chat_messages([{"role": "user", "content": "hi"}], DummyTok())
    assert out == "user:hi"


def test_build_eval_overlap_index_checks_both_splits_and_fails_if_missing(tmp_path):
    vi_path = tmp_path / "vm14k_eval.jsonl"
    zh_path = tmp_path / "cmexam_eval.jsonl"
    write_jsonl(vi_path, [{"id": "v1", "question": "Bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ"}])
    write_jsonl(zh_path, [{"id": "z1", "question": "患者男性65岁劳力性心绞痛休息后缓解既往高血压病史十年"}])

    idx = build_eval_overlap_index([vi_path, zh_path])
    assert idx.check("Bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ")["leak"]
    assert idx.check("患者男性65岁劳力性心绞痛休息后缓解既往高血压病史十年")["leak"]
    assert not idx.check("Câu hỏi y khoa hoàn toàn khác về tiêm chủng cho trẻ em")["leak"]

    with pytest.raises(FileNotFoundError):
        build_eval_overlap_index([vi_path, tmp_path / "missing_eval.jsonl"])


def test_post_translation_leakage_is_caught(tmp_path):
    vi_eval_q = "Bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ"
    idx = OverlapIndex([vi_eval_q], n=8)
    en_rec = convert_reasoning_row(
        {"Question": "65yo male with exertional chest pain relieved by rest.", "Complex_CoT": "Angina.", "Response": "Stable angina."},
        lang="en",
    )
    assert en_rec is not None
    # Before translation, English question does not match Vietnamese eval
    kept_before, _ = filter_records([en_rec], eval_index=idx)
    assert len(kept_before) == 1

    # After translation to Vietnamese, re-filtering catches the leak
    translated = translate_records_via_api(
        kept_before,
        cache_path=tmp_path / "s3_cache.jsonl",
        translate_fn=lambda u, a: (vi_eval_q, "Đau thắt ngực ổn định."),
    )
    kept_after, stats_after = filter_records(translated, eval_index=idx)
    assert len(kept_after) == 0
    assert stats_after["dropped_leak"] == 1
