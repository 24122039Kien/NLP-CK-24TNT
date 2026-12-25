"""Data formatting, cleaning, leakage filtering and replay mixing for 3-stage SFT.

Each processed SFT record is stored as JSONL with OpenAI/Qwen chat messages:
  {"id": "...", "source": "...", "stage": "s1_domain", "messages": [...]}
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from ..data.leakage import OverlapIndex
from ..data.schema import MCQItem, read_jsonl, write_jsonl
from ..prompts import SYSTEM, direct_prompt

_WS = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text).replace("\r\n", "\n").replace("\r", "\n")
    s = _WS.sub(" ", s)
    s = _BLANK_LINES.sub("\n\n", s)
    return s.strip()


def make_id(prefix: str, text: str) -> str:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def make_chat_record(
    user_text: str,
    assistant_text: str,
    *,
    source: str,
    stage: str,
    system_prompt: str = SYSTEM["vi"],
    record_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    user_text = clean_text(user_text)
    assistant_text = clean_text(assistant_text)
    if len(user_text) < 8 or len(assistant_text) < 4:
        return None
    rec: dict[str, Any] = {
        "id": record_id or make_id(source, f"{user_text}\n{assistant_text}"),
        "source": source,
        "stage": stage,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }
    if meta:
        rec["meta"] = meta
    return rec


def record_text(rec: dict[str, Any]) -> str:
    """Concatenate user + assistant turns for length and overlap checks."""
    return "\n".join(m["content"] for m in rec["messages"] if m.get("role") != "system")


def _pick(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        if k in row and row[k] is not None:
            val = clean_text(row[k])
            if val:
                return val
    return ""


def convert_qa_row(
    row: dict[str, Any],
    *,
    source: str,
    stage: str,
    question_keys: tuple[str, ...] = ("question", "Question", "instruction", "input", "title"),
    answer_keys: tuple[str, ...] = ("answer", "Answer", "response", "Response", "output"),
    context_keys: tuple[str, ...] = ("context", "Context", "passage", "article"),
) -> dict[str, Any] | None:
    q = _pick(row, question_keys)
    a = _pick(row, answer_keys)
    ctx = _pick(row, context_keys)
    if not q or not a:
        return None
    if ctx and ctx not in q:
        user = f"Ngữ cảnh y khoa:\n{ctx}\n\nCâu hỏi:\n{q}"
    else:
        user = q
    return make_chat_record(user, a, source=source, stage=stage)


def convert_mcq_item(item: MCQItem, *, stage: str = "s2_instruction") -> dict[str, Any] | None:
    """Format an MCQItem using the exact direct prompt and 'Đáp án: X' target."""
    return make_chat_record(
        direct_prompt(item),
        f"Đáp án: {item.answer}",
        source=item.source or "mcq",
        stage=stage,
        system_prompt=SYSTEM.get(item.lang, SYSTEM["vi"]),
        record_id=f"mcq_{item.id}",
    )


def convert_reasoning_row(
    row: dict[str, Any],
    *,
    source: str = "medical_o1_sft",
    stage: str = "s3_reasoning",
    lang: str = "vi",
) -> dict[str, Any] | None:
    q = _pick(row, ("Question", "question"))
    cot = _pick(row, ("Complex_CoT", "cot", "reasoning", "thought"))
    resp = _pick(row, ("Response", "response", "answer"))
    if not q or not resp:
        return None
    if cot:
        if lang == "vi":
            assistant = f"Quá trình suy luận:\n{cot}\n\nKết luận:\n{resp}"
        else:
            assistant = f"Reasoning:\n{cot}\n\nConclusion:\n{resp}"
    else:
        assistant = resp
    sys_prompt = SYSTEM["vi"] if lang == "vi" else "You are a medical expert."
    return make_chat_record(q, assistant, source=source, stage=stage, system_prompt=sys_prompt)


def filter_records(
    records: Iterable[dict[str, Any]],
    *,
    eval_index: OverlapIndex | None = None,
    min_ratio: float = 0.5,
    max_chars: int = 3600,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate, enforce length cap, and remove records overlapping eval_index.

    max_chars=3600 approximates ~1,024 tokens for Vietnamese/English medical text.
    """
    seen_ids: set[str] = set()
    kept: list[dict[str, Any]] = []
    stats = {"input": 0, "dropped_dup": 0, "dropped_len": 0, "dropped_leak": 0, "kept": 0}
    for rec in records:
        if rec is None:
            continue
        stats["input"] += 1
        rid = rec["id"]
        if rid in seen_ids:
            stats["dropped_dup"] += 1
            continue
        seen_ids.add(rid)
        txt = record_text(rec)
        if len(txt) > max_chars:
            stats["dropped_len"] += 1
            continue
        if eval_index is not None:
            user_txt = next((m["content"] for m in rec["messages"] if m["role"] == "user"), txt)
            if eval_index.check(user_txt, min_ratio=min_ratio)["leak"] or eval_index.check(txt, min_ratio=min_ratio)["leak"]:
                stats["dropped_leak"] += 1
                continue
        kept.append(rec)
    stats["kept"] = len(kept)
    return kept, stats


def build_eval_overlap_index(eval_jsonls: str | Path | Iterable[str | Path], n: int = 8) -> OverlapIndex:
    """Build an OverlapIndex from one or more eval MCQItem JSONL files.

    Raises FileNotFoundError if any eval file is missing, and ValueError if empty.
    """
    paths = [Path(eval_jsonls)] if isinstance(eval_jsonls, (str, Path)) else [Path(p) for p in eval_jsonls]
    if not paths:
        raise ValueError("At least one eval JSONL file is required for leakage checking.")
    corpus: list[str] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required eval file missing: {path}. Run `python scripts/prepare_eval.py` first."
            )
        rows = [row["question"] for row in read_jsonl(path) if row.get("question")]
        if not rows:
            raise ValueError(f"Eval file contains no questions: {path}")
        corpus.extend(rows)
    return OverlapIndex(corpus, n=n)


def sample_records(records: list[dict[str, Any]], limit: int, seed: int = 42) -> list[dict[str, Any]]:
    if limit <= 0 or len(records) <= limit:
        return list(records)
    rng = random.Random(seed)
    idx = rng.sample(range(len(records)), limit)
    return [records[i] for i in idx]


def mix_replay(
    current: list[dict[str, Any]],
    previous: list[dict[str, Any]],
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Interleave replay samples from previous stage(s) into the current stage."""
    if not previous or replay_ratio <= 0:
        out = list(current)
        random.Random(seed).shuffle(out)
        return out
    n_replay = min(len(previous), max(1, round(len(current) * replay_ratio / max(1e-6, 1.0 - replay_ratio))))
    rng = random.Random(seed)
    replay = [dict(r, is_replay=True) for r in rng.sample(previous, n_replay)]
    combined = list(current) + replay
    rng.shuffle(combined)
    return combined


def translate_records_via_api(
    records: list[dict[str, Any]],
    *,
    cache_path: str | Path,
    translate_fn: Callable[[str, str], tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Translate user+assistant text of S3 records to Vietnamese with JSONL resume cache."""
    cache_path = Path(cache_path)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in read_jsonl(cache_path):
            cached[row["id"]] = row

    if translate_fn is None:
        translate_fn = _openai_translator()

    out: list[dict[str, Any]] = []
    for rec in records:
        rid = rec["id"]
        if rid in cached:
            out.append(cached[rid])
            continue
        user_txt = next(m["content"] for m in rec["messages"] if m["role"] == "user")
        asst_txt = next(m["content"] for m in rec["messages"] if m["role"] == "assistant")
        vi_user, vi_asst = translate_fn(user_txt, asst_txt)
        vi_rec = make_chat_record(
            vi_user,
            vi_asst,
            source=f"{rec['source']}_vi",
            stage=rec["stage"],
            system_prompt=SYSTEM["vi"],
            record_id=rid,
        )
        if vi_rec is not None:
            cached[rid] = vi_rec
            out.append(vi_rec)
            write_jsonl(cache_path, cached.values())
    return out


def _openai_translator() -> Callable[[str, str], tuple[str, str]]:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set in .env or environment.")
    base_url = os.getenv("LLM_API_BASE", "https://api.deepseek.com").strip()
    model = os.getenv("LLM_API_MODEL", "deepseek-chat").strip()
    client = OpenAI(api_key=api_key, base_url=base_url)

    def _call(user_txt: str, asst_txt: str) -> tuple[str, str]:
        prompt = (
            "Dịch chính xác cặp câu hỏi và lời giải suy luận y khoa sau từ tiếng Anh sang tiếng Việt. "
            "Giữ nguyên thuật ngữ y khoa chuẩn, cấu trúc rõ ràng, không thêm bớt thông tin.\n"
            "Trả về đúng định dạng:\n"
            "===CÂU HỎI===\n<bản dịch câu hỏi>\n"
            "===LỜI GIẢI===\n<bản dịch lời giải>\n\n"
            f"[Question]\n{user_txt}\n\n[Answer]\n{asst_txt}"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        text = resp.choices[0].message.content or ""
        if "===CÂU HỎI===" in text and "===LỜI GIẢI===" in text:
            _, rest = text.split("===CÂU HỎI===", 1)
            q_vi, a_vi = rest.split("===LỜI GIẢI===", 1)
            return clean_text(q_vi), clean_text(a_vi)
        return clean_text(user_txt), clean_text(text)

    return _call
