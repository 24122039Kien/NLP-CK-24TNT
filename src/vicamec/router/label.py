"""Label fixed training candidates using a local Ollama teacher, without gold answers."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import requests
import yaml

from ..data import MCQItem, read_jsonl
from .mcs import DIMENSIONS, WEIGHTS, mcs_level, mcs_score

DATA = Path("data/processed")
REASONS = {
    "A": "Kiến thức trực tiếp, ít dữ kiện lâm sàng.",
    "B": "Triệu chứng điển hình của bệnh thường gặp.",
    "C": "Triệu chứng không đặc hiệu hoặc mô tả thiếu.",
    "D": "Bệnh hiếm hoặc biểu hiện bất thường.",
    "E": "Nhiều bệnh kèm hoặc nhiều hệ cơ quan.",
    "F": "Phải phân biệt chẩn đoán hoặc diễn giải xét nghiệm.",
}
PROMPT = """你是中越双语医学试题评审员。按CAMEC标准对这道题的临床复杂度评分，不要回答试题。
每项独立给0到3分。选出主要依据：A 直接知识，B 常见典型病，C 症状不明确，D 罕见疾病，E 多系统或合并症，F 鉴别诊断或检查。
symptom_ambiguity：0 无症状相关，1 典型明确，2 多个非特异症状，3 高度模糊或资料缺失。
disease_rarity：0 无疾病或极常见，1 常见病，2 不常见疾病，3 罕见病。
comorbidity_risk：0 无，1 可能有并发症，2 多病史或多系统，3 复杂共病。
diagnostic_uncertainty：0 直接回忆，1 简单推断，2 需要鉴别或检查，3 复杂鉴别和多项检查。
Chấm riêng bốn điểm 0–3 theo độ mơ hồ triệu chứng, độ hiếm, bệnh kèm và bất định chẩn đoán.
对于纯知识题，没有提到的临床情况不得臆测。对需要鉴别的病例，结合题干和选项评分。
参考 CAMEC 示例（按四项顺序评分）：
单纯询问哪种物质不供能 → [2,0,0,0]，A。
骨质疏松合并多种慢性病 → [2,0,3,1]，E。
心脏病患者出现精神症状，需复杂鉴别诊断 → [2,1,3,3]，F。
输出JSON对象，scores为四个整数，reason为主要依据的字母。
Chấm theo từng tiêu chí, không chọn đáp án."""


def candidates(cfg):
    if tuple(cfg["weights"]) != WEIGHTS or cfg["thresholds"] != {"low": 1.0, "high": 2.0}:
        raise ValueError("Unexpected MCS policy in configs/router.yaml")
    rng = random.Random(42)
    rows = []
    for lang in ("vi", "zh"):
        path = DATA / f"router_{lang}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["sha256"][lang]:
            raise ValueError(f"Rebuild {path} from the verified data preparation branch")
        pool = list(read_jsonl(path))
        for d in rng.sample(pool, cfg["n_" + lang]):
            item = MCQItem.from_dict(d)
            rows.append({"id": item.id, "lang": lang, "text": item.format_prompt()})
    rng.shuffle(rows)
    return rows


def parse(code):
    if not isinstance(code, str) or not re.fullmatch("[0-3]{4}[A-F]", code):
        raise ValueError(f"Invalid MCS code: {code!r}")
    scores = dict(zip(DIMENSIONS, map(int, code[:4])))
    score = round(mcs_score(scores), 8)
    return dict(scores=scores, mcs=score, level=mcs_level(score), reason_code=code[4],
                reasoning=REASONS[code[4]])


def ask(batch, model, seed):
    if len(batch) != 1:
        raise ValueError("Use one question per request")
    props = {"scores": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2, 3]},
                        "minItems": 4, "maxItems": 4},
             "reason": {"type": "string", "enum": list(REASONS)}}
    schema = {"type": "object", "properties": props, "required": list(props)}
    text = batch[0]["text"]
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": text}],
            "options": {"num_ctx": 4096, "num_predict": 100,
                        "temperature": 0.35, "seed": seed}}
    response = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=420)
    response.raise_for_status()
    res = response.json()
    if res.get("prompt_eval_count", 0) > 3900:
        raise ValueError("Context limit")
    record = json.loads(res["message"]["content"])
    scores = record["scores"]
    if (not isinstance(scores, list) or len(scores) != 4 or
            any(type(v) is not int for v in scores) or record["reason"] not in REASONS):
        raise ValueError("Invalid teacher output")
    return [parse("".join(map(str, scores)) + record["reason"])]


def fingerprint(row, model, seed):
    return hashlib.sha256(f"{model}|{PROMPT}|{seed}|{row['text']}".encode()).hexdigest()


def label_questions(rows, path, model, seed):
    previous = list(read_jsonl(path)) if path.exists() else []
    saved = {r["id"]: r for r in previous}
    if len(previous) != len(saved):
        raise ValueError(f"Duplicate IDs in {path}")
    if list(saved) != [r["id"] for r in rows[:len(saved)]]:
        raise ValueError(f"Stale IDs in {path}")
    for row in rows[:len(saved)]:
        if fingerprint(row, model, seed) != saved[row["id"]]["fingerprint"]:
            raise ValueError(f"Stale labels in {path}")
    for start in range(len(saved), len(rows)):
        row = rows[start]
        for attempt in range(4):
            try:
                label, = ask([row], model, seed + start)
                break
            except (ValueError, KeyError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        record = dict(id=row["id"], lang=row["lang"], model=model, seed=seed,
                      request_seed=seed+start, fingerprint=fingerprint(row, model, seed), **label)
        with path.open("a", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        saved[row["id"]] = record
        if (start+1) % 50 == 0 or start+1 == len(rows):
            print(start+1, Counter(r["level"] for r in saved.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/router.yaml").read_text(encoding="utf8"))["labelling"]
    rows = candidates(cfg)
    teacher = cfg["teacher"]
    if args.pilot:
        for i in range(24):
            print([(r["level"], list(r["scores"].values()), r["reason_code"])
                   for r in ask(rows[i:i+1], teacher, 42+i)], flush=True)
    else:
        label_questions(rows, Path(cfg["output"]), teacher, 42)
        label_questions(random.Random(43).sample(rows, 100), DATA / "router_repeat.jsonl",
                        teacher, 43)
