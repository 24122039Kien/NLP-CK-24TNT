"""Run a saved router on MCQItem JSONL without training labels or gold features."""
import argparse
from pathlib import Path

from ..config import load_config
from ..data import MCQItem, read_jsonl, write_jsonl
from .train import LEVELS, encode, predict


def inputs(path):
    rows = []
    seen = set()
    for r in read_jsonl(path):
        if r["id"] in seen or not r["options"]:
            raise ValueError(f"Duplicate ID or empty options: {r['id']}")
        seen.add(r["id"])
        # The dataclass requires a valid option. The placeholder never enters format_prompt.
        item = MCQItem(r["id"], r["lang"], r["question"], r["options"], next(iter(r["options"])))
        rows.append((item.id, item.format_prompt()))
    if not rows:
        raise ValueError("Empty input")
    return rows


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = load_config("configs/router.yaml")["training"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=cfg["output"])
    parser.add_argument("--base", default=cfg["model"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a different output path")
    rows = inputs(args.input)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    revision = {"revision": cfg["revision"]} if args.base == cfg["model"] else {}
    tok = AutoTokenizer.from_pretrained(args.base, **revision)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=3, dtype=dtype, pad_token_id=tok.pad_token_id, **revision)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter).to(device)
    encoded = encode(tok, [text for _, text in rows], cfg["max_seq_len"])
    pred = predict(model, tok, encoded, list(range(len(rows))), cfg["batch_size"])
    write_jsonl(args.output, (dict(id=uid, level=LEVELS[p]) for (uid, _), p in zip(rows, pred)))


if __name__ == "__main__":
    main()
