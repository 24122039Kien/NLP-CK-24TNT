"""Train Qwen3 LoRA and verify routing against vicamec.pipeline.assign_experts."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import load_config
from ..data import read_jsonl, write_jsonl
from ..data.prepare_training import canonical
from ..eval.run import load_split
from .routes import verify_routes
from .label import DATA, candidates, fingerprint, parse
from .mcs import DIMENSIONS, POLICY

LEVELS = list(POLICY)
DIFFICULTY = ["Easy", "Medium", "Challenging", "Hard"]


def validated(path, rows, model, seed):
    labels = list(read_jsonl(path))
    if [x["id"] for x in labels] != [x["id"] for x in rows] or len(set(x["id"] for x in labels)) != len(rows):
        raise ValueError(f"Missing, duplicate or reordered labels in {path}")
    for index, (x, row) in enumerate(zip(labels, rows)):
        code = "".join(str(x["scores"][d]) for d in DIMENSIONS) + x["reason_code"]
        if (x["fingerprint"] != fingerprint(row, model, seed) or x["model"] != model
                or x["lang"] != row["lang"] or x["seed"] != seed or x["request_seed"] != seed + index
                or any(x[k] != v for k, v in parse(code).items())):
            raise ValueError(f"Stale or invalid label {x['id']}")
    return [LEVELS.index(x["level"]) for x in labels]


def dataset(cfg):
    from sklearn.metrics import cohen_kappa_score

    rows = candidates(cfg)
    y = validated(Path(cfg["output"]), rows, cfg["teacher"], 42)
    again = random.Random(43).sample(rows, 100)
    repeat = validated(DATA / "router_repeat.jsonl", again, cfg["teacher"], 43)
    lookup = {row["id"]: v for row, v in zip(rows, y)}
    original = [lookup[r["id"]] for r in again]
    kappa = cohen_kappa_score(original, repeat, labels=[0, 1, 2])
    return rows, y, dict(n=100, agreement=sum(a == b for a, b in zip(original, repeat))/100,
                         kappa=float(kappa) if np.isfinite(kappa) else None)


def batches(ids, encoded, size, rng=None):
    order = sorted(ids, key=lambda i: len(encoded[i]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(groups)
    return groups


def encode(tok, texts, limit):
    return tok(texts, truncation=True, max_length=limit, add_special_tokens=False)["input_ids"]


def predict(model, tok, encoded, ids, batch):
    import torch
    model.eval()
    preds = {}
    with torch.inference_mode():
        for group in batches(ids, encoded, batch):
            x = tok.pad({"input_ids": [encoded[i] for i in group]}, return_tensors="pt").to(model.device)
            preds.update(zip(group, model(**x).logits.argmax(-1).tolist()))
    return [preds[i] for i in ids]


def metrics(y, pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return dict(n=len(y), accuracy=accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
                matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist())


def evaluate(model, tok, cfg, report):
    from scipy.stats import spearmanr
    config = load_config("configs/full.yaml")
    for split in ("vm14k_eval", "cmexam_eval"):
        canonical(split)
        items = load_split(config, split, None)
        inputs = encode(tok, [i.format_prompt() for i in items], cfg["max_seq_len"])
        pred = predict(model, tok, inputs, list(range(len(items))), cfg["batch_size"])
        rows = [{"id": item.id, "level": LEVELS[p]} for item, p in zip(items, pred)]
        write_jsonl(DATA / f"router_{split}.jsonl", rows)
        result = dict(n=len(items), counts=dict(Counter(r["level"] for r in rows)),
                      mean_experts=verify_routes(items, config, split))
        if split == "vm14k_eval":
            ranks = [DIFFICULTY.index(i.difficulty) for i in items]
            rho = spearmanr(ranks, pred).statistic
            table = np.zeros((4, 3), dtype=int)
            np.add.at(table, (ranks, pred), 1)
            result.update(difficulty_order=DIFFICULTY, matrix=table.tolist(),
                          spearman=float(rho) if np.isfinite(rho) else None)
        report[split] = result


def split_indices(rows, y, dev_ratio):
    """Keep the prompt pilot out of validation, stratify the rest by language and MCS."""
    from sklearn.model_selection import train_test_split

    ids = list(range(len(rows)))
    pilot = set(ids[:367]) | set(sorted(ids, key=lambda i: len(rows[i]["text"]))[-25:])
    eligible = [i for i in ids if i not in pilot]
    strata = [(rows[i]["lang"], y[i]) for i in eligible]
    train_ids, dev = train_test_split(eligible, test_size=round(len(rows)*dev_ratio),
                                      random_state=42, stratify=strata)
    return train_ids + sorted(pilot), dev


def train(base, adapter=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(42)
    config = load_config("configs/router.yaml")
    cfg = config["training"]
    rows, y, repeat = dataset(config["labelling"])
    train_ids, dev = split_indices(rows, y, cfg["dev_ratio"])
    if set(y) != {0, 1, 2}:
        raise ValueError("MCS labels do not cover all three classes")
    for split in ("vm14k_eval", "cmexam_eval"):
        canonical(split)
    write_jsonl(DATA / "router_membership.jsonl",
                (dict(id=rows[i]["id"], split=part)
                 for part, indexes in (("train", train_ids), ("dev", dev)) for i in indexes))
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(device, dtype, Counter(y), flush=True)
    revision = {"revision": cfg["revision"]} if base == cfg["model"] else {}
    tok = AutoTokenizer.from_pretrained(base, **revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, **revision, num_labels=3, dtype=dtype, pad_token_id=tok.pad_token_id,
        id2label=dict(enumerate(LEVELS)), label2id={k: i for i, k in enumerate(LEVELS)})
    model.config.use_cache = False
    params = cfg["lora"]
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type="SEQ_CLS", r=params["rank"], lora_alpha=params["alpha"],
            lora_dropout=params["dropout"], target_modules=["q_proj", "v_proj"],
            modules_to_save=["score"]))
    model.to(device)
    encoded = encode(tok, [r["text"] for r in rows], cfg["max_seq_len"])
    batch = cfg["batch_size"]
    truth = [y[i] for i in dev]
    training_counts = np.bincount([y[i] for i in train_ids], minlength=3)
    if min(training_counts) == 0:
        raise ValueError("No training support for an MCS class")
    weights = torch.tensor(np.sqrt(len(train_ids)/(3*training_counts)), dtype=torch.float32, device=device)
    majority = int(training_counts.argmax())
    report = dict(teacher=config["labelling"]["teacher"], student=cfg["model"], levels=LEVELS,
                  n_train=len(train_ids), n_dev=len(dev), labels=dict(Counter(LEVELS[v] for v in y)),
                  repeat=repeat, dev_majority=metrics(truth, [majority]*len(dev)),
                  train_class_weights=weights.tolist(), dtype=str(dtype), seed=42)
    report["label_counts_by_language"] = {
        lang: dict(Counter(LEVELS[v] for r, v in zip(rows, y) if r["lang"] == lang))
        for lang in ("vi", "zh")
    }
    report["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not adapter:
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["lr"])
        accum = cfg["grad_accum"]
        report["epochs"] = []
        best = -1.0
        for epoch in range(cfg["epochs"]):
            model.train()
            groups = batches(train_ids, encoded, batch, random.Random(42+epoch))
            for step, group in enumerate(groups, 1):
                x = tok.pad({"input_ids": [encoded[i] for i in group]}, return_tensors="pt").to(device)
                logits = model(**x).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([y[i] for i in group], device=device),
                                                        weight=weights, reduction='sum') / len(group)
                (loss / min(accum, len(groups) - ((step-1)//accum)*accum)).backward()
                if step % accum == 0 or step == len(groups):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if step % 100 == 0:
                    print(epoch+1, step, float(loss.detach()), flush=True)
            pred = predict(model, tok, encoded, dev, batch)
            report["epochs"].append(metrics(truth, pred))
            print(report["epochs"][-1], flush=True)
            if report["epochs"][-1]["macro_f1"] > best:
                best = report["epochs"][-1]["macro_f1"]
                report["selected_epoch"] = epoch+1
                model.save_pretrained(output)
                tok.save_pretrained(output)
        # Evaluate the selected checkpoint, including the learned classification head.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(output / "adapter_model.safetensors")))
    pred = predict(model, tok, encoded, dev, batch)
    report["dev"] = metrics(truth, pred)
    if not adapter and report["dev"] != report["epochs"][report["selected_epoch"]-1]:
        raise RuntimeError("Selected adapter did not reproduce its validation metrics")
    for lang in ("vi", "zh"):
        pairs = [(a, b) for i, a, b in zip(dev, truth, pred) if rows[i]["lang"] == lang]
        report["dev_"+lang] = metrics(*zip(*pairs))
    write_jsonl(DATA / "router_dev.jsonl", (dict(id=rows[i]["id"], gold=LEVELS[t], level=LEVELS[p])
                                           for i, t, p in zip(dev, truth, pred)))
    evaluate(model, tok, cfg, report)
    name = "router_reload" if adapter else "router_eval"
    path = (DATA if adapter else Path("results")) / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", help="Load saved LoRA and rerun evaluation only")
    args = parser.parse_args()
    train(args.base, args.adapter)
