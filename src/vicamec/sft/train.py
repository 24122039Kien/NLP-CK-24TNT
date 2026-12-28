"""Train stage s1 -> s2 -> s3 with 4-bit QLoRA, saving an adapter after each stage.

Run on Kaggle/Colab T4 (fp16) from notebooks/02_sft.ipynb or CLI:
    python -m vicamec.sft.train --config configs/sft.yaml
    python -m vicamec.sft.train --config configs/sft.yaml --stage s1_domain --max-steps 10
    python -m vicamec.sft.train --config configs/sft.yaml --lr-preset high
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

from ..config import load_config
from ..data.schema import read_jsonl

# Paper LRs vs higher LoRA LRs (configs/sft.yaml note: retry if loss barely moves)
LR_PRESETS: dict[str, dict[str, float]] = {
    "paper": {"s1_domain": 1.5e-5, "s2_instruction": 1.0e-5, "s3_reasoning": 5.0e-6},
    "high": {"s1_domain": 1.0e-4, "s2_instruction": 5.0e-5, "s3_reasoning": 2.0e-5},
}

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def resolve_stages(
    cfg: dict[str, Any],
    *,
    stage_name: str | None = None,
    lr_preset: str | None = None,
) -> list[dict[str, Any]]:
    """Build ordered stage plans with chained `init_adapter` paths and LR overrides."""
    stages = cfg.get("stages") or []
    if lr_preset is not None and lr_preset not in LR_PRESETS:
        raise ValueError(f"Unknown lr_preset {lr_preset!r}; expected one of {sorted(LR_PRESETS)}")

    plans: list[dict[str, Any]] = []
    prev_output: str | None = None
    for st in stages:
        name = st["name"]
        lr = float(LR_PRESETS[lr_preset][name]) if (lr_preset and name in LR_PRESETS[lr_preset]) else float(st["lr"])
        plans.append(
            {
                "name": name,
                "data": st["data"],
                "output": st["output"],
                "lr": lr,
                "init_adapter": prev_output,
            }
        )
        prev_output = st["output"]

    if stage_name is not None:
        matched = [p for p in plans if p["name"] == stage_name]
        if not matched:
            raise ValueError(f"Unknown stage {stage_name!r}; expected one of {[p['name'] for p in plans]}")
        return matched
    return plans


def format_chat_messages(messages: list[dict[str, str]], tokenizer: Any) -> str:
    """Apply Qwen3 chat template with thinking disabled (falls back cleanly if unsupported)."""
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def _build_sft_trainer(
    *,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: Path,
    cfg: dict[str, Any],
    lr: float,
    max_steps: int,
    seed: int,
) -> Any:
    """Construct trl.SFTTrainer compatibly across trl 0.9–0.20+."""
    from trl import SFTConfig, SFTTrainer

    max_seq_len = int(cfg.get("max_seq_len", 1024))
    fp16 = bool(cfg.get("fp16", True))
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "per_device_train_batch_size": int(cfg.get("batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("grad_accum", 4)),
        "learning_rate": lr,
        "num_train_epochs": float(cfg.get("epochs_per_stage", 1)),
        "max_steps": max_steps,
        "lr_scheduler_type": str(cfg.get("scheduler", "cosine")),
        "warmup_ratio": 0.05,
        "logging_steps": 25,
        "save_strategy": "no",
        "fp16": fp16,
        "bf16": not fp16,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "max_grad_norm": 1.0,
        "seed": seed,
        "report_to": "none",
    }
    if "max_length" in sft_params:
        kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in sft_params:
        kwargs["max_seq_length"] = max_seq_len
    if "dataset_text_field" in sft_params:
        kwargs["dataset_text_field"] = "text"
    if "packing" in sft_params:
        kwargs["packing"] = False

    train_cfg = SFTConfig(**{k: v for k, v in kwargs.items() if k in sft_params})

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": train_cfg,
        "train_dataset": dataset,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params and "max_seq_length" not in sft_params and "max_length" not in sft_params:
        trainer_kwargs["max_seq_length"] = max_seq_len

    return SFTTrainer(**trainer_kwargs)


def train_stage(
    cfg: dict[str, Any],
    stage: dict[str, Any],
    *,
    max_steps: int = -1,
    limit: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one QLoRA SFT stage and save the resulting LoRA adapter + metrics."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    data_path = Path(stage["data"])
    if not data_path.exists():
        raise FileNotFoundError(f"SFT stage data missing: {data_path}. Run `python scripts/prepare_sft.py` first.")

    rows = list(read_jsonl(data_path))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No training records in {data_path}")

    base_model = cfg["base_model"]
    output_dir = Path(stage["output"])
    output_dir.mkdir(parents=True, exist_ok=True)
    init_adapter = stage.get("init_adapter")

    print(
        f"\n=== SFT Stage: {stage['name']} | samples={len(rows)} | lr={stage['lr']} "
        f"| init_adapter={init_adapter or 'base'} -> {output_dir} ==="
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    texts = [format_chat_messages(r["messages"], tokenizer) for r in rows]
    dataset = Dataset.from_dict({"text": texts})

    compute_dtype = torch.float16 if cfg.get("fp16", True) else torch.bfloat16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if init_adapter:
        init_path = Path(init_adapter)
        if not init_path.exists():
            raise FileNotFoundError(f"Previous stage adapter not found: {init_path}")
        model = PeftModel.from_pretrained(model, str(init_path), is_trainable=True)
    else:
        lora = cfg.get("lora", {})
        lora_cfg = LoraConfig(
            r=int(lora.get("rank", 16)),
            lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=DEFAULT_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)

    model.print_trainable_parameters()

    trainer = _build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        output_dir=output_dir,
        cfg=cfg,
        lr=float(stage["lr"]),
        max_steps=max_steps,
        seed=seed,
    )

    t0 = time.time()
    result = trainer.train()
    elapsed = round(time.time() - t0, 1)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {
        "stage": stage["name"],
        "base_model": base_model,
        "init_adapter": init_adapter,
        "output": str(output_dir),
        "n_samples": len(rows),
        "lr": float(stage["lr"]),
        "global_step": int(result.global_step),
        "train_loss": round(float(result.training_loss), 5),
        "seconds": elapsed,
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    # Free GPU memory before the next stage on T4
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--stage", default=None, help="Run only one stage (s1_domain | s2_instruction | s3_reasoning)")
    ap.add_argument("--lr-preset", choices=["paper", "high"], default=None, help="Override stage learning rates")
    ap.add_argument("--max-steps", type=int, default=-1, help="Cap steps per stage (e.g. 10 for a smoke test)")
    ap.add_argument("--limit", type=int, default=None, help="Cap training samples per stage")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    stages = resolve_stages(cfg, stage_name=args.stage, lr_preset=args.lr_preset)
    summary = []
    for st in stages:
        summary.append(train_stage(cfg, st, max_steps=args.max_steps, limit=args.limit, seed=args.seed))

    out_summary = Path("results/sft_train_summary.json")
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved summary to {out_summary}")


if __name__ == "__main__":
    main()
