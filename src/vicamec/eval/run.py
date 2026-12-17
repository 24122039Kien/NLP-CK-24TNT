"""Run a system on an evaluation split and write results/<run_id>/.

Outputs (plan GĐ 1b):
  predictions.jsonl  one row per question: id, raw output, extracted letter,
                     extraction method, gold, correct, tokens, seconds
  metrics.json       accuracy, 95% bootstrap CI, by difficulty / specialty,
                     extraction failure rate

Usage: python -m vicamec.eval.run --config configs/baseline_zeroshot.yaml
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="vm14k_eval")
    ap.add_argument("--limit", type=int, default=None)
    ap.parse_args()
    raise NotImplementedError("GĐ 1b — [K]: load config, batch generate with vLLM, extract, score.")


if __name__ == "__main__":
    main()
