"""End-to-end ViCAMEC inference: router -> experts -> judge loop -> consensus.

Flags planned for ablations (plan GĐ 5–6):
  --no-router              run every question with the chosen experts
  --experts cot,rag,kg     subset of experts
  --no-sft                 base model instead of the SFT adapter
  --consensus llm|vote     consensus method
  --max-rounds N           judge revision rounds (0 = no revision)
Per question it logs: router level, experts used, rounds, tokens, seconds.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("GĐ 5 — [K]")


if __name__ == "__main__":
    main()
