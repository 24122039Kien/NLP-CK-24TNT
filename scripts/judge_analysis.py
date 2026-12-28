"""Numbers in report §6 that metrics.json does not hold: AUROC interval, score distribution,
effect of the number of revision rounds, and where vote and LLM synthesis differ.

    python scripts/judge_analysis.py results/local-q4/vm14k_eval/full__nosft__norouter__cot
"""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vicamec.data import read_jsonl  # noqa: E402
from vicamec.eval.metrics import accuracy, auroc, mcnemar  # noqa: E402
from vicamec.judge import weighted_vote  # noqa: E402

TAU = 8.0

rows = list(read_jsonl(Path(sys.argv[1]) / "predictions.jsonl"))


def right(r: dict, k: int) -> bool:
    """Would the vote be right if we stopped after at most k revisions?"""
    h = r["history"][min(k, r["rounds"])]
    return weighted_vote(h["answers"], h["totals"]) == r["gold"]


pairs = [(h["totals"][e], a == r["gold"]) for r in rows for h in r["history"][:1] if h["judge_ok"]
         for e, a in h["answers"].items()]
rng = random.Random(42)
boot = sorted(auroc(*zip(*(rng.choice(pairs) for _ in pairs))) for _ in range(300))
print(f"AUROC {auroc(*zip(*pairs))}  95% CI [{boot[7]:.2f}, {boot[292]:.2f}]")
print("most common totals:", Counter(s for s, _ in pairs).most_common(5), "of", len(pairs))
for name, label in (("right", True), ("wrong", False)):
    s = [s for s, y in pairs if y == label]
    print(f"{name} drafts accepted: {sum(x >= TAU for x in s)}/{len(s)} = {sum(x >= TAU for x in s) / len(s):.3f}")
for k in range(max(r["rounds"] for r in rows) + 1):
    print(f"accuracy after at most {k} revisions: {accuracy([right(r, k) for r in rows]):.3f}")
print("sent to revision:", sum(r["rounds"] > 0 for r in rows),
      " still below tau at the end:", sum(r["s_max"] < TAU for r in rows))
print("final vs first draft:", mcnemar([right(r, 99) for r in rows], [right(r, 0) for r in rows]))
print("LLM synthesis != vote:", sum(r["pred_llm"] != r["pred_vote"] for r in rows),
      mcnemar([r["pred_llm"] == r["gold"] for r in rows], [r["pred_vote"] == r["gold"] for r in rows]))
