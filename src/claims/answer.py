"""Answer the questions from a context (paper, section 4.2): one run in the original option order, the
others with shuffled options, greedy decoding. Predictions are stored as original option letters."""

from __future__ import annotations

import random
import re

from . import prompts

LETTERS = "ABCDEFGHIJ"
_MARKED = re.compile(r"(?:answer|đáp án)\s*(?:is|là)?\s*[:：]?\s*[\(\[<\"'*]*\s*([A-J])(?![A-Za-z])", re.IGNORECASE)
_ALONE = re.compile(r"\s*[\(\[<\"'*]*([A-J])(?:[\)\]>\"'*.:]|\s*$)")


def option_order(qid: str, letters: list[str], run: int, seed: int) -> list[str]:
    """Original letters in the order shown. Run 0 keeps the order. The shuffle depends only on the
    question and the run, so every system sees the same orders."""
    order = list(letters)
    if run:
        random.Random(f"{seed}|{qid}|{run}").shuffle(order)
    return order


def build_prompt(question: dict, context: str, run: int, seed: int) -> tuple[str, dict[str, str]]:
    """Prompt and the map {shown letter: original letter}. Options that cite each other by letter
    ("A and B are correct") keep their order in every run, because a shuffle would change their meaning."""
    order = option_order(question["id"], list(question["options"]), 0 if question.get("fixed_order") else run, seed)
    shown = dict(zip(LETTERS, order))
    options = {letter: question["options"][original] for letter, original in shown.items()}
    return prompts.answer(question["question"], options, context), shown


def parse_answer(text: str, shown: dict[str, str]) -> str | None:
    """Original letter of the reply, or None when no option can be read (counted as wrong)."""
    marked = _MARKED.findall(text)
    if marked:
        return shown.get(marked[-1].upper())
    alone = _ALONE.match(text)
    return shown.get(alone.group(1)) if alone else None


def answer_all(questions: list[dict], contexts: dict[str, str], engine, runs: int, max_tokens: int,
               seed: int) -> list[dict]:
    """One row per question and run: {id, run, answer, pred, raw}."""
    jobs = [(q, run, *build_prompt(q, contexts[q["id"]], run, seed)) for q in questions for run in range(runs)]
    raws = engine.generate([prompt for _, _, prompt, _ in jobs], max_tokens)
    return [{"id": q["id"], "run": run, "answer": q["answer"], "pred": parse_answer(raw, shown), "raw": raw}
            for (q, run, _, shown), raw in zip(jobs, raws, strict=True)]
