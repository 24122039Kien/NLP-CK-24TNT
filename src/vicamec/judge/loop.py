"""Judge-guided iterative evaluation (CAMEC Algorithm 1): tau = 8, T_max = 3.

All questions still open are processed together: one batch for the experts, one for the
judge, per round. Round 0 is the first draft; T_max = 3 allows three revisions
(`while t <= T_max` in the paper); T_max = 0 scores the drafts without revising.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..data.schema import MCQItem
from ..eval.extract import extract_answer
from ..llm import CachedLLM, Generation, Request
from ..prompts import SYSTEM, expert_prompt, judge_prompt, revise_prompt
from .score import DEFAULT_WEIGHTS, ExpertScore, parse_judge_json


@dataclass
class Usage:
    """Cost of one stage for one question."""
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, g: Generation) -> None:
        self.calls += 1
        self.prompt_tokens += g.prompt_tokens
        self.output_tokens += g.output_tokens
        self.seconds += g.seconds


@dataclass
class Case:
    """State of one question through the loop."""
    item: MCQItem
    experts: list[str]
    contexts: dict[str, str] = field(default_factory=dict)
    reports: dict[str, str] = field(default_factory=dict)
    answers: dict[str, str | None] = field(default_factory=dict)
    scores: dict[str, ExpertScore] = field(default_factory=dict)
    totals: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)   # one entry per round
    judge_failures: int = 0                              # rounds without a usable judge reply
    usage: dict[str, Usage] = field(default_factory=dict)

    def spend(self, stage: str, g: Generation) -> None:
        self.usage.setdefault(stage, Usage()).add(g)

    @property
    def rounds(self) -> int:
        """Number of revisions that were made."""
        return len(self.history) - 1


def write_reports(cases: list[Case], llm: CachedLLM, gen: dict, revise: bool) -> None:
    jobs, reqs = [], []
    for c in cases:
        for e in c.experts:
            ctx = c.contexts.get(e, "")
            prompt = (revise_prompt(e, c.item, ctx, c.reports[e], c.scores[e].feedback)
                      if revise else expert_prompt(e, c.item, ctx))
            jobs.append((c, e))
            reqs.append(Request(prompt, SYSTEM[c.item.lang], gen["max_new_tokens"], gen["temperature"], gen["seed"]))
    for (c, e), g in zip(jobs, llm.generate(reqs, "revise" if revise else "experts")):
        c.reports[e] = g.text
        c.answers[e] = extract_answer(g.text, "".join(c.item.options)).letter
        c.spend("revise" if revise else e, g)


def score_reports(cases: list[Case], llm: CachedLLM, judge: dict, retries: int = 2) -> None:
    """Score every report; an unreadable reply is asked again with another seed.

    If all attempts fail the reports get 0, i.e. "not accepted": they are revised with a
    generic feedback, and in the final vote all experts weigh the same.
    """
    failed_ids: set[str] = set()
    pending = cases
    for attempt in range(retries + 1):
        reqs = [Request(judge_prompt(c.item, {e: c.reports[e] for e in c.experts}), SYSTEM[c.item.lang],
                        judge["max_new_tokens"], judge["temperature"], judge["seed"] + attempt) for c in pending]
        failed = []
        for c, g in zip(pending, llm.generate(reqs, "judge")):
            c.spend("judge", g)
            parsed = parse_judge_json(g.text, c.experts)
            if parsed is None:
                failed.append(c)
            else:
                c.scores = {s.expert: s for s in parsed}
        pending = failed
        if not pending:
            break
    for c in pending:
        failed_ids.add(c.item.id)
        c.judge_failures += 1
        c.scores = {e: ExpertScore(e, 0, 0, 0, "Kiểm tra lại suy luận và bằng chứng." if c.item.lang == "vi"
                                   else "请重新检查推理与证据。") for e in c.experts}
    weights = judge.get("weights", DEFAULT_WEIGHTS)
    for c in cases:
        c.totals = {e: round(s.total(weights), 4) for e, s in c.scores.items()}
        c.history.append({"answers": dict(c.answers), "totals": dict(c.totals),
                          "judge_ok": c.item.id not in failed_ids})


def run_rounds(cases: list[Case], llm: CachedLLM, gen: dict, judge: dict) -> None:
    """Algorithm 1 up to (not including) the consensus step. Updates cases in place."""
    write_reports(cases, llm, gen, revise=False)
    score_reports(cases, llm, judge)
    for t in range(1, judge["max_rounds"] + 1):
        open_cases = [c for c in cases if max(c.totals.values()) < judge["threshold"]]
        if not open_cases:
            break
        print(f"round {t}: {len(open_cases)}/{len(cases)} questions below tau", flush=True)
        write_reports(open_cases, llm, gen, revise=True)
        score_reports(open_cases, llm, judge)
