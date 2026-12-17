"""Common record format for every multiple-choice dataset (VM14K, CMExam, ...)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class MCQItem:
    id: str
    lang: str                       # "vi" | "zh"
    question: str
    options: dict[str, str]         # {"A": "...", "B": "...", ...}
    answer: str                     # gold option letter
    specialty: str | None = None
    difficulty: str | None = None   # VM14K difficulty level, if available
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.answer not in self.options:
            raise ValueError(f"{self.id}: answer {self.answer!r} not in options {list(self.options)}")

    def format_prompt(self) -> str:
        """Question followed by one option per line, e.g. 'A. ...'."""
        lines = [self.question.strip()]
        lines += [f"{k}. {v.strip()}" for k, v in sorted(self.options.items())]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MCQItem":
        return cls(**d)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
