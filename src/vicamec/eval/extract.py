"""Extract the chosen option letter from a model output.

Order of attempts:
  1. explicit marker  ("Đáp án: B", "Đáp án là (B)", "答案：B", "Answer: B") — last one wins;
  2. fallback: the last standalone option letter in the text.
The method used is returned so the failure / fallback rate can be reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKER = re.compile(
    r"(?:đáp\s*án(?:\s*(?:đúng|cuối\s*cùng))?|(?:正确)?答案|answer)"
    r"[\s\*]*(?:là|为|是|is)?\s*[:：]?\s*[\(\[\*\"'<【（]*\s*([A-Ha-h])(?![A-Za-z\u00C0-\u1EF9])",
    flags=re.IGNORECASE,
)
_STANDALONE = re.compile(r"(?<![A-Za-zÀ-ỹ])([A-H])(?![A-Za-zÀ-ỹ])")


@dataclass
class Extraction:
    letter: str | None
    method: str   # "marker" | "fallback" | "none"


def extract_answer(text: str, options: str = "ABCDE") -> Extraction:
    if not text:
        return Extraction(None, "none")
    hits = [m.group(1).upper() for m in _MARKER.finditer(text)]
    hits = [h for h in hits if h in options]
    if hits:
        return Extraction(hits[-1], "marker")
    loose = [m.group(1) for m in _STANDALONE.finditer(text) if m.group(1) in options]
    if loose:
        return Extraction(loose[-1], "fallback")
    return Extraction(None, "none")
