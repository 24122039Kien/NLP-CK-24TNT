"""Records and files shared by all steps. Formats are listed in Docs/implementation_plan.md, section 8."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Claim:
    cid: str
    pid: str        # passage the claim was extracted from
    text: str
    subj: str
    pred: str
    obj: str


def load_config(path: str | Path = ROOT / "configs" / "claims.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """Read a jsonl file. A last line cut off by an interrupted run is ignored."""
    # A Unicode line separator inside a question is valid JSON, only newlines delimit records.
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"{path}: line {i + 1} is not valid JSON") from None
    return rows


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Append rows. A line cut off by an interrupted run is removed first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with path.open("ab+") as f:
        f.seek(0)
        old = f.read()
        if old and not old.endswith(b"\n"):
            f.truncate(old.rfind(b"\n") + 1)
        f.write(data.encode("utf-8"))


def shard_name(stem: str, shard: str) -> str:
    """'0/1' -> 'S4.jsonl'; '1/8' -> 'S4.1-of-8.jsonl', so parallel processes never share a file."""
    k, n = parse_shard(shard)
    return f"{stem}.jsonl" if n == 1 else f"{stem}.{k}-of-{n}.jsonl"


def parse_shard(shard: str) -> tuple[int, int]:
    k, n = (int(x) for x in shard.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"bad shard {shard!r}: expected k/n with 0 <= k < n")
    return k, n


def read_shards(folder: Path, stem: str) -> list[dict]:
    """All rows of <stem>.jsonl and <stem>.k-of-n.jsonl."""
    pattern = re.compile(re.escape(stem) + r"(\.\d+-of-\d+)?\.jsonl$")
    files = sorted(p for p in folder.glob(f"{stem}*.jsonl") if pattern.fullmatch(p.name)) if folder.exists() else []
    return [row for p in files for row in read_jsonl(p)]


def load_questions(split: str) -> list[dict]:
    return read_jsonl(PROCESSED / f"questions_{split}.jsonl")


def load_passages(split: str) -> dict[str, list[dict]]:
    return {r["id"]: r["passages"] for r in read_jsonl(PROCESSED / f"passages_{split}.jsonl")}


def load_claims(stem: str = "claims") -> dict[str, list[Claim]]:
    """Passage id -> claims, from claims.jsonl and its shards. The first copy of a passage wins."""
    out: dict[str, list[Claim]] = {}
    for row in read_shards(PROCESSED, stem):
        out.setdefault(row["pid"], [Claim(c["cid"], row["pid"], c["text"], c["subj"], c["pred"], c["obj"])
                                    for c in row["claims"]])
    return out
