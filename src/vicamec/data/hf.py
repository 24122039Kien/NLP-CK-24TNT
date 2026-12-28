"""Download Hugging Face datasets as their parquet export, cached under data/raw/hf/.

The parquet export also works for repos that only ship a loading script (huatuo_encyclopedia_qa),
which recent versions of `datasets` no longer run.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Iterable

HF_API = "https://huggingface.co/api/datasets"


def fetch_parquet(dataset: str, config: str, split: str, root: str | Path = "data/raw/hf") -> list[Path]:
    with urllib.request.urlopen(f"{HF_API}/{dataset}/parquet/{config}/{split}") as r:
        urls = json.load(r)
    paths = []
    for i, url in enumerate(urls):
        path = Path(root) / dataset.replace("/", "__") / config / split / f"{i}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        paths.append(path)
    return paths


def load_rows(dataset: str, config: str, splits: Iterable[str], root: str | Path = "data/raw/hf") -> list[dict]:
    import pandas as pd

    rows = []
    for split in splits:
        for p in fetch_parquet(dataset, config, split, root):
            rows += pd.read_parquet(p).to_dict("records")
    return rows
