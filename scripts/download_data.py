"""Fetch pinned public snapshots and the local embedding model. Run from repo root."""
import hashlib
from pathlib import Path

import requests

FILES = {
    "vm.jsonl": ("AnonymouseV/VM14K", "f0c2a5372d91922620fdfb541fdb3cd284523e67", "tests/data-processed-shuffled0.jsonl"),
    "train.parquet": ("lengocquangLAB/VM14K", "4c762bc177ba5afcc284a80900cd4b09e2f4867f", "data/train-00000-of-00001.parquet"),
    "health.csv": ("tarudesu/ViHealthQA", "d90a62deedfc822a15de3f35535bb41474e4d3f4", "train.csv"),
    "medical.parquet": ("hungnm/vietnamese-medical-qa", "6201315cb45368b2285979497197faf09042a9c3", "data/train-00000-of-00001.parquet"),
    "aqa.parquet": ("tmnam20/ViMedAQA", "1b36d77118a7eb5a64d94be33d3b672dea45b989", "all/train-00000-of-00001.parquet"),
    **{f"{part}.json": ("fzkuji/CMExam", "a4aaeb2d9bc021bb358f45803776f5fe6a06ebe9", f"{part}.json")
       for part in ("train", "test")},
}

MODEL = "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900"
SHA256 = {
    "aqa.parquet": "6998713C61C316C7B683578FE192500FBB635A184583A68E82DE100B8B69BB44",
    "health.csv": "FB60DE543365AA387F88C987B5C94D2FFFA38E978CCC8B1CB5F629A662D77FEA",
    "medical.parquet": "E75CFB2522A654739BEFD79C9989C49C1C6CF80F808C439BAA5634ED3348CCD0",
    "test.json": "F618D52D8CA700471A86202D6B3C8E2AE6505F48E9BD290F63589B4A3CE1F74B",
    "train.json": "4D5B2BCCDB234B44109B776779E5999FFEE31B14D28F615F1825FCEA48CAD77E",
    "train.parquet": "9E020CB3C702BAF5005ACACF08BC8D47CF9260936D141DD702C6B520DE68F49A",
    "vm.jsonl": "688218341055536F032806BEB7F3B6D552D5429EEBE4620A581E9C861E05AEF4",
    "model_quantized.onnx": "66FC00F5F29AFCAFF34092E1BDD20008CA3918265A82FB9695A551E510CC4EBC",
    "tokenizer.json": "B60B6B43406A48BF3638526314F3D232D97058BC93472FF2DE930D43686FA441"
}


def valid(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper() == SHA256[path.name.removesuffix(".part")]


def download(path, url):
    if path.exists() and valid(path):
        return
    print("Downloading", path, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
    if not valid(tmp):
        raise ValueError(f"Checksum mismatch: {path}")
    tmp.replace(path)


def main():
    for name, (repo, rev, filename) in FILES.items():
        download(Path("data/raw") / name,
                 f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}")
    for name in ("tokenizer.json", "onnx/model_quantized.onnx"):
        download(Path("models/minilm") / Path(name).name, f"{MODEL}/{name}")


if __name__ == "__main__":
    main()
