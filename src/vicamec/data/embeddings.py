"""Local multilingual question embeddings for the leakage audit."""
from pathlib import Path

import numpy as np


def encode(texts, directory=Path("models/minilm")):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    import hashlib
    import json

    cache = Path("data/processed")
    cache.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    path = cache / f"minilm-int8-v1-{key}.npy"
    if path.exists():
        return np.load(path)
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    tok.enable_truncation(max_length=128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    session = ort.InferenceSession(str(directory / "model_quantized.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    ordered = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(texts), 64):
        ids = ordered[start:start + 64]
        batch = tok.encode_batch([texts[i] for i in ids])
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        values = {"input_ids": np.array([b.ids for b in batch], dtype=np.int64),
                  "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
        hidden = session.run(None, {p.name: values[p.name] for p in session.get_inputs()})[0]
        pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1)
        result[ids] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if start % 6400 == 0:
            print(f"Embedded {start}/{len(texts)}", flush=True)
    np.save(path, result)
    return result


def near_duplicates(evaluation, corpus, threshold=0.95):
    for start in range(0, len(corpus), 1024):
        scores = corpus[start:start + 1024] @ evaluation.T
        for offset in np.flatnonzero(scores.max(axis=1) > threshold):
            yield start + int(offset)
