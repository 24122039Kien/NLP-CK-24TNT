"""Batch LLM wrapper (vLLM / Ollama) with incremental JSONL caching and T4 speed benchmarking.

Usage (M1 throughput benchmark on Kaggle T4):
    python -m claims.llm --config configs/claims.yaml --benchmark --out results/t4_speed_benchmark.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import yaml


def load_config(path: str | Path = "configs/claims.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


@dataclass(frozen=True)
class Request:
    prompt: str
    system: str = ""
    max_new_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 42

    def cache_key(self, model_id: str, enable_thinking: bool = False) -> str:
        payload = json.dumps(
            {
                "model": model_id,
                "thinking": enable_thinking,
                "system": self.system,
                "prompt": self.prompt,
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "seed": self.seed,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class Generation:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    finish_reason: str = "stop"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Generation":
        return cls(**d)


class LLMBackend(Protocol):
    model_id: str
    enable_thinking: bool
    chunk_size: int

    def generate_batch(self, requests: Sequence[Request]) -> list[Generation]: ...


class VLLMBackend:
    """Offline batched vLLM engine (fp16 on Kaggle T4, thinking mode off by default)."""

    def __init__(
        self,
        model_id: str,
        *,
        dtype: str = "float16",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
        enable_thinking: bool = False,
        chunk_size: int = 64,
        quantization: str | None = None,
    ) -> None:
        from vllm import LLM

        self.model_id = model_id
        self.enable_thinking = enable_thinking
        self.chunk_size = chunk_size
        kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": dtype,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
            "trust_remote_code": True,
        }
        if quantization:
            kwargs["quantization"] = quantization
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()

    def _format_prompt(self, req: Request) -> str:
        messages = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.prompt})
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def generate_batch(self, requests: Sequence[Request]) -> list[Generation]:
        from vllm import SamplingParams

        if not requests:
            return []
        formatted = [self._format_prompt(r) for r in requests]
        params = [
            SamplingParams(
                temperature=r.temperature,
                max_tokens=r.max_new_tokens,
                seed=r.seed,
            )
            for r in requests
        ]
        t0 = time.perf_counter()
        outputs = self._llm.generate(formatted, params, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        per_req = elapsed / max(1, len(outputs))
        gens: list[Generation] = []
        for out in outputs:
            cand = out.outputs[0]
            gens.append(
                Generation(
                    text=cand.text.strip(),
                    prompt_tokens=len(out.prompt_token_ids or []),
                    output_tokens=len(cand.token_ids or []),
                    seconds=round(per_req, 4),
                    finish_reason=str(cand.finish_reason or "stop"),
                )
            )
        return gens


class OllamaBackend:
    """Local Ollama HTTP backend for laptop prototyping (4-bit; never mixed with fp16 report runs)."""

    def __init__(
        self,
        model_id: str,
        *,
        host: str = "http://127.0.0.1:11434",
        num_ctx: int = 4096,
        enable_thinking: bool = False,
        chunk_size: int = 8,
    ) -> None:
        self.model_id = model_id
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.enable_thinking = enable_thinking
        self.chunk_size = chunk_size

    def _call_one(self, req: Request) -> Generation:
        messages = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.prompt})
        body = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "think": self.enable_thinking,
            "options": {
                "temperature": req.temperature,
                "num_predict": req.max_new_tokens,
                "num_ctx": self.num_ctx,
                "seed": req.seed,
            },
        }
        data = json.dumps(body).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(http_req, timeout=300) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        msg = (res.get("message") or {}).get("content", "").strip()
        return Generation(
            text=msg,
            prompt_tokens=int(res.get("prompt_eval_count") or 0),
            output_tokens=int(res.get("eval_count") or 0),
            seconds=round(elapsed, 4),
            finish_reason=str(res.get("done_reason") or "stop"),
        )

    def generate_batch(self, requests: Sequence[Request]) -> list[Generation]:
        return [self._call_one(r) for r in requests]


class CachedLLM:
    """Chunked batch executor with append-only JSONL cache for crash-safe resumption."""

    def __init__(self, backend: LLMBackend, cache_path: str | Path | None = None) -> None:
        self.backend = backend
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, Generation] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self._cache[row["key"]] = Generation.from_dict(row["gen"])

    def _append_cache(self, entries: Iterable[tuple[str, Generation]]) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8", newline="\n") as f:
            for key, gen in entries:
                f.write(json.dumps({"key": key, "gen": gen.to_dict()}, ensure_ascii=False) + "\n")

    def generate(self, requests: Sequence[Request], *, use_cache: bool = True) -> list[Generation]:
        if not requests:
            return []
        keys = [r.cache_key(self.backend.model_id, self.backend.enable_thinking) for r in requests]
        results: list[Generation | None] = [None] * len(requests)
        missing_idx: list[int] = []
        missing_keys: dict[str, list[int]] = {}

        for i, key in enumerate(keys):
            if use_cache and key in self._cache:
                results[i] = self._cache[key]
            else:
                if key not in missing_keys:
                    missing_keys[key] = [i]
                    missing_idx.append(i)
                else:
                    missing_keys[key].append(i)

        chunk_size = max(1, int(getattr(self.backend, "chunk_size", 64)))
        for start in range(0, len(missing_idx), chunk_size):
            batch_indices = missing_idx[start : start + chunk_size]
            batch_reqs = [requests[i] for i in batch_indices]
            gens = self.backend.generate_batch(batch_reqs)
            to_save: list[tuple[str, Generation]] = []
            for idx, gen in zip(batch_indices, gens):
                key = keys[idx]
                for target_i in missing_keys[key]:
                    results[target_i] = gen
                if use_cache:
                    self._cache[key] = gen
                    to_save.append((key, gen))
            if to_save:
                self._append_cache(to_save)

        return [g for g in results if g is not None]


def build_llm(
    cfg: dict[str, Any],
    *,
    model_role: str = "main",
    backend_override: str | None = None,
    cache_path: str | Path | None = None,
) -> CachedLLM:
    engine = cfg.get("engine", {})
    backend_name = backend_override or engine.get("backend", "vllm")
    enable_thinking = bool(engine.get("enable_thinking", False))
    models = cfg.get("models", {})
    model_id = models.get(model_role, models.get("main", "Qwen/Qwen3-4B"))

    if backend_name == "vllm":
        vc = engine.get("vllm", {})
        quant = "awq" if "awq" in model_id.lower() else None
        backend: LLMBackend = VLLMBackend(
            model_id=model_id,
            dtype=str(engine.get("dtype", "float16")),
            max_model_len=int(vc.get("max_model_len", 8192)),
            gpu_memory_utilization=float(vc.get("gpu_memory_utilization", 0.90)),
            tensor_parallel_size=int(vc.get("tensor_parallel_size", 1)),
            enable_thinking=enable_thinking,
            chunk_size=int(vc.get("chunk_size", 64)),
            quantization=quant,
        )
    elif backend_name == "ollama":
        oc = engine.get("ollama", {})
        backend = OllamaBackend(
            model_id=str(oc.get("model", model_id)),
            host=str(oc.get("host", "http://127.0.0.1:11434")),
            num_ctx=int(oc.get("num_ctx", 4096)),
            enable_thinking=enable_thinking,
            chunk_size=int(oc.get("chunk_size", 8)),
        )
    else:
        raise ValueError(f"Unsupported backend: {backend_name!r}")

    return CachedLLM(backend, cache_path=cache_path)


SAMPLE_BENCHMARK_PASSAGES = [
    (
        "Type IIx skeletal muscle fibers rely primarily on anaerobic glycolysis, exhibit high myosin "
        "ATPase activity, and fatigue rapidly during maximal sprinting, whereas type I fibers are "
        "oxidative and fatigue-resistant."
    ),
    (
        "During acute exercise, increased sympathetic nervous system activity releases acetylcholine "
        "at preganglionic synapses in the adrenal medulla, stimulating chromaffin cells to secrete "
        "epinephrine into the bloodstream."
    ),
    (
        "Severe internal hemorrhage reduces venous return and stroke volume, triggering baroreceptor-"
        "mediated sympathetic activation that produces tachycardia, tachypnea, hypotension, and "
        "altered mental status rather than bradycardia."
    ),
    (
        "Angiotensin-converting enzyme inhibitors reduce intraglomerular pressure by preferentially "
        "dilating the efferent arteriole and slow the progression of diabetic nephropathy."
    ),
    (
        "Early cast-related complaints, including disproportionate pain and tightness, are associated "
        "with an increased risk of developing complex regional pain syndrome after distal radius fracture."
    ),
    (
        "Helicobacter pylori colonizes the gastric mucosa by producing urease, which hydrolyzes urea "
        "into ammonia and carbon dioxide to neutralize surrounding gastric acid."
    ),
    (
        "In autosomal recessive inheritance, two heterozygous carrier parents have a 25 percent risk "
        "per pregnancy of having an affected child and a 50 percent chance of having an unaffected carrier."
    ),
    (
        "Metformin decreases hepatic gluconeogenesis primarily by activating AMP-activated protein "
        "kinase and inhibiting mitochondrial respiratory-chain complex I."
    ),
]


def benchmark_throughput(
    llm: CachedLLM,
    passages: Sequence[str] = SAMPLE_BENCHMARK_PASSAGES,
    *,
    max_new_tokens: int = 1024,
    total_project_tokens: int = 30_000_000,
    n_gpus: int = 8,
) -> dict[str, Any]:
    """Measure output tokens/sec on Claim+Triple extraction (plan M1)."""
    from .prompts import SYSTEM_EXTRACTOR, prompt_extract_pass1

    reqs = [
        Request(
            prompt=prompt_extract_pass1(p),
            system=SYSTEM_EXTRACTOR,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        for p in passages
    ]
    t0 = time.perf_counter()
    gens = llm.generate(reqs, use_cache=False)
    wall = time.perf_counter() - t0
    prompt_toks = sum(g.prompt_tokens for g in gens)
    out_toks = sum(g.output_tokens for g in gens)
    tok_per_sec = out_toks / max(1e-6, wall)
    est_hours_8gpu = (total_project_tokens / max(1e-6, tok_per_sec * n_gpus)) / 3600.0
    return {
        "model": llm.backend.model_id,
        "enable_thinking": llm.backend.enable_thinking,
        "n_passages": len(passages),
        "wall_seconds": round(wall, 2),
        "prompt_tokens": prompt_toks,
        "output_tokens": out_toks,
        "mean_output_tokens_per_passage": round(out_toks / max(1, len(passages)), 1),
        "output_tokens_per_sec": round(tok_per_sec, 2),
        "est_hours_for_30M_tokens_on_8_gpus": round(est_hours_8gpu, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark LLM throughput (M1).")
    ap.add_argument("--config", default="configs/claims.yaml")
    ap.add_argument("--backend", choices=["vllm", "ollama"], default=None)
    ap.add_argument("--benchmark", action="store_true", help="Run 8-passage T4 speed benchmark.")
    ap.add_argument("--out", type=Path, default=Path("results/t4_speed_benchmark.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    llm = build_llm(cfg, backend_override=args.backend)
    if args.benchmark:
        report = benchmark_throughput(llm)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
