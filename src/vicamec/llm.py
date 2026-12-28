"""Text generation behind one interface, with a disk cache.

Backends
  vllm    batch inference on Kaggle/Colab (fp16, optional LoRA adapter)
  ollama  local GGUF model, for a small laptop GPU (no adapter support here)

Both receive the *same rendered prompt string* (Qwen3 chat template), so a change of
backend does not change the prompt. Every generation is cached under a hash of
model, adapter, prompt and sampling parameters: an interrupted run resumes, and
ablations that share an expert report do not pay for it twice. Token counts and
latency are stored with the text, so costs stay right when a result comes from cache.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Request:
    prompt: str                 # user message
    system: str = ""
    max_tokens: int = 768
    temperature: float = 0.0
    seed: int = 42


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float              # batch time / batch size (vllm); request time / parallelism (ollama)
    finish_reason: str = "stop"  # "length" = cut off at max_tokens


def render_qwen3(req: Request, thinking: bool = False) -> str:
    """Qwen3 chat template; an empty think block switches reasoning mode off."""
    out = f"<|im_start|>system\n{req.system}<|im_end|>\n" if req.system else ""
    out += f"<|im_start|>user\n{req.prompt}<|im_end|>\n<|im_start|>assistant\n"
    return out if thinking else out + "<think>\n\n</think>\n\n"


class Backend(Protocol):
    name: str

    def generate(self, requests: list[Request]) -> list[Generation]: ...


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", parallel: int = 4,
                 num_ctx: int = 4096, thinking: bool = False, timeout: int = 600) -> None:
        self.model, self.host, self.parallel = model, host.rstrip("/"), parallel
        self.num_ctx, self.thinking, self.timeout = num_ctx, thinking, timeout
        self.name = f"ollama:{model}"

    def _one(self, req: Request) -> Generation:
        body = {
            "model": self.model, "prompt": render_qwen3(req, self.thinking), "raw": True, "stream": False,
            "truncate": False, "shift": False,   # fail loudly instead of silently cutting a long prompt
            "options": {"temperature": req.temperature, "seed": req.seed, "num_predict": req.max_tokens,
                        "num_ctx": self.num_ctx, "stop": ["<|im_end|>"]},
        }
        http = urllib.request.Request(f"{self.host}/api/generate", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                with urllib.request.urlopen(http, timeout=self.timeout) as r:
                    d = json.load(r)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        return Generation(d["response"].strip(), d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                          (time.perf_counter() - t0) / self.parallel, d.get("done_reason", "stop"))

    def generate(self, requests: list[Request]) -> list[Generation]:
        with ThreadPoolExecutor(self.parallel) as ex:
            return list(ex.map(self._one, requests))


class VLLMBackend:
    def __init__(self, model: str, adapter: str | None = None, dtype: str = "float16", num_ctx: int = 8192,
                 thinking: bool = False, gpus: int = 1, gpu_memory_utilization: float = 0.9) -> None:
        from vllm import LLM

        self.thinking, self.adapter = thinking, adapter
        self.name = f"vllm:{model}:{dtype}"
        self.llm = LLM(model=model, dtype=dtype, max_model_len=num_ctx, tensor_parallel_size=gpus,
                       gpu_memory_utilization=gpu_memory_utilization, enable_lora=bool(adapter), max_lora_rank=16)

    def generate(self, requests: list[Request]) -> list[Generation]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        params = [SamplingParams(temperature=r.temperature, max_tokens=r.max_tokens, seed=r.seed,
                                 stop=["<|im_end|>"]) for r in requests]
        lora = LoRARequest("sft", 1, self.adapter) if self.adapter else None
        t0 = time.perf_counter()
        outs = self.llm.generate([render_qwen3(r, self.thinking) for r in requests], params, lora_request=lora)
        share = (time.perf_counter() - t0) / max(1, len(requests))
        return [Generation(o.outputs[0].text.strip(), len(o.prompt_token_ids), len(o.outputs[0].token_ids),
                           share, o.outputs[0].finish_reason or "stop") for o in outs]


class CachedLLM:
    """Backend + append-only JSONL cache. `chunk` limits what an interruption can lose."""

    def __init__(self, backend: Backend, cache_file: str | Path, adapter: str | None = None, chunk: int = 32) -> None:
        self.backend, self.chunk = backend, chunk
        self.tag = f"{backend.name}|{adapter or 'base'}|think={getattr(backend, 'thinking', False)}"
        self.path = Path(cache_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.store: dict[str, Generation] = {}
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):   # interrupted write: keep the next record on its own line
                with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                    f.write("\n")
            for line in text.splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = d.pop("key")
                self.store[key] = Generation(**d)

    def key(self, r: Request) -> str:
        raw = json.dumps([self.tag, r.system, r.prompt, r.max_tokens, r.temperature, r.seed], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def generate(self, requests: list[Request], label: str = "") -> list[Generation]:
        keys = [self.key(r) for r in requests]
        todo = list({k: r for k, r in zip(keys, requests) if k not in self.store}.items())
        t0 = time.perf_counter()
        for i in range(0, len(todo), self.chunk):
            part = todo[i : i + self.chunk]
            gens = self.backend.generate([r for _, r in part])
            with self.lock, open(self.path, "a", encoding="utf-8", newline="\n") as f:
                for (k, _), g in zip(part, gens):
                    self.store[k] = g
                    f.write(json.dumps({"key": k, **asdict(g)}, ensure_ascii=False) + "\n")
            print(f"  {label} {i + len(part)}/{len(todo)} new ({len(requests)} asked) "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        return [self.store[k] for k in keys]


def build_llm(cfg: dict, cache_file: str | Path) -> CachedLLM:
    m, e = cfg["model"], cfg["engine"]
    adapter, thinking = m.get("adapter"), m.get("enable_thinking", False)
    if e["backend"] == "ollama":
        if adapter:
            raise ValueError("the ollama backend runs the base model only; use --no-sft or the vllm backend")
        o = e["ollama"]
        backend = OllamaBackend(o["model"], o["host"], o["parallel"], o["num_ctx"], thinking)
        return CachedLLM(backend, cache_file, chunk=o["parallel"] * 8)
    if e["backend"] == "vllm":
        v = e["vllm"]
        if adapter and not Path(adapter).exists():
            raise FileNotFoundError(f"SFT adapter {adapter} not found (GĐ 2); pass --no-sft to use the base model")
        backend = VLLMBackend(m["backbone"], adapter, m["dtype"], v["num_ctx"], thinking, v["gpus"],
                              v["gpu_memory_utilization"])
        return CachedLLM(backend, cache_file, adapter, chunk=v["chunk"])
    raise ValueError(f"unknown backend {e['backend']!r}")
