# ViCAMEC — Complexity-Aware Multi-Expert Collaboration for Vietnamese Medical QA

**[Phân công nhóm 24–31/12 · việc cần làm, hạn và file bàn giao](PHAN_CONG.md)**

Final project for **Introduction to NLP** (topic `<LMxx>`, to be filled in).

We adapt **CAMEC** (Wu et al., ACL 2026, [2026.acl-long.1781](Docs/2026.acl-long.1781.pdf)) from Chinese to **Vietnamese** medical multiple-choice question answering. A Chinese subset is kept as a reference point to the original paper.

> **Status (2026-12-22):** evaluation sets, evaluation harness, baselines, judge loop, consensus and the end-to-end pipeline work. RAG and KG experts work on both test sets (B3 and KG-only run in full on the 4-bit model). SFT and the router are still stubs. See [Docs/implementation_plan.md](Docs/implementation_plan.md).
> **Deadline:** report due 2026-12-31 (no seminar).

> **Router update (2026-12-24)** — [Qwen3-0.6B training and evaluation](Docs/router.md) are complete. Both frozen splits have precomputed routes.

## Problem

**Input:** a medical multiple-choice question in Vietnamese (or Chinese) with options A–E.
**Output:** the chosen option, plus an explanation grounded in the model's reasoning, retrieved evidence or knowledge-graph facts.

Example (VM14K style):

```
Câu hỏi: Bệnh nhân nam 65 tuổi, đau thắt ngực khi gắng sức, đỡ khi nghỉ, tiền sử tăng huyết áp 10 năm.
Chẩn đoán phù hợp nhất là:
A. Nhồi máu cơ tim cấp   B. Đau thắt ngực ổn định   C. Viêm màng ngoài tim   D. Trào ngược dạ dày thực quản
→ Đáp án: B
```

## Method overview

```
question ──► Router (Qwen3-0.6B, LOW / MEDIUM / HIGH)
                │
                ├─ LOW    → CoT expert
                ├─ MEDIUM → CoT + RAG experts
                └─ HIGH   → CoT + RAG + KG experts
                                 │ (parallel reports, each ends with "Đáp án: X")
                                 ▼
                      LLM-as-a-Judge (correctness 0.6 · completeness 0.2 · safety 0.2)
                      ├─ max score < τ=8 → feedback → experts revise (≤ 3 rounds)
                      └─ else → score-weighted consensus → final answer
```

| Component | Original CAMEC | This project |
|---|---|---|
| Backbone | Qwen3-8B, bf16, RTX 4090 | Qwen3-4B, QLoRA 4-bit / fp16, free Kaggle/Colab T4 |
| Hierarchical SFT | 3 stages, ~340k Chinese samples | 3 stages, ~12k Vietnamese samples (domain → instruction → reasoning) |
| Router | Qwen3-0.6B, 8k questions labelled by DeepSeek-R1 | Qwen3-0.6B, ~4k questions labelled by an LLM API with the same MCS rubric |
| RAG expert | Milvus, 364k huatuo QA pairs | FAISS, Vietnamese medical QA corpora (ViMedAQA, ViHealthQA, …) |
| KG expert | Neo4j, 40k entities | Lightweight Vietnamese KG built from the corpus by LLM triple extraction (NetworkX) |
| Consensus | LLM synthesis | LLM synthesis **and** a deterministic score-weighted vote over options (compared) |
| Evaluation | CMExam, MedQA-CN, CMMLU-Med, CMB | **VM14K** (main, Vietnamese) + CMExam subset (reference) |

## Data

| Dataset | Use | Language | Notes |
|---|---|---|---|
| [VM14K](https://huggingface.co/datasets/AnonymouseV/VM14K) | evaluation (main) | vi | 12,488 public questions, 10,938 after cleaning; 4 difficulty levels, mostly LLM-assigned; licence: see [data/README.md](data/README.md) |
| [ViMedAQA](https://aclanthology.org/2024.acl-srw.31/), [ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA), [vietnamese-medical-qa](https://huggingface.co/datasets/hungnm/vietnamese-medical-qa) | SFT, RAG corpus, KG source | vi | open-ended QA |
| medical-o1-reasoning-SFT (subset, translated) | SFT stage 3 | en → vi | CoT supervision |
| CMExam (test subset), huatuo_encyclopedia_qa (subset) | Chinese reference run | zh | as in the paper |

Raw data is **not** committed (licences). Scripts in `scripts/` download and prepare it.

## Repository layout

```
NLP-CK-24TNT/
├── README.md
├── Docs/                  # requirements, reference paper, implementation plan
├── configs/               # base, baseline_{zeroshot,cot,rag}, full, sft, router (YAML)
├── scripts/               # download / prepare data, build indexes
├── src/vicamec/
│   ├── data/              # MCQItem schema, jsonl I/O, leakage checks
│   ├── sft/               # 3-stage QLoRA training
│   ├── router/            # MCS score + policy, API labelling, classifier
│   ├── experts/           # cot.py, rag.py, kg.py
│   ├── judge/             # scoring, refinement loop, consensus (LLM / weighted vote)
│   ├── prompts.py         # every prompt (vi, zh)
│   ├── llm.py             # vLLM / Ollama backends with a generation cache
│   ├── pipeline.py        # end-to-end inference
│   └── eval/              # answer extraction, metrics, baselines, tables, error sheets
├── tests/                 # pytest
├── notebooks/             # Kaggle/Colab entry points (01_baseline … 06_analysis)
├── data/                  # split id lists only; raw/processed/indexes are git-ignored
├── results/               # metrics.json / *.csv per run
└── report/                # ACL short-paper LaTeX source
```

## Complexity router

See [router results and instructions](Docs/router.md). After running `python scripts/prepare_eval.py`, use `python -m vicamec.router.routes` to restore both sets of expert assignments without retraining.

## Quick start

```bash
pip install -r requirements.txt     # laptop: data, eval, analysis
pip install -e .
python -m pytest                    # unit tests
cp .env.example .env                # put API keys here — never commit .env
```

Run the baselines and the pipeline (vLLM on Kaggle by default, `--backend ollama` on a laptop):

```bash
python scripts/prepare_eval.py                                      # evaluation sets
python -m vicamec.eval.run --config configs/baseline_zeroshot.yaml  # B1; --split cmexam_eval for Chinese
python -m vicamec.eval.run --config configs/baseline_cot.yaml       # B2
python -m vicamec.eval.run --config configs/baseline_rag.yaml       # B3, needs the RAG contexts
python -m vicamec.pipeline --config configs/full.yaml               # full system
python -m vicamec.pipeline --config configs/full.yaml --no-router --no-sft --experts cot,rag   # ablation
python -m vicamec.eval.analyze tables --dir results/kaggle-fp16/vm14k_eval --ref b1_zeroshot
python -m vicamec.eval.analyze errors --run results/kaggle-fp16/vm14k_eval/full                # 80 wrong answers
```

Runs resume after an interruption, and ablations reuse generations that are already cached.
On Kaggle/Colab: `pip install -r requirements-gpu.txt && pip install -e .`, or use the notebooks.
For the laptop backend, pull `hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M` into Ollama and set the address in
`configs/base.yaml` (`engine.ollama.host`). Laptop numbers are 4-bit and are stored apart from fp16 numbers.

GPU-heavy steps (SFT, router training, batch inference) run from `notebooks/` on Kaggle or Colab.
Files exchanged between the modules are described in [data/README.md](data/README.md).

## Evaluation

- **Accuracy**: overall, by VM14K difficulty level and by specialty.
- **Efficiency**: average experts per question, judge rounds, generated tokens and wall-clock time.
- **Router**: agreement with held-out MCS labels; comparison with VM14K difficulty (LLM-assigned) and with base-model accuracy per level.
- **Ablations**: SFT on/off, each expert removed, router on/off, LLM synthesis vs weighted vote.

## Contributing

Work on your own branch and open a pull request into `main`. Branch names, commit messages and the workflow
are described in [CONTRIBUTING.md](CONTRIBUTING.md) (Vietnamese).

## Team

| Member | Role |
|---|---|
| Kiên (leader) | repo, evaluation harness, pipeline & judge, report editor |
| Huy | hierarchical SFT |
| Phát | RAG & KG experts |
| Đăng | data preparation, router, error analysis |

## Reference

Wu, Y., Jia, X., Wu, J., Yu, H., Qiu, Y., & Wu, G. (2026). *CAMEC: Complexity-Aware Multi-Expert Collaboration for Reliable Chinese Medical Question Answering.* Proceedings of ACL 2026 (Long Papers), pp. 38427–38457.

## Disclaimer

Research and coursework only. Not medical advice.
