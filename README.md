# ViCAMEC — Complexity-Aware Multi-Expert Collaboration for Vietnamese Medical QA

Final project for **Introduction to NLP** (topic `<LMxx>`, to be filled in).

We adapt **CAMEC** (Wu et al., ACL 2026, [2026.acl-long.1781](Docs/2026.acl-long.1781.pdf)) from Chinese to **Vietnamese** medical multiple-choice question answering. A Chinese subset is kept as a reference point to the original paper.

> **Status:** skeleton — answer extraction, metrics, MCS, judge scoring, weighted vote and leakage checks are implemented and tested; the rest is stubbed by phase. See [Docs/implementation_plan.md](Docs/implementation_plan.md).
> **Deadline:** report due 2026-12-31 (no seminar).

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
| [VM14K](https://huggingface.co/datasets/AnonymouseV/VM14K) | evaluation (main) | vi | 34 specialties, 4 difficulty levels; CC BY-NC 4.0 per project page |
| [ViMedAQA](https://aclanthology.org/2024.acl-srw.31/), [ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA), [vietnamese-medical-qa](https://huggingface.co/datasets/hungnm/vietnamese-medical-qa) | SFT, RAG corpus, KG source | vi | open-ended QA |
| medical-o1-reasoning-SFT (subset, translated) | SFT stage 3 | en → vi | CoT supervision |
| CMExam (test subset), huatuo_encyclopedia_qa (subset) | Chinese reference run | zh | as in the paper |

Raw data is **not** committed (licences). See [data preparation](data/README.md) for the reproducible CPU workflow, source restrictions and split IDs.

## Repository layout

```
NLP-CK-24TNT/
├── README.md
├── Docs/                  # requirements, reference paper, implementation plan
├── configs/               # base, baseline_zeroshot, full, sft, router (YAML)
├── scripts/               # download / prepare data, build indexes
├── src/vicamec/
│   ├── data/              # MCQItem schema, jsonl I/O, leakage checks
│   ├── sft/               # 3-stage QLoRA training
│   ├── router/            # MCS score + policy, API labelling, classifier
│   ├── experts/           # cot.py, rag.py, kg.py
│   ├── judge/             # scoring, refinement loop, consensus (LLM / weighted vote)
│   ├── pipeline.py        # end-to-end inference
│   └── eval/              # answer extraction, metrics, run driver
├── tests/                 # pytest
├── notebooks/             # Kaggle/Colab entry points (01_baseline … 06_analysis)
├── data/                  # split id lists only; raw/processed/indexes are git-ignored
├── results/               # metrics.json / *.csv per run
└── report/                # ACL short-paper LaTeX source
```

## Quick start

```bash
pip install -r requirements.txt     # laptop: data, eval, analysis
pip install -e .
python -m pytest                    # unit tests
cp .env.example .env                # put API keys here — never commit .env
```

On Kaggle/Colab: `pip install -r requirements-gpu.txt && pip install -e .`, then run the notebooks.
Planned commands once implemented:

```bash
# Prepare the files first following data/README.md
python -m vicamec.eval.run --config configs/baseline_zeroshot.yaml
python -m vicamec.pipeline --config configs/full.yaml --split vm14k_eval
```

GPU-heavy steps (SFT, router training, batch inference) run from `notebooks/` on Kaggle or Colab.

## Evaluation

- **Accuracy**: overall, by VM14K difficulty level and by specialty.
- **Efficiency**: average experts per question, judge rounds, generated tokens and wall-clock time.
- **Router**: agreement with held-out MCS labels; correlation with VM14K difficulty.
- **Ablations**: SFT on/off, each expert removed, router on/off, LLM synthesis vs weighted vote.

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
