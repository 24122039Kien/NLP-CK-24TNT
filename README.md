# NLP-CK-24TNT

Final project for *Introduction to NLP*, topic **LM03**: biomedical question answering.

We re-implement CLAIMS (Guan, Huang and Liu, *Biomedical Question Answering via Multi-Level Summarization on a
Local Knowledge Graph*, ACL 2026, `2026.acl-long.743`) and test which part of it raises accuracy. Retrieved
passages are split into claims, claims that share an entity are linked into a small graph for each question, and
the graph is summarised layer by layer into the context of a small language model.

| System | Context given to the model |
|---|---|
| S0 | none |
| S1 | passages |
| S2 | claims |
| S3 | summaries of semantically similar claims |
| S4 | layerwise graph summaries (CLAIMS) |

**Status, 29 Dec 2026:** graph, summaries, answering and evaluation are written and tested,
including a laptop trial on six real questions. The vLLM backend has not been run on Kaggle yet. Data loading,
retrieval and claim extraction are in progress. There are no results yet.

## Run

```bash
pip install -e . pytest          # on Kaggle also: pip install vllm
python -m pytest

# one process per GPU; k/n selects every n-th question
CUDA_VISIBLE_DEVICES=0 python -m claims.run contexts --split mmlu_test --shard 0/8
CUDA_VISIBLE_DEVICES=0 python -m claims.run answer   --split mmlu_test --shard 0/8
python -m claims.run evaluate --split mmlu_test pubmedqa medqa vm14k
python -m claims.run errors   --split mmlu_test
```

An interrupted step continues with the same command. All parameters are in `configs/claims.yaml`.

Laptop test with a local [Ollama](https://ollama.com) server on port 11500 (6 GB GPU). Its numbers must not be reported:

```bash
python scripts/make_smoke_inputs.py --n 6
python -m claims.run contexts --split smoke --backend ollama --config configs/smoke.yaml
python -m claims.run answer   --split smoke --backend ollama --config configs/smoke.yaml
python -m claims.run evaluate --split smoke
```

## Layout

- `src/claims/`: the pipeline. File formats between the steps: `Docs/implementation_plan.md`, section 8.
- `Docs/`: course requirements, reference paper, Vietnamese reading guide, plan.
- `report/`: ACL short paper. Build with `latexmk -pdf main.tex`.
- `CONTRIBUTING.md`: Git rules of the group.
