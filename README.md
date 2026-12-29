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

**Status, 29 Dec 2026:** retrieval, claim extraction, graph, summaries, answering, evaluation and the summary judge
are written and tested, with small laptop trials on real questions. The full pipeline has not been run on Kaggle yet,
and all five evaluation splits are frozen. There are no test results yet.

## Evaluation data

Run `python -m claims.data` after installing the package, or use [kaggle_data.ipynb](notebooks/kaggle_data.ipynb).
This restores 2,712 questions from pinned sources and checks their IDs, order and contents.
**Exclude the [14 overlapping validation IDs](data/splits/mmlu_val_overlap.txt) from tuning.**
See [data and review instructions](data/README.md) for VM14K translation, Kaggle inputs and manual review.

## Run

```bash
pip install -e . pytest          # on Kaggle also: pip install vllm
python -m pytest
python -m claims.data

# one process per GPU; k/n selects every n-th question or passage
CUDA_VISIBLE_DEVICES=0 python -m claims.retrieval queries --split mmlu_test --shard 0/8
CUDA_VISIBLE_DEVICES=0 python -m claims.retrieval retrieve --split mmlu_test
CUDA_VISIBLE_DEVICES=0 python -m claims.extraction extract --split mmlu_test --shard 0/8
CUDA_VISIBLE_DEVICES=0 python -m claims.run contexts --split mmlu_test --shard 0/8
CUDA_VISIBLE_DEVICES=0 python -m claims.run answer   --split mmlu_test --shard 0/8
python -m claims.run evaluate --split mmlu_test pubmedqa medqa vm14k
python -m claims.review sample    # one shared sheet, after all four test sets
CUDA_VISIBLE_DEVICES=0 python -m claims.extraction judge --split mmlu_val --system S3 S4
```

On Kaggle: `notebooks/kaggle_build_indexes.py`, then `kaggle_retrieve.py`, then `kaggle_run.ipynb` for the other steps.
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
