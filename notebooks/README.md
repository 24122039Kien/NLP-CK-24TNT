# notebooks/

Kaggle/Colab entry points for GPU work. Each notebook clones this repo,
`pip install -e .`, and calls code in `src/vicamec/`. Logic lives in `src/`,
not in notebooks.

| Notebook | Phase | Owner |
|---|---|---|
| `01_baseline.ipynb` | GĐ 1c — B1/B2 on VM14K-eval and CMExam-500 | Kiên |
| `02_sft.ipynb` | GĐ 2 — 3-stage QLoRA SFT | Huy |
| `03_rag_kg.ipynb` | GĐ 3 — embed corpus, FAISS, KG | Phát |
| `04_router.ipynb` | GĐ 4 — router training and evaluation | Đăng |
| `05_pipeline.ipynb` | GĐ 5–6 — full system and ablations | Kiên |
| `06_analysis.ipynb` | GĐ 6 — tables, figures, error analysis (CPU) | Đăng |

The repo is private: add a Kaggle secret `GITHUB_TOKEN` (read access to this repo) and turn on
Internet and a GPU T4 before running. Notebooks 01 and 05 have not been run on Kaggle yet.

Clear outputs before committing large notebooks.
