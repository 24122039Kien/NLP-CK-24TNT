# data/

Only small, shareable files are committed here (split id lists, statistics).
Raw data, processed data and indexes are git-ignored and rebuilt by `scripts/`.

```
data/
├── splits/        # committed: vm14k_eval.txt, cmexam_eval.txt (fixed ids, seed 42)
├── raw/           # ignored: downloaded datasets
├── processed/     # ignored: MCQItem jsonl, SFT stages, router labels
└── indexes/       # ignored: FAISS indexes, KG graphs
```

## Licences

| Dataset | Source | Licence | Checked by |
|---|---|---|---|
| VM14K | | CC BY-NC 4.0 (project page) — verify | |
| ViHealthQA | | | |
| vietnamese-medical-qa | | | |
| ViMedAQA | | | |
| medical-o1-reasoning-SFT | | | |
| CMExam | | | |
| huatuo_encyclopedia_qa | | | |
