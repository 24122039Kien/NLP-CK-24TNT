# results/

```
results/
├── data_stats.json                      # cleaning counts and split statistics
└── <setup>/<split>/<run>/               # one folder per run
    ├── metrics.json                     # committed
    └── predictions.jsonl                # ignored (raw outputs)
```

- `<setup>` says how the model was run: `kaggle-fp16` (vLLM, fp16, T4; the numbers for the main
  table) or `local-q4` (Ollama, 4-bit Q4_K_M, laptop). **Never put numbers from two setups in one
  comparison**: precision changes accuracy.
- `<split>` gets a suffix when `--limit` is used (`vm14k_eval-50`); those are trials, not results.
- `<run>` lists every ablation flag, e.g. `full__nosft__norouter__cot`.
- `summary.csv` per split comes from `python -m vicamec.eval.analyze tables`.
- `predictions.jsonl` and `cache/` are git-ignored; upload them to the Drive bundle.

Every number in the report must come from a file in this folder.
