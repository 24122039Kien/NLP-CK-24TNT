# data/

Only small, shareable files are committed here (split id lists).
Raw data, processed data and indexes are git-ignored and rebuilt by `scripts/`.

```
data/
├── splits/        # committed: vm14k_eval.txt (1,000 ids), cmexam_eval.txt (500 ids), seed 42
├── raw/           # ignored: downloaded datasets
├── processed/     # ignored: MCQItem jsonl, SFT stages, router labels, expert contexts
└── indexes/       # ignored: FAISS indexes, KG graphs
```

`python scripts/prepare_eval.py` rebuilds `processed/{vm14k_eval,vm14k_pool,cmexam_eval}.jsonl`
from the committed ids. **Do not use `--resample`**: finished runs would no longer be comparable.

## Hand-off files

The pipeline reads these from `processed/`. One JSON object per line, UTF-8, one line for
**every** question id of the split (`<split>` = `vm14k_eval` or `cmexam_eval`).

| File | Line | Made by | Used by |
|---|---|---|---|
| `router_<split>.jsonl` | `{"id": "...", "level": "LOW" \| "MEDIUM" \| "HIGH"}` | Đăng (GĐ 4) | `pipeline.py` with router |
| `context_rag_<split>.jsonl` | `{"id": "...", "context": "[1] ...\n[2] ...\n[3] ..."}` | Phát (GĐ 3a) | RAG expert, baseline B3 |
| `context_kg_<split>.jsonl` | `{"id": "...", "context": "bệnh A — triệu chứng — B\n..."}` | Phát (GĐ 3b) | KG expert |

- If nothing was found for a question, still write its line and say so in `context`
  (e.g. `"(không tìm thấy thực thể)"`). A missing id stops the run on purpose.
- Keep each context below about 1,500 tokens.
- SFT adapters go to `models/sft_s1`, `models/sft_s12`, `models/sft_s3` (PEFT format, Huy).
- The expert prompts are already in `src/vicamec/prompts.py`; only the context is needed.

## Leakage: read before making SFT, RAG or router data

- `lengocquangLAB/VM14K` holds the **same 12,488 questions** as `AnonymouseV/VM14K`, split 95/5.
  Its "train" part contains almost all of our evaluation set. **Never train on it.**
- Router labels: take VM14K questions only from `processed/vm14k_pool.jsonl` (9,847 items, no
  overlap with the evaluation set).
- Run `src/vicamec/data/leakage.py` on SFT data and on the RAG corpus against both evaluation sets.

## Cleaning of the evaluation sources

Counts are in `results/data_stats.json`.

| Step | VM14K | CMExam test |
|---|---|---|
| raw | 12,488 | 6,811 |
| repeated option texts | −210 | −4 (bad options) |
| fewer than 2 real options (after removing placeholders) | −21 | |
| needs an image | −3 | |
| several correct answers | | −205 |
| duplicates | −1,175 | −3 |
| same question, different gold answers | −141 | |
| **clean** | **10,938** | **6,599** |

VM14K is released in three copies with shuffled options; we use `shuffled0`. Its difficulty and
topic labels were completed by LLMs (GPT-4o / Gemini Flash) and only partly checked by medical
students, so they are not an independent ground truth.

## Licences

| Dataset | Source | Licence | Checked |
|---|---|---|---|
| VM14K | `AnonymouseV/VM14K` | paper: CC BY 4.0 (arXiv); **no licence tag on the HF repo**, project page said CC BY-NC 4.0, not confirmed | Kiên, 22/12 |
| CMExam | `fzkuji/CMExam` | Apache-2.0 (HF tag) | Kiên, 22/12 |
| ViHealthQA | `tarudesu/ViHealthQA` | | |
| vietnamese-medical-qa | `hungnm/vietnamese-medical-qa` | | |
| ViMedAQA | `tmnam20/ViMedAQA` | | |
| medical-o1-reasoning-SFT | `FreedomIntelligence/medical-o1-reasoning-SFT` | | |
| huatuo_encyclopedia_qa | | | |

Until the VM14K licence is confirmed, the Drive bundle ships the split ids and scripts, not the questions.
