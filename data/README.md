# Evaluation sets and manual checks

Run `python -m claims.data` from an editable installation. It downloads the pinned files once to
`data/raw/claims/` and writes `data/processed/questions_<split>.jsonl`. Use `--offline` for subsequent
rebuilds. Keep the raw files, generated text, translations and annotated sheets out of Git.
The committed lists under `splits/` fix ID order for sharding. `checksums.txt` also checks the full
UTF-8 JSONL bytes. On mismatch, check the source files, seed and code revision. Do not regenerate
the locks for an experiment. The original `--freeze` command only creates missing files.

| Split | Rows | Source and identifier |
|---|---:|---|
| mmlu_val | 123 | [MMLU](https://huggingface.co/datasets/cais/mmlu), validation, split:subject:zero-based row |
| mmlu_test | 1,089 | Same six subjects, test, split:subject:zero-based row |
| pubmedqa | 500 | [PQA labeled](https://huggingface.co/datasets/qiaojin/PubMedQA), [official test key](https://github.com/pubmedqa/pubmedqa/blob/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data/test_ground_truth.json), PMID |
| medqa | 500 | [USMLE four options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), medqa:zero-based test row |
| vm14k | 500 | [VM14K](https://huggingface.co/datasets/AnonymouseV/VM14K), shuffled0, original ID |

Each record contains `id`, `question`, `options` (letter to text), `answer` (original letter) and
`subject`. VM14K also has `difficulty`, and `fixed_order` on the ten items whose options cite each other by letter
("A và B đúng"): the answer step does not shuffle them. After sampling, `vm_clean` also removes an answer key that the
source left inside one stem and stray option labels in two items. The 500 IDs are unaffected. PubMedQA maps A/B/C to yes/no/maybe. Neither abstracts nor
long answers are exported. The PMID lets retrieval exclude the source paper.

**MMLU overlap.** Matching case-folded, whitespace-normalised stems and unordered choices gives 14
validation rows also in test. Two within-validation and 78 within-test duplicate pairs remain in the
official counts. Preserve the full sets for reporting. For tuning use the remaining 109 validation rows.
Filter before inspecting outputs or choosing settings, e.g. from the repo root

```python
from pathlib import Path
from claims.io import load_questions

exclude = set(Path("data/splits/mmlu_val_overlap.txt").read_text().splitlines())
tuning = [q for q in load_questions("mmlu_val") if q["id"] not in exclude]
assert len(tuning) == 109
```

**Sampling.** Use independent Python RNGs seeded with 42. MedQA samples 500 of 1,273 rows without replacement.
VM14K uses the original difficulty counts for largest-remainder quotas. In source order discard missing
questions/choices or fewer than two choices (17), placeholder options (34), repeated options (207), then
later copies of the same stem and unordered options (1,043). Sample without replacement from 11,187 eligible rows,
then shuffle the combined sample. Easy 165, Medium 284, Challenging 48, Hard 3.

## Retrieved passages

`passages/<split>.tsv` lists the passage IDs of each question, best first within each corpus. The IDs fix the retrieval
result, since PubMed search changes over time. The texts stay out of Git because StatPearls may not be redistributed.
Attach the private Kaggle notebook `claims-passages-mmlu` to get `passages_mmlu_val.jsonl` and `passages_mmlu_test.jsonl`,
and check them with `sha256sum -c` against `passages/checksums.txt`. Counts are in `results/retrieval_stats.json`
(passages) and `results/index_stats.json` (corpora).

For VM14K attach the private Kaggle notebook `claims-passages-vm14k`. Use the JSONL files under
`processed/` and verify the passage checksum before extraction. Its input comes from the private
`claims-vm14k-retrieval-dang` V2 run, which rebuilt the three local indexes at `dd6ca92`.
Counts, mean and maximum passage lengths and dense model names match the MMLU index statistics.
This checks the corpus summaries only. The original index files were unavailable for a byte comparison.
After an interrupted PubMed download, `e035c4a` reused those indexes, the cached queries and PubMed
responses, with smaller fetch batches and retries on truncated reads. The VM14K translations and queries
come from the same two-T4 Qwen3-4B FP16 run at `8893724`.

## Kaggle and Vietnamese questions

1. Run [kaggle_data.ipynb](../notebooks/kaggle_data.ipynb) with Internet enabled. CPU is enough for data.
   Set `TRANSLATE = True` on two T4s to also translate VM14K and generate its search queries.
   Use the same branch in all notebooks before merge. Keep outputs private.
2. Give the questions, any query and translation shards, and indexes to `kaggle_retrieve.py`.
   Its `queries` step generates missing VM14K translations with Qwen3-4B FP16, without the gold label.
   The equivalent commands for a single GPU are
   ```bash
   python -m claims.retrieval queries --split vm14k
   python -m claims.retrieval retrieve --split vm14k
   ```
3. Attach all `translations_vm14k*.jsonl` shards alongside the questions in `kaggle_run.ipynb`
   for contexts and answers. Keep one consistent set of shards per experiment. The English view drives
   ranking and graph construction. The default VM14K answer systems are S0 (Vietnamese), S0_en (English),
   S1 and S4 (Vietnamese with English context). They share IDs and option permutations.
4. Run `python -m claims.review audit` with the full VM14K export and both sets of shards in
   `data/processed/`. This checks the source checksum, ID coverage, translated option labels,
   rewrites and HyDE responses. Counts in `results/vm14k_audit.json` refer to questions, once
   per check. Flags can overlap and need interpretation. For example, one stem asks for a Chinese
   transcription and legitimately retains the original characters. Leave the frozen files intact.
5. In `data/processed/errors/vm14k_translation.csv` review 50 pairs. Set `meaning_error` to 0 if the meaning
   is intact, 1 for a changed or omitted fact, negation, quantity, unit or option. Explain errors in `note`.
   Run `python -m claims.review translation` to produce `results/review_translation.csv`.
   The command regenerates the sample with the configured seed and compares each bilingual pair by ID.
   Sorting is fine. Keep targeted checks and AI suggestions separate from the human labels.

## S4 errors and contrasts

After all answer shards are ready run `python -m claims.review sample`. This writes
`data/processed/errors/pooled.csv` once. The default pools all four test sets before sampling.
Use `--split mmlu_test pubmedqa` only for a reduced experiment, or `--n-errors 40` for the planned fallback.
Repeat the same flags for `python -m claims.review errors` to produce `results/review_errors.csv`.

Each reader gets 20 of 80 S4 misses, subject to availability. Correct means a strict majority of runs.
For each `S4 wrong` row, inspect S1/S4 contexts, look up `id` in the split's passages and graph statistics,
then match `pid` to claims. Record one primary `cause` and a short evidence-based `note`.

| Code | First failure explaining the miss |
|---|---|
| 1 | Retrieval missed the needed evidence |
| 2 | Claim or triple misrepresents a passage |
| 3 | Relevant evidence remains disconnected |
| 4 | Summary drops or invents information |
| 5 | Reasoning fails despite sufficient context |
| 6 | Question or reference answer is faulty |

The last two groups contain up to 20 wins per direction for case studies. Choose one of each to illustrate
with the graph, S4 context and predictions. These groups may overlap the random sample and are excluded
from cause frequencies. Keep only aggregate statistics in Git.
