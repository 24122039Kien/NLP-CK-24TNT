# ViCAMEC data preparation (phase 1a)

From the repository root, use a separate Python 3.12 environment for CPU preparation.
The other project environments only need the resulting JSONL files.

```bash
python -m pip install -r requirements-data.txt
python -m pip install -e . --no-deps
python scripts/download_data.py
python -m vicamec.data.prepare
```

The downloader checks SHA-256 for pinned revisions. The first preparation run
encodes questions locally with [multilingual MiniLM](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2)
(int8 ONNX, masked mean pooling, 128 tokens). Subsequent runs reuse the ordered
question cache in `data/processed/minilm-int8-v1-*.npy`. Remove this cache if changing
the encoder. Only split IDs and aggregate statistics belong in Git.

## Outputs in data/processed

| File | Contents |
|---|---|
| vm14k_eval.jsonl | 1,000 Vietnamese MCQItem records, original IDs |
| cmexam_eval.jsonl | 500 Chinese test MCQItem records, cmexam-test-N (1-based source line) |
| router_vi.jsonl, router_zh.jsonl | Eligible training questions for subsequent router labelling, no MCS labels yet |
| qa.jsonl | Shared SFT/RAG/KG pool with id, source, question, answer. Source names aqa, health, medical correspond to the three training sets below. |

Use only the QA pool for Vietnamese corpus work. Keep VM14K out of SFT.
Recheck any new SFT examples, translations and additional retrieval documents
against evaluation before use. The SFT stage formatting and the final Qwen3 RAG
index are separate downstream steps.

## Selection and checks

* Use one VM14K option ordering (shuffled0). All 11,863 IDs in the alternate
  training split occur among the 12,488 released records. Reserve eval IDs first.
* Keep single-answer questions with 2–5 nonempty choices, consistent labels and
  distinct normalized stems within each input. Sample with seed 42. Allocate
  VM14K quotas proportionally by difficulty × first listed specialty using largest
  remainders. Preserve all topics in meta.topics. Shuffle both evaluation lists.
  The builder rejects differences from the committed ID order.
* Exclude normalized exact matches from training. For each eval stem with ≥50%
  8-gram coverage across the remaining training questions and QA answers, remove
  all contributing rows. Short stems use the full token sequence. Chinese tokenization
  follows leakage.py. Exclude QA questions with cosine similarity >0.95 to any
  evaluation question. This is a model-specific screen, not a guarantee of zero leakage.
* Discard QA rows containing likely emails or Vietnamese mobile numbers. This
  heuristic does not anonymize free text. Review for remaining personal details
  before training or sharing. Never publish raw or processed records.
* [Statistics](../results/data_stats.csv) count characters in stripped stems.
  [Exclusions](../results/data_filter.csv) count rows by first exclusion reason,
  before evaluation sampling. Unselected eligible evaluation rows are not errors.

## Sources and usage notes

| Dataset | Snapshot used | Licence notes |
|---|---|---|
| [AnonymouseV/VM14K](https://huggingface.co/datasets/AnonymouseV/VM14K) | test/vietnamese, shuffled0 | [Project notice](https://venera-ai.github.io/VM14K/) specifies CC BY-NC 4.0 and research use |
| [lengocquangLAB/VM14K](https://huggingface.co/datasets/lengocquangLAB/VM14K) | train only, validation excluded | Mirror says Apache-2.0. Follow original VM14K restrictions |
| [fzkuji/CMExam](https://huggingface.co/datasets/fzkuji/CMExam) | test and train | Card lists Apache-2.0 and academic/research use only |
| [tmnam20/ViMedAQA](https://huggingface.co/datasets/tmnam20/ViMedAQA) | all/train | No explicit licence identified on card. Confirm permission before reuse |
| [tarudesu/ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA) | train | No explicit licence identified on card. Review privacy warning and confirm permission |
| [hungnm/vietnamese-medical-qa](https://huggingface.co/datasets/hungnm/vietnamese-medical-qa) | train | Apache-2.0 per card |

The translated reasoning subset and Chinese retrieval corpus are outside phase 1a.
