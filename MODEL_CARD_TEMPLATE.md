---
license: apache-2.0
language:
  - fa
library_name: transformers
pipeline_tag: text-classification
tags:
  - persian
  - sentiment-analysis
  - parsbert
  - lora
  - qlora
  - peft
base_model: HooshvareLab/bert-fa-base-uncased
datasets:
  - [TBD after GPU run: dataset id or "custom"]
metrics:
  - accuracy
  - f1
---

# [TBD after GPU run: model name, e.g. `your-username/parsbert-fa-sentiment`]

> **Template / honesty notice.** This file is a template. Every value marked
> `[TBD after GPU run]` must be filled from an actual training run
> (`outputs/.../training_summary.json` and `test_metrics.json`). Do **not** put
> unverified or estimated numbers here.

## Model summary

- **Base model:** `HooshvareLab/bert-fa-base-uncased` (ParsBERT) / `Qwen/Qwen2.5-1.5B-Instruct` (Qwen2.5 LoRA)
- **Fine-tuning method:** [TBD after GPU run: full fine-tune / partial fine-tune (last N layers) / LoRA / QLoRA]
- **Task:** 3-class Persian sentiment classification — `negative` (منفی), `neutral` (خنثی), `positive` (مثبت)
- **Label IDs:** `0 → negative`, `1 → neutral`, `2 → positive`
- **Max sequence length:** [TBD after GPU run, e.g. 128 for ParsBERT / 384 for Qwen]
- **Language:** Persian (Farsi)
- **Training date:** [TBD after GPU run]
- **Trained by:** [TBD after GPU run]
- **Hardware:** [TBD after GPU run, e.g. Google Colab T4 16 GB]
- **Training time:** [TBD after GPU run, seconds/epoch]
- **Code:** <https://github.com/xwilna/parsbert-lora-sentiment-kit>
- **Commit:** [TBD after GPU run: git commit SHA]

## Training data

| Field | Value |
|---|---|
| Dataset | [TBD after GPU run: real dataset name/link, or `data/sample_reviews.csv` fixture for smoke tests] |
| Size | [TBD after GPU run: train / validation / test counts] |
| Class distribution | [TBD after GPU run] |
| Preprocessing | `persian_ft.normalize` (Arabic Yeh/Kaf unification, diacritic stripping, digit normalization, ZWNJ handling) |

> The repository's bundled `data/sample_reviews.csv` is a 150-row synthetic smoke-test
> fixture. A model trained only on it is **not** suitable for real-world use.

## Hyperparameters

| Hyperparameter | Value |
|---|---|
| Epochs | [TBD after GPU run] |
| Learning rate | [TBD after GPU run] |
| Batch size (per device) | [TBD after GPU run] |
| Gradient accumulation | [TBD after GPU run] |
| Weight decay | [TBD after GPU run] |
| Warmup ratio | [TBD after GPU run] |
| Max length | [TBD after GPU run] |
| Seed | [TBD after GPU run] |
| Mixed precision | [TBD after GPU run: fp16 / bf16 / none] |
| Early stopping | [TBD after GPU run: patience, metric] |
| LoRA rank / alpha / dropout | [TBD after GPU run, LoRA only] |
| LoRA target modules | [TBD after GPU run, LoRA only] |
| Quantization | [TBD after GPU run: 4-bit NF4 / none] |
| Trainable parameters | [TBD after GPU run] |

## Evaluation results

Measured on the held-out test split with `persian_ft.evaluate.compute_metrics`.

| Metric | Value |
|---|---|
| Accuracy | [TBD after GPU run] |
| Macro-F1 | [TBD after GPU run] |
| Macro precision | [TBD after GPU run] |
| Macro recall | [TBD after GPU run] |
| Weighted-F1 | [TBD after GPU run] |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative (منفی) | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |
| neutral (خنثی) | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |
| positive (مثبت) | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |

### Confusion matrix (rows = true, columns = predicted)

| true \ pred | negative | neutral | positive |
|---|---|---|---|
| negative | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |
| neutral | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |
| positive | [TBD after GPU run] | [TBD after GPU run] | [TBD after GPU run] |

**Error analysis:** see `outputs/.../error_analysis_test.csv` from your run. Summarize the
main error patterns here: [TBD after GPU run]

## Intended use

- Research and educational prototyping of Persian sentiment classification.
- Analyzing product reviews, comments, or short Persian text (≤ [TBD] tokens).

## Out-of-scope / limitations

- Not for high-stakes decisions (credit, hiring, medical, legal, moderation actions without human review).
- Trained on [TBD after GPU run: domain]. Performance may drop on other domains and on informal
  or dialectal Persian, sarcasm, and code-switched text.
- The `neutral` class is defined as balanced/mixed or factual reviews; borderline labels are
  inherently subjective.
- The bundled sample fixture is synthetic and tiny; results on it are smoke-test only.
- [TBD after GPU run: known failure modes observed in error analysis].

## Ethical considerations

- [TBD after GPU run: data licensing/consent for the dataset used, PII handling]
- Outputs are predictions, not ground truth; avoid presenting them as objective judgments.

## Citation

```bibtex
@misc{[tbd_citation_key],
  title  = {[TBD after GPU run: model title]},
  author = {[TBD after GPU run]},
  year   = {[TBD after GPU run]},
  url    = {https://huggingface.co/[TBD after GPU run]}
}
```

## Baseline reference (verified, CPU)

For comparison, the repository's measured CPU baseline on `data/sample_reviews.csv`
(150-row synthetic fixture; holdout 30 rows, seed 42):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.6667 | 0.6614 |
| TF-IDF + Linear SVM | 0.6667 | 0.6609 |

These are **not** the scores of the model described above.
