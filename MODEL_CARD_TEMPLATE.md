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
  - "custom (150-row synthetic smoke-test fixture: data/sample_reviews.csv)"
metrics:
  - accuracy
  - f1
---

# Persian sentiment smoke-test — ParsBERT & Qwen2.5-1.5B-Instruct QLoRA (synthetic fixture)

> **Smoke-test notice.** This card documents the **2026-12-25 free Colab Tesla T4 smoke-test
> run** on the repository's bundled 150-row **synthetic** fixture (`data/sample_reviews.csv`).
> The test split is only 23 rows and differs from the CPU baseline's 30-row split; these
> numbers are a pipeline sanity check, **not** a benchmark claim and **not** suitable for
> real-world use. No model was uploaded to Hugging Face Hub. If you publish a model trained on
> a real corpus, replace the title, dataset fields and metrics below with your own run from
> `outputs/.../training_summary.json` and `test_metrics.json`.

## Model summary

- **Base model:** `HooshvareLab/bert-fa-base-uncased` (ParsBERT) / `Qwen/Qwen2.5-1.5B-Instruct` (Qwen2.5 LoRA)
- **Fine-tuning method:** ParsBERT — full fine-tune (`fp16`); Qwen2.5 — QLoRA (4-bit NF4) + LoRA (`r=16`, `alpha=32`, `dropout=0.05`)
- **Task:** 3-class Persian sentiment classification — `negative` (منفی), `neutral` (خنثی), `positive` (مثبت)
- **Label IDs:** `0 → negative`, `1 → neutral`, `2 → positive`
- **Max sequence length:** 128 (ParsBERT) / 384 (Qwen)
- **Language:** Persian (Farsi)
- **Training date:** 2026-12-25
- **Trained by:** Ilya Naderi (@xwilna)
- **Hardware:** Google Colab Free Tier — Tesla T4, 15.6 GB VRAM (Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0)
- **Training time:** ParsBERT 125.5 s (4 epochs, 28 optimizer steps) / Qwen QLoRA 73.2 s (2 epochs, 14 optimizer steps)
- **Code:** <https://github.com/xwilna/parsbert-lora-sentiment-kit>
- **Commit:** the `main` branch commit that added these 2026-12-25 T4 results (see repository history)

## Training data

| Field | Value |
|---|---|
| Dataset | `data/sample_reviews.csv` — a 150-row synthetic smoke-test fixture (not a real benchmark) |
| Size | 105 train / 22 val / 23 test (ParsBERT & Qwen, `--val-size 0.15 --test-size 0.15`, seed 42); CPU baseline: 120 train / 30 test (80/20, seed 42) |
| Class distribution | 50 negative / 50 neutral / 50 positive total; 23-row test split: 7 negative, 8 neutral, 8 positive |
| Preprocessing | `persian_ft.normalize` (Arabic Yeh/Kaf unification, diacritic stripping, digit normalization, ZWNJ handling) |

> The repository's bundled `data/sample_reviews.csv` is a 150-row synthetic smoke-test
> fixture. A model trained only on it is **not** suitable for real-world use.

## Hyperparameters

| Hyperparameter | ParsBERT | Qwen2.5-1.5B QLoRA |
|---|---|---|
| Epochs | 4 | 2 |
| Learning rate | 2e-5 | 1e-4 |
| Batch size (per device) | 16 (eval 32) | 2 (eval 4) |
| Gradient accumulation | 1 | 8 |
| Weight decay | 0.01 | 0.0 |
| Warmup ratio | 0.1 (passed via `warmup_steps` on transformers 5.24.1) | 0.03 (passed via `warmup_steps` on transformers 5.24.1) |
| Max length | 128 | 384 |
| Seed | 42 | 42 |
| Mixed precision | fp16 | fp16 compute dtype + 4-bit NF4 quantization |
| Early stopping | patience 2, threshold 0.001, best eval macro-F1 | none |
| LoRA rank / alpha / dropout | n/a (full fine-tune) | 16 / 32 / 0.05 |
| LoRA target modules | n/a | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Quantization | none | 4-bit NF4 (bitsandbytes) |
| Trainable parameters | all parameters (full fine-tune; exact count not recorded in the run summary) | LoRA adapters only (exact count not recorded in the run summary) |

## Evaluation results

Measured on the held-out test split with `persian_ft.evaluate.compute_metrics`
(23-row test split, 105 train / 22 val / 23 test; the CPU baseline uses a different
30-row split and is shown separately at the bottom).

| Metric | ParsBERT | Qwen2.5-1.5B QLoRA |
|---|---|---|
| Accuracy | 0.6522 (15/23) | 0.6957 (16/23) |
| Macro-F1 | 0.6179 | 0.6898 |
| Macro precision | 0.6633 | 0.7985 |
| Macro recall | 0.6607 | 0.7024 |
| Weighted-F1 | 0.6158 | 0.6825 |

### Per-class metrics

| Class | ParsBERT Precision | Recall | F1 | Support | Qwen Precision | Recall | F1 | Support |
|---|---|---|---|---|---|---|---|---|
| negative (منفی) | 0.5455 | 0.8571 | 0.6667 | 7 | 0.8571 | 0.8571 | 0.8571 | 7 |
| neutral (خنثی) | 0.7778 | 0.8750 | 0.8235 | 8 | 1.0000 | 0.3750 | 0.5455 | 8 |
| positive (مثبت) | 0.6667 | 0.2500 | 0.3636 | 8 | 0.5385 | 0.8750 | 0.6667 | 8 |

### Confusion matrix (rows = true, columns = predicted) — ParsBERT

| true \ pred | negative | neutral | positive |
|---|---|---|---|
| negative | 6 | 1 | 0 |
| neutral | 0 | 7 | 1 |
| positive | 5 | 1 | 2 |

Qwen confusion matrix: the script wrote `confusion_matrix_test.csv`, but its values were not
transcribed into the run log (`RESULTS.md`); the per-class metrics above are recorded from
`training_summary.json`.

**Error analysis:** ParsBERT's main error is the positive class — 5 of 8 positive reviews
were predicted as negative (positive recall 0.25, F1 0.3636), while negative and neutral are
mostly correct. Qwen classified negative and positive well (recall 0.857 / 0.875) but missed
5 of 8 neutral reviews (neutral recall 0.375; macro precision 0.7985). Test split is only 23
rows, so a single review moves accuracy by ~4.3 points.

## Intended use

- Research and educational prototyping of Persian sentiment classification.
- Analyzing product reviews, comments, or short Persian text (≤ 128 tokens for ParsBERT, ≤ 384 tokens for Qwen).

## Out-of-scope / limitations

- Not for high-stakes decisions (credit, hiring, medical, legal, moderation actions without human review).
- Trained on a synthetic 150-row fixture; performance may drop on any real domain and on informal
  or dialectal Persian, sarcasm, and code-switched text.
- The `neutral` class is defined as balanced/mixed or factual reviews; borderline labels are
  inherently subjective.
- The bundled sample fixture is synthetic and tiny; results on it are smoke-test only.
- Known failure modes in this run: ParsBERT underpredicts `positive` (recall 0.25); Qwen
  underpredicts `neutral` (recall 0.375).

## Ethical considerations

- The training fixture is synthetic and generated for this repository; no scraped user data,
  personal data, or third-party dataset licensing is involved.
- Outputs are predictions, not ground truth; avoid presenting them as objective judgments.

## Citation

```bibtex
@misc{xwilna_parsbert_lora_sentiment_kit_2026,
  title  = {parsbert-lora-sentiment-kit: Persian sentiment smoke-test (ParsBERT and Qwen2.5-1.5B QLoRA)},
  author = {Ilya Naderi (xwilna)},
  year   = {2026},
  url    = {https://github.com/xwilna/parsbert-lora-sentiment-kit}
}
```

## Baseline reference (verified, CPU)

For comparison, the repository's measured CPU baseline on `data/sample_reviews.csv`
(150-row synthetic fixture; holdout 30 rows, seed 42):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.6667 | 0.6614 |
| TF-IDF + Linear SVM | 0.6667 | 0.6609 |

These are **not** the scores of the GPU models above; the baseline uses a different
30-row test split (see the split caveat in `README.md`).
