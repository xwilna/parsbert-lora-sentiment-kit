# parsbert-lora-sentiment-kit

[![CI](https://github.com/xwilna/parsbert-lora-sentiment-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/xwilna/parsbert-lora-sentiment-kit/actions/workflows/ci.yml)

A small, reproducible Persian sentiment analysis toolkit:

- a **verified local CPU baseline** (TF-IDF + Logistic Regression / Linear SVM) with real, measured metrics;
- **fine-tuning scripts** for **ParsBERT** (`HooshvareLab/bert-fa-base-uncased`, full or partial fine-tune, `fp16`, early stopping) and **Qwen2.5-1.5B-Instruct** (LoRA / QLoRA, instruction-formatted), **executed end-to-end as a smoke test on a free Colab Tesla T4**;
- a ready-to-open **Google Colab T4 notebook**, a **model card**, tests, Docker, and CI.

> ## Honesty & status (read this first)
>
> | Component | Status | Numbers |
> |---|---|---|
> | TF-IDF + LogReg / Linear SVM baseline (`src/persian_ft/baseline.py`) | ✅ **Executed locally on CPU** (and reproduced on Colab T4) | **Measured** — see table below |
> | `train_parsbert.py` | ✅ **Executed end-to-end on a free Colab Tesla T4** (2026-12-25, smoke test) | Accuracy **0.6522** · macro-F1 **0.6179** (23-row test split) |
> | `train_qwen_lora.py` | ✅ **Executed end-to-end on a free Colab Tesla T4** (2026-12-25, smoke test) | Accuracy **0.6957** · macro-F1 **0.6898** (23-row test split) |
> | `notebooks/colab_finetune.ipynb` | ✅ **Executed on Colab T4** (2026-12-25) | See the Tesla T4 table in §2 |
> | `MODEL_CARD_TEMPLATE.md` | 📝 Model card filled with the 2026-12-25 T4 smoke-test run | See the Tesla T4 table in §2 |
>
> **No ParsBERT or Qwen accuracy number in this repository is fabricated or estimated.**
> All measured numbers (CPU baseline and the single Colab T4 run) were produced on the bundled
> 150-row **synthetic smoke-test fixture** (`data/sample_reviews.csv`) — they are a sanity
> check for the pipeline, **not** a benchmark claim. The CPU baseline evaluates on a 30-row
> test split, while ParsBERT and Qwen evaluate on a 23-row split, so their scores are not
> computed on the same test set and are not strictly comparable.

---

## 1. Measured locally (CPU baseline) — verified

Environment of the recorded run: Linux x86_64, Python 3.12, CPU only (no GPU), scikit-learn 1.10,
NumPy 2.5. All numbers below come from running:

```bash
python -m persian_ft.baseline --data data/sample_reviews.csv --out-dir results --seed 42
```

**Protocol:** stratified 80/20 train–test split (120 train / 30 test, `seed=42`, 10 test examples
per class) + 5-fold stratified cross-validation on all 150 rows. Features: TF-IDF word (1–2)-grams
+ character `char_wb` (2–5)-grams, with `persian_ft.normalize` as the vectorizer preprocessor.

### Holdout test set (30 rows)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression (`C=5`) | **0.6667** | **0.6614** | 0.6614 |
| TF-IDF + Linear SVM (`C=0.5`) | **0.6667** | **0.6609** | 0.6609 |

### 5-fold stratified cross-validation (150 rows)

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| TF-IDF + Logistic Regression | 0.6733 ± 0.0904 | 0.6723 ± 0.0899 |
| TF-IDF + Linear SVM | 0.6800 ± 0.0806 | 0.6791 ± 0.0810 |

### Per-class holdout metrics — TF-IDF + Logistic Regression

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative (منفی) | 0.6250 | 0.5000 | 0.5556 | 10 |
| neutral (خنثی) | 0.6364 | 0.7000 | 0.6667 | 10 |
| positive (مثبت) | 0.7273 | 0.8000 | 0.7619 | 10 |

Confusion matrix (rows = true, cols = predicted; order negative, neutral, positive):

| true \ pred | negative | neutral | positive |
|---|---|---|---|
| negative | 5 | 4 | 1 |
| neutral | 1 | 7 | 2 |
| positive | 2 | 0 | 8 |

**Why is ~67% reasonable here?** The fixture is tiny (120 training rows for three classes),
the `neutral` class intentionally mixes positive and negative phrasing, and the classifier is a
linear bag-of-ngrams model. With this little data, the 5-fold standard deviation is ±0.08–0.09.
Study the errors in [`results/error_analysis_tfidf_logreg.csv`](results/error_analysis_tfidf_logreg.csv)
to see exactly where it fails.

Full artifacts (committed, reproducible with the same seed):

- [`results/baseline_metrics.json`](results/baseline_metrics.json) — all metrics, CV folds, environment
- [`results/confusion_matrix_tfidf_logreg.csv`](results/confusion_matrix_tfidf_logreg.csv), [`results/confusion_matrix_tfidf_linearsvm.csv`](results/confusion_matrix_tfidf_linearsvm.csv)
- [`results/predictions_test_tfidf_logreg.csv`](results/predictions_test_tfidf_logreg.csv), [`results/predictions_test_tfidf_linearsvm.csv`](results/predictions_test_tfidf_linearsvm.csv)
- [`results/error_analysis_tfidf_logreg.csv`](results/error_analysis_tfidf_logreg.csv), [`results/error_analysis_tfidf_linearsvm.csv`](results/error_analysis_tfidf_linearsvm.csv)

---

## 2. GPU fine-tuning — measured on a free Colab Tesla T4 (smoke test)

Both scripts were executed end-to-end on **2026-12-25** in a free Google Colab runtime with a
**Tesla T4 (15.6 GB VRAM)**. Recorded environment: Python 3.13.18, torch 2.14.1+cu130,
`transformers 5.24.1`, `peft 0.22.0`.

### Measured test results (`data/sample_reviews.csv`, 150-row synthetic fixture)

| Model | Script / config | Test split | Accuracy | Macro-F1 | Notes |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (CPU) | `baseline.py`, `C=5`, seed 42 | 30 rows | 0.6667 | 0.6614 | reproduced on Colab |
| TF-IDF + Linear SVM (CPU) | `baseline.py`, `C=0.5`, seed 42 | 30 rows | 0.6667 | 0.6609 | reproduced on Colab |
| ParsBERT `HooshvareLab/bert-fa-base-uncased` | `train_parsbert.py`: full fine-tune, `fp16`, 4 epochs, lr 2e-5, batch 16, max length 128, early stopping (patience 2) on val macro-F1 | 23 rows (105 train / 22 val / 23 test) | **0.6522** (15/23) | **0.6179** | runtime 125.5 s · 28 optimizer steps |
| Qwen2.5-1.5B-Instruct QLoRA | `train_qwen_lora.py`: 4-bit NF4, LoRA `r=16`, `alpha=32`, dropout 0.05, 2 epochs, lr 1e-4, batch 2, grad-accum 8, max length 384 | 23 rows (105 train / 22 val / 23 test) | **0.6957** (16/23) | **0.6898** | runtime 73.2 s · 14 optimizer steps · **0 unparsed outputs** |

**Split & fixture caveat (important):** the CPU baseline uses its own stratified 80/20 split
(120 train / **30 test**, seed 42), whereas ParsBERT and Qwen use a stratified
105 train / 22 val / **23 test** split (`--val-size 0.15 --test-size 0.15`, seed 42). The test
sets therefore differ slightly and the numbers are **not** strictly comparable to each other.
All of these numbers come from the bundled 150-row **synthetic smoke-test fixture** — a
pipeline sanity check, not a real-world benchmark. On 23 test rows, one example is ~4.3
accuracy points.

**`transformers 5.24.1` compatibility fix:** Colab's preinstalled `transformers 5.24.1` removed
`warmup_ratio` from `TrainingArguments`. Both scripts now inspect the installed signature:
they pass `warmup_ratio` on `transformers` 4.x, and pass the same ratio via `warmup_steps`
(a float in `[0, 1)` is interpreted as a fraction of total optimizer steps) on `transformers`
5.x. The run above was produced after this fix; the JSON summaries still record
`"warmup_ratio"`.

### Option A — Colab notebook (recommended)

Open [`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) in Google Colab, choose
`Runtime → Change runtime type → T4 GPU`, and run the cells top to bottom. It:

1. installs `requirements-gpu.txt` and the package from this repo;
2. reproduces the measured CPU baseline;
3. fine-tunes ParsBERT (`--fp16`);
4. fine-tunes Qwen2.5-1.5B with QLoRA (`--use-4bit`);
5. shows where to copy the resulting metrics (`training_summary.json`, `test_metrics.json`).

### Option B — ParsBERT from the CLI

```bash
pip install -r requirements-gpu.txt && pip install -e .

python -m persian_ft.train_parsbert \
    --data data/sample_reviews.csv \
    --output-dir outputs/parsbert \
    --model-name HooshvareLab/bert-fa-base-uncased \
    --epochs 4 --lr 2e-5 --batch-size 16 \
    --fp16 --early-stopping-patience 2

# Partial fine-tuning: freeze embeddings + all but the last 4 encoder layers
python -m persian_ft.train_parsbert \
    --data data/sample_reviews.csv --output-dir outputs/parsbert_partial \
    --unfrozen-layers 4 --freeze-embeddings --fp16

# Push the fine-tuned model to Hugging Face Hub (needs `huggingface-cli login` or HF_TOKEN)
python -m persian_ft.train_parsbert \
    --data your_dataset.csv --output-dir outputs/parsbert \
    --fp16 --push-to-hub --hub-model-id YOUR_USERNAME/parsbert-fa-sentiment
```

Outputs: `checkpoints/`, `final_model/`, `training_summary.json`, `test_metrics.json`,
`confusion_matrix_test.csv`, `predictions_test.csv`, `error_analysis_test.csv`.

### Option C — Qwen2.5-1.5B LoRA / QLoRA from the CLI

```bash
# QLoRA (4-bit NF4, fits a free T4 16 GB)
python -m persian_ft.train_qwen_lora \
    --data data/sample_reviews.csv \
    --output-dir outputs/qwen-lora \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --use-4bit --compute-dtype float16 \
    --r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --epochs 2 --lr 1e-4 --batch-size 2 --gradient-accumulation-steps 8

# Plain LoRA (no bitsandbytes), custom target modules
python -m persian_ft.train_qwen_lora \
    --data data/sample_reviews.csv --output-dir outputs/qwen-lora-plain \
    --no-use-4bit --target-modules q_proj k_proj v_proj o_proj \
    --merge-and-save
```

The model is instruction-prompted to answer with one Persian label word
(`مثبت` / `خنثی` / `منفی`); loss is computed on the answer tokens only. After training, the
adapter is evaluated by greedy generation on the held-out test split, and metrics, confusion
matrix, predictions (with raw model output) and error analysis are written to `output_dir`.

### Re-running on a real dataset

1. Replace `--data data/sample_reviews.csv` with a real labeled Persian corpus (larger than 150 rows).
2. Copy the new measured test accuracy / macro-F1 from `training_summary.json` into this README
   and into [`MODEL_CARD_TEMPLATE.md`](MODEL_CARD_TEMPLATE.md) (the card currently documents the
   2026-12-25 smoke-test run), and report the exact test split size.
3. Keep the CPU baseline numbers separate from model numbers — do not mix protocols or datasets.

---

## 3. Quickstart (CPU, ~10 s)

```bash
git clone https://github.com/xwilna/parsbert-lora-sentiment-kit.git
cd parsbert-lora-sentiment-kit
python -m pip install -r requirements.txt   # numpy, scikit-learn, pytest
pip install -e .                             # optional: installs the `persian_ft` package

# Reproduce the measured baseline
python -m persian_ft.baseline --data data/sample_reviews.csv --out-dir results --seed 42

# Run the test suite
pytest -q
```

Docker (CPU tests + baseline):

```bash
docker build -t parsbert-lora-sentiment-kit .
docker run --rm parsbert-lora-sentiment-kit
```

---

## 4. Repository layout

```
parsbert-lora-sentiment-kit/
├── src/persian_ft/
│   ├── normalize.py         # Persian text normalization (Yeh/Kaf, ZWNJ, diacritics, digits)
│   ├── labels.py            # labels, label encoding, Persian label words, generation parser
│   ├── evaluate.py          # metrics, confusion matrix CSV, error-analysis CSV, CLI
│   ├── baseline.py          # CPU TF-IDF + LogReg / Linear SVM baseline (MEASURED)
│   ├── train_parsbert.py    # HF Trainer script for ParsBERT (T4 smoke-tested)
│   └── train_qwen_lora.py   # peft LoRA / QLoRA script for Qwen2.5-1.5B (T4 smoke-tested)
├── notebooks/colab_finetune.ipynb   # Colab T4 notebook (valid JSON, nbformat 4)
├── data/sample_reviews.csv          # 150-row synthetic smoke-test fixture (50/class)
├── data/README.md                   # data provenance & honesty notes
├── results/                         # committed CPU baseline outputs (metrics/CM/errors)
├── tests/                           # pytest suite (normalization, labels, metrics, baseline, scripts)
├── MODEL_CARD_TEMPLATE.md           # Hugging Face model card (filled with the 2026-12-25 T4 smoke-test run)
├── Dockerfile
├── requirements.txt                 # core CPU deps
├── requirements-gpu.txt             # torch / transformers / peft / accelerate / bitsandbytes
└── .github/workflows/ci.yml         # Python 3.10 + 3.12: pytest, notebook JSON check, baseline run
```

---

## 5. Dataset

[`data/sample_reviews.csv`](data/sample_reviews.csv) is a **150-row synthetic fixture**
(50 `positive`, 50 `negative`, 50 `neutral`) written for this repository. It is:

- **not** scraped from any website, **not** a public benchmark, and **not** large enough for real
  fine-tuning;
- intentionally noisy in orthography (Arabic `ي`/`ك`, Persian digits, ZWNJ variants, emojis,
  mixed-sentiment neutral reviews) so that normalization and evaluation are exercised;
- a smoke-test dataset whose only real metrics are the CPU baseline numbers above.

For real work, bring any UTF-8 CSV with `text,label` columns (labels: `negative` / `neutral` /
`positive`, or their Persian equivalents `منفی` / `خنثی` / `مثبت`). A larger Persian sentiment
corpus (for example SnappFood or Digikala product reviews) is needed for a useful model; check
its license before use.

---

## 6. Library reference

### Text normalization (`persian_ft.normalize`)

```python
from persian_ft import normalize

normalize("اين كِتاب ۱۲۳ تومان است")   # -> 'این کتاب 123 تومان است'
normalize("می\u200cشوم", zwnj_strategy="remove")  # -> 'میشوم'  (default: 'keep')
normalize("2024", digit_strategy="persian")        # -> '۲۰۲۴'
```

- **Character unification:** `ي`/`ى` → `ی`, `ك` → `ک`, `ة`/`ۀ` → `ه` (hamza forms `ؤ`/`ئ` preserved).
- **ZWNJ (U+200C):** `keep` (default, collapses repeats, trims boundary ZWNJ), `space`, `remove`.
- **Diacritics:** harakat, superscript Alef, Qur'anic marks, tatweel removed (optional).
- **Digits:** Persian (`۰–۹`) and Arabic-Indic (`٠–٩`) → ASCII by default; or `persian` / `keep`.
- **Invisibles:** ZWJ, ZWSP, BOM and bidi marks removed; whitespace collapsed; NFKC applied.
- Idempotent and dependency-free; `normalize(None)` returns `""`.

### Labels (`persian_ft.labels`)

Canonical, alphabetical order: `0 → negative`, `1 → neutral`, `2 → positive`
(Persian output words: `منفی`, `خنثی`, `مثبت`). Helpers: `encode_label(s)`, `decode_label(s)`,
`parse_label_from_generation`.

### Metrics (`persian_ft.evaluate`)

Pure NumPy/Python implementations matching scikit-learn's definitions (`zero_division=0.0`):
accuracy, macro/weighted precision/recall/F1, per-class metrics, confusion matrix, CSV export,
error-analysis CSV export, and a CLI:

```bash
python -m persian_ft.evaluate --true gold.csv --pred preds.csv --out-dir results --prefix eval
```

---

## 7. Tests & CI

`pytest` covers:

- normalization rules (character unification, digits, diacritics, ZWNJ strategies, invisibles,
  whitespace, idempotency);
- label encoding/decoding, aliases and generation-output parsing;
- metric math (hand-computed precision/recall/F1, macro/weighted averages, zero-division,
  confusion matrix layout, unknown-prediction handling, CSV round-trips, error export);
- baseline data loading, pipeline, determinism and end-to-end train/eval on a tiny dataset and
  on the bundled fixture;
- training-script CLI parsers, help output without GPU dependencies, prompt builders, partial
  fine-tuning freezing logic and stratified splitting (pure-Python fakes, no torch needed).

GitHub Actions (`ci.yml`) runs `pytest -v`, validates the notebook JSON, byte-compiles `src`,
re-runs the CPU baseline and uploads the artifacts on Python 3.10 and 3.12.

---

## 8. Limitations

- **GPU results are a smoke test only.** ParsBERT and Qwen were executed end to end on a free
  Colab Tesla T4 (2026-12-25; `transformers 5.24.1`, `peft 0.22.0`) on the 150-row synthetic
  fixture. The 23-row test split (ParsBERT 15/23, Qwen 16/23 correct) and the baseline's
  different 30-row test split mean these numbers are neither a benchmark claim nor strictly
  comparable to each other. Re-run on a real labeled corpus for meaningful results.
- Metrics from the CPU baseline are from a 150-row **synthetic** fixture; they are not comparable
  to published Persian sentiment benchmarks.
- The synthetic fixture is balanced and clean; real-world review data is imbalanced, longer,
  and noisier. Add class weights or resampling for imbalanced data (not implemented).
- The Qwen generation parser takes the **first** label word appearing in the answer
  (`parse_label_from_generation`); prompts strongly constrain the answer to one word, but
  free-form outputs are counted as `__unparsed__` misses.
- `bitsandbytes` 4-bit QLoRA requires a CUDA GPU; plain LoRA (`--no-use-4bit`) runs on CUDA
  without bitsandbytes. CPU-only fine-tuning is possible for tiny smoke tests by passing
  `--no-fp16` (ParsBERT) or `--no-use-4bit` (Qwen), but it is slow.
- Do not use the output for high-stakes decisions; see `MODEL_CARD_TEMPLATE.md` for intended
  use and ethics notes.

---

## 9. خلاصهٔ فارسی

- این مخزن یک کیت کوچک و شفاف برای تحلیل احساسات فارسی است: یک **بیس‌لاین CPU واقعی و اندازه‌گیری‌شده**
  (TF-IDF + رگرسیون لجستیک / SVM خطی) به‌همراه اسکریپت‌های **ParsBERT** و **Qwen2.5-1.5B** (LoRA/QLoRA)
  که به‌صورت آزمایش دودی (smoke test) روی یک **Tesla T4 رایگان Colab** اجرا شده‌اند، و یک نوت‌بوک Colab (T4).
- اعداد اندازه‌گیری‌شده روی فایل نمونهٔ ۱۵۰ ردیفی مصنوعی (`data/sample_reviews.csv`):
  - بیس‌لاین CPU (آزمون ۳۰ نمونه‌ای، seed=42): دقت ۰.۶۶۶۷ و Macro-F1 برابر ۰.۶۶۱۴ برای TF-IDF + LogReg
    (و ۰.۶۶۰۹ برای Linear SVM)؛ میانگین ۵-فولد CV برابر ۰.۶۷۳۳ ± ۰.۰۹۰۴ دقت و ۰.۶۷۲۳ ± ۰.۰۸۹۹ Macro-F1.
  - ParsBERT (`HooshvareLab/bert-fa-base-uncased`، fp16، ۴ اپوک، Tesla T4، ۱۲۵٫۵ ثانیه): دقت **۰.۶۵۲۲**
    (۱۵ از ۲۳) و Macro-F1 **۰.۶۱۷۹** روی تقسیم آزمایش ۲۳ نمونه‌ای.
  - Qwen2.5-1.5B-Instruct QLoRA (۴-بیت NF4، r=16، alpha=32، ۲ اپوک، Tesla T4، ۷۳٫۲ ثانیه): دقت **۰.۶۹۵۷**
    (۱۶ از ۲۳)، Macro-F1 **۰.۶۸۹۸**، بدون خروجی تجزیه‌نشده.
- **هیچ عددی ساخته یا تخمین زده نشده است**؛ همهٔ اعداد از اجرای واقعی روی همان فایل نمونهٔ مصنوعی
  هستند و نه یک بنچمارک واقعی. تقسیم آزمایش بیس‌لاین ۳۰ نمونه‌ای است اما ParsBERT و Qwen روی
  تقسیم ۲۳ نمونه‌ای (۱۰۵ آموزش / ۲۲ اعتبارسنجی / ۲۳ آزمایش) ارزیابی شده‌اند، پس اعداد آن‌ها
  کاملاً هم‌سنگ نیستند.
- نکتهٔ سازگاری: در `transformers 5.24.1` پارامتر `warmup_ratio` از `TrainingArguments` حذف شده؛
  اسکریپت‌ها اکنون نسبت گرم‌کردن را روی نسخه‌های ۵+ از طریق `warmup_steps` (عدد اعشاری کوچک‌تر از ۱
  به‌عنوان نسبت گام‌ها) و روی نسخه‌های ۴ از طریق `warmup_ratio` می‌فرستند.
- دادهٔ نمونه مصنوعی و صرفاً برای آزمایش سریع پایپ‌لاین است؛ برای آموزش جدی از یک پیکرهٔ فارسی
  بزرگ‌تر و با مجوز مشخص استفاده کنید.

---

## License

MIT — see [`LICENSE`](LICENSE).
