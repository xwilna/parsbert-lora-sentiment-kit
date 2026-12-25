# Dataset notes

## `sample_reviews.csv` (bundled)

- **What it is:** a small, **synthetic smoke-test fixture** written specifically for this
  repository. 150 short Persian reviews (50 `positive`, 50 `negative`, 50 `neutral`) across
  everyday domains (online shopping, food, hotel, app, electronics, services, etc.).
- **What it is not:** it is **not** scraped from any website, **not** a benchmark, and
  **not** large enough to train a meaningful ParsBERT/Qwen model. Its purpose is to let the
  CPU baseline and the GPU scripts run end-to-end with a deterministic split.
- **Format:** UTF-8 CSV, columns `id,text,label`.
- **Labels:** exactly `negative`, `neutral`, `positive`. Persian forms (منفی / خنثی / مثبت)
  are also accepted by the loader.
- **Orthography:** intentionally includes natural variation (Arabic `ي`/`ك`, Persian digits,
  ZWNJ variants, emojis, mixed sentiment/neutral reviews) so text normalization is exercised.
- **License:** same as the repository (MIT).

## Numbers recorded in the README

The baseline numbers recorded in the README and `results/baseline_metrics.json` were measured
on this fixture with a fixed 80/20 stratified split (`--seed 42`) plus 5-fold stratified CV.
Because the fixture is tiny and synthetic, expect large confidence intervals (CV std ≈ 0.08–0.09).

## Using a real dataset

Any UTF-8 CSV with `text` and `label` columns works:

```bash
python -m persian_ft.baseline --data /path/to/your_reviews.csv --out-dir results_real
python -m persian_ft.train_parsbert --data /path/to/your_reviews.csv --output-dir outputs/parsbert
```

For meaningful Persian sentiment models, use a larger public corpus (for example SnappFood /
Digikala product reviews or another licensed Persian sentiment dataset) and check its license
and redistribution terms before committing data to the repository.
