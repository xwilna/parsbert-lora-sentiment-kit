from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from persian_ft.baseline import (
    build_parser,
    build_pipeline,
    class_counts,
    load_dataset,
    main,
    run_baseline,
)
from persian_ft.labels import LABELS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "sample_reviews.csv"


def _write_tiny_dataset(path: Path, n_per_class: int = 10) -> Path:
    """Write a tiny, easily separable synthetic CSV for fast pipeline tests."""
    pos_words = ["عالی", "خوشمزه", "سریع", "راضی", "خوب"]
    neg_words = ["افتضاح", "سرد", "خراب", "کند", "پشیمون"]
    neu_words = ["معمولی", "متوسط", "شاید", "نظری", "عادی"]
    rows = []
    for i in range(n_per_class):
        rows.append((f"خدمات {pos_words[i % 5]} بود و خیلی {pos_words[(i + 1) % 5]} 👍", "positive"))
        rows.append((f"تجربه {neg_words[i % 5]} بود و واقعاً {neg_words[(i + 1) % 5]} 👎", "negative"))
        rows.append((f"کیفیت {neu_words[i % 5]} بود، {neu_words[(i + 1) % 5]}", "neutral"))
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "label"])
        for idx, (t, l) in enumerate(rows, start=1):
            w.writerow([f"t{idx:03d}", t, l])
    return path


class TestDatasetFixture:
    def test_sample_dataset_is_balanced_and_valid(self):
        texts, labels = load_dataset(SAMPLE_CSV)
        assert len(texts) == 150
        assert class_counts(labels) == {"negative": 50, "neutral": 50, "positive": 50}
        assert all(lbl in LABELS for lbl in labels)
        assert all(t.strip() for t in texts)

    def test_sample_dataset_has_no_duplicate_texts(self):
        texts, _ = load_dataset(SAMPLE_CSV)
        assert len(set(texts)) == len(texts)


class TestLoadDatasetErrors:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset(tmp_path / "nope.csv")

    def test_missing_column(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("text,other\nسلام,positive\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing column"):
            load_dataset(p)

    def test_unknown_label_reports_row(self, tmp_path):
        p = tmp_path / "bad_label.csv"
        p.write_text("text,label\nسلام,positive\nخوب,whatever\n", encoding="utf-8")
        with pytest.raises(ValueError, match=":3:"):
            load_dataset(p)

    def test_empty_text_rejected(self, tmp_path):
        p = tmp_path / "empty_text.csv"
        p.write_text("text,label\n,positive\n", encoding="utf-8")
        with pytest.raises(ValueError, match="empty text"):
            load_dataset(p)

    def test_empty_file_rejected(self, tmp_path):
        p = tmp_path / "empty.csv"
        p.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            load_dataset(p)

    def test_persian_and_alias_labels_normalized(self, tmp_path):
        p = tmp_path / "aliases.csv"
        p.write_text("text,label\nخوب,مثبت\nبد,neg\nمعمولی,NEUTRAL\n", encoding="utf-8")
        _, labels = load_dataset(p)
        assert labels == ["positive", "negative", "neutral"]


class TestPipeline:
    def test_invalid_model_raises(self):
        with pytest.raises(ValueError):
            build_pipeline("transformer")

    def test_pipeline_components(self):
        pipe = build_pipeline("logreg", seed=7)
        names = [name for name, _ in pipe.steps]
        assert names == ["features", "classifier"]
        logreg = pipe.named_steps["classifier"]
        assert logreg.random_state == 7
        union = pipe.named_steps["features"]
        feature_names = [name for name, _ in union.transformer_list]
        assert feature_names == ["word_tfidf", "char_tfidf"]

    def test_svm_pipeline(self):
        pipe = build_pipeline("svm")
        assert type(pipe.named_steps["classifier"]).__name__ == "LinearSVC"


class TestRunBaseline:
    def test_end_to_end_on_tiny_dataset(self, tmp_path):
        data = _write_tiny_dataset(tmp_path / "tiny.csv")
        out = tmp_path / "out"
        payload = run_baseline(data, out, seed=42, test_size=0.25, cv_folds=3, verbose=False)

        assert payload["kind"] == "measured_local_cpu_baseline"
        assert payload["dataset"]["n_samples"] == 30
        assert payload["dataset"]["n_train"] == 22
        assert payload["dataset"]["n_test"] == 8
        assert set(payload["models"]) == {"tfidf_logreg", "tfidf_linearsvm"}

        for name in ("tfidf_logreg", "tfidf_linearsvm"):
            m = payload["models"][name]["metrics"]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["macro_f1"] <= 1.0
            assert m["n_samples"] == 8
            assert m["labels"] == list(LABELS)
            cm = np.asarray(m["confusion_matrix"])
            assert cm.shape == (3, 3)
            # Every test sample is counted exactly once in the matrix.
            assert int(cm.sum()) == 8
            assert cm.sum(axis=1).tolist() == [m["per_class"][lbl]["support"] for lbl in LABELS]

            cv = payload["models"][name]["cv"]
            assert cv["n_splits"] == 3
            assert len(cv["folds"]["test_accuracy"]) == 3
            assert 0.0 <= cv["mean"]["macro_f1"] <= 1.0

        # Files written and consistent.
        metrics_path = out / "baseline_metrics.json"
        assert metrics_path.exists()
        on_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert on_disk["primary_model"] == "tfidf_logreg"
        for name in ("tfidf_logreg", "tfidf_linearsvm"):
            cm_file = out / f"confusion_matrix_{name}.csv"
            pred_file = out / f"predictions_test_{name}.csv"
            err_file = out / f"error_analysis_{name}.csv"
            assert cm_file.exists() and pred_file.exists() and err_file.exists()
            preds = list(csv.DictReader(pred_file.open(encoding="utf-8")))
            assert len(preds) == 8
            assert all(set(r) >= {"text", "true_label", "predicted_label", "confidence", "correct"} for r in preds)
            n_correct = sum(1 for r in preds if r["correct"] == "true")
            m = on_disk["models"][name]["metrics"]
            assert n_correct == m["n_correct"]
            errs = list(csv.DictReader(err_file.open(encoding="utf-8")))
            assert len(errs) == on_disk["models"][name]["artifacts"]["n_test_errors"]
            assert len(errs) == 8 - n_correct
            assert all(r["correct"] == "false" for r in errs)

    def test_separable_tiny_dataset_scores_high(self, tmp_path):
        data = _write_tiny_dataset(tmp_path / "tiny.csv", n_per_class=12)
        payload = run_baseline(
            data, tmp_path / "out", seed=1, test_size=0.25, cv_folds=3, models=("logreg",), verbose=False
        )
        m = payload["models"]["tfidf_logreg"]["metrics"]
        assert m["accuracy"] >= 0.9
        assert m["macro_f1"] >= 0.9

    def test_deterministic_with_seed(self, tmp_path):
        data = _write_tiny_dataset(tmp_path / "tiny.csv")
        p1 = run_baseline(data, tmp_path / "a", seed=123, cv_folds=2, models=("logreg",), verbose=False)
        p2 = run_baseline(data, tmp_path / "b", seed=123, cv_folds=2, models=("logreg",), verbose=False)
        assert p1["models"]["tfidf_logreg"]["metrics"]["accuracy"] == p2["models"]["tfidf_logreg"]["metrics"]["accuracy"]
        assert p1["models"]["tfidf_logreg"]["metrics"]["confusion_matrix"] == p2["models"]["tfidf_logreg"]["metrics"]["confusion_matrix"]
        assert p1["dataset"]["class_counts"] == p2["dataset"]["class_counts"]

    def test_too_small_dataset_raises(self, tmp_path):
        p = tmp_path / "too_small.csv"
        p.write_text("text,label\nخوب,positive\nبد,negative\n", encoding="utf-8")
        with pytest.raises(ValueError):
            run_baseline(p, tmp_path / "out", verbose=False)

    def test_unknown_model_raises(self, tmp_path):
        data = _write_tiny_dataset(tmp_path / "tiny.csv")
        with pytest.raises(ValueError):
            run_baseline(data, tmp_path / "out", models=("nope",), verbose=False)

    def test_sample_dataset_runs(self, tmp_path):
        out = tmp_path / "sample_out"
        payload = run_baseline(
            SAMPLE_CSV, out, seed=42, test_size=0.2, cv_folds=5, models=("logreg", "svm"), verbose=False
        )
        assert payload["dataset"]["n_samples"] == 150
        assert payload["dataset"]["n_train"] == 120
        assert payload["dataset"]["n_test"] == 30
        for name in ("tfidf_logreg", "tfidf_linearsvm"):
            m = payload["models"][name]["metrics"]
            assert 0.0 < m["macro_f1"] <= 1.0
            assert int(np.asarray(m["confusion_matrix"]).sum()) == 30


class TestCli:
    def test_parser_defaults(self):
        args = build_parser().parse_args([])
        assert args.data == "data/sample_reviews.csv"
        assert args.out_dir == "results"
        assert args.seed == 42
        assert args.models == ["logreg", "svm"]

    def test_cli_main_writes_metrics(self, tmp_path):
        data = _write_tiny_dataset(tmp_path / "tiny.csv")
        out = tmp_path / "cli_out"
        rc = main(
            [
                "--data",
                str(data),
                "--out-dir",
                str(out),
                "--models",
                "logreg",
                "--cv-folds",
                "2",
                "--quiet",
            ]
        )
        assert rc == 0
        payload = json.loads((out / "baseline_metrics.json").read_text(encoding="utf-8"))
        assert list(payload["models"]) == ["tfidf_logreg"]
