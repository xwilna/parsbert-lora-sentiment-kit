from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from persian_ft.evaluate import (
    compute_metrics,
    confusion_matrix,
    confusion_matrix_from_csv,
    confusion_matrix_to_csv,
    export_error_analysis,
    main,
    save_metrics_json,
)
from persian_ft.labels import LABELS

# Hand-computed example used across tests.
# labels order: negative(0), neutral(1), positive(2)
Y_TRUE = ["positive", "negative", "neutral", "positive", "negative"]
Y_PRED = ["positive", "neutral", "negative", "positive", "negative"]


class TestConfusionMatrix:
    def test_hand_computed_matrix(self):
        cm = confusion_matrix(Y_TRUE, Y_PRED, LABELS)
        expected = np.array(
            [
                [1, 1, 0],  # true negative: 1 predicted neg, 1 predicted neutral
                [1, 0, 0],  # true neutral: 1 predicted negative
                [0, 0, 2],  # true positive: 2 predicted positive
            ]
        )
        np.testing.assert_array_equal(cm, expected)
        assert cm.sum() == len(Y_TRUE)

    def test_row_and_column_sums(self):
        cm = confusion_matrix(Y_TRUE, Y_PRED, LABELS)
        # Row sums = support per true class.
        np.testing.assert_array_equal(cm.sum(axis=1), [2, 1, 2])
        # Column sums = predictions per class.
        np.testing.assert_array_equal(cm.sum(axis=0), [2, 1, 2])

    def test_custom_label_order(self):
        order = ("positive", "neutral", "negative")
        cm = confusion_matrix(["positive"], ["positive"], order)
        np.testing.assert_array_equal(cm, np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]]))

    def test_unknown_true_label_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix(["positive", "bad"], ["positive", "positive"])

    def test_unknown_pred_label_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix(["positive"], ["bad"])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix(["positive"], ["positive", "negative"])

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix([], [])

    def test_duplicate_labels_raise(self):
        with pytest.raises(ValueError):
            confusion_matrix(["positive"], ["positive"], ["positive", "positive"])


class TestComputeMetrics:
    def setup_method(self):
        self.m = compute_metrics(Y_TRUE, Y_PRED, LABELS)

    def test_accuracy(self):
        assert self.m["accuracy"] == pytest.approx(3 / 5)
        assert self.m["n_samples"] == 5
        assert self.m["n_correct"] == 3
        assert self.m["support"] == 5

    def test_per_class_values(self):
        pc = self.m["per_class"]
        # negative: TP=1, pred count=2, support=2
        assert pc["negative"]["precision"] == pytest.approx(0.5)
        assert pc["negative"]["recall"] == pytest.approx(0.5)
        assert pc["negative"]["f1"] == pytest.approx(0.5)
        assert pc["negative"]["support"] == 2
        # neutral: never predicted correctly
        assert pc["neutral"]["precision"] == pytest.approx(0.0)
        assert pc["neutral"]["recall"] == pytest.approx(0.0)
        assert pc["neutral"]["f1"] == pytest.approx(0.0)
        assert pc["neutral"]["support"] == 1
        # positive: perfect
        assert pc["positive"]["precision"] == pytest.approx(1.0)
        assert pc["positive"]["recall"] == pytest.approx(1.0)
        assert pc["positive"]["f1"] == pytest.approx(1.0)
        assert pc["positive"]["support"] == 2

    def test_macro_and_weighted(self):
        m = self.m
        assert m["macro_precision"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        assert m["macro_recall"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        assert m["macro_f1"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        # weighted by support (2, 1, 2)
        assert m["weighted_precision"] == pytest.approx((0.5 * 2 + 0.0 * 1 + 1.0 * 2) / 5)
        assert m["weighted_recall"] == pytest.approx((0.5 * 2 + 0.0 * 1 + 1.0 * 2) / 5)
        assert m["weighted_f1"] == pytest.approx((0.5 * 2 + 0.0 * 1 + 1.0 * 2) / 5)

    def test_confusion_matrix_field_matches(self):
        np.testing.assert_array_equal(
            np.asarray(self.m["confusion_matrix"]),
            confusion_matrix(Y_TRUE, Y_PRED, LABELS),
        )
        assert self.m["labels"] == list(LABELS)
        assert self.m["unmapped_predictions"] == 0

    def test_metrics_are_json_serializable(self):
        payload = json.dumps(self.m)
        assert json.loads(payload)["accuracy"] == pytest.approx(0.6)

    def test_perfect_predictions(self):
        y = ["negative", "neutral", "positive", "positive", "neutral", "negative"]
        m = compute_metrics(y, y)
        assert m["accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["macro_precision"] == 1.0
        assert m["macro_recall"] == 1.0
        assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]

    def test_missing_class_uses_zero_division(self):
        # neutral never appears in truth or predictions
        m = compute_metrics(["positive", "negative"], ["positive", "negative"])
        assert m["accuracy"] == 1.0
        assert m["per_class"]["neutral"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0,
        }
        assert m["macro_f1"] == pytest.approx(2 / 3)
        # zero_division=1.0 makes the empty class score 1.0
        m1 = compute_metrics(["positive", "negative"], ["positive", "negative"], zero_division=1.0)
        assert m1["per_class"]["neutral"]["f1"] == 1.0
        assert m1["macro_f1"] == pytest.approx(1.0)

    def test_support_subset_works(self):
        m = compute_metrics(["positive", "negative"], ["negative", "negative"], ["negative", "positive"])
        # positive: support 1, never predicted correctly -> recall 0, precision 0 (zero div)
        assert m["per_class"]["positive"]["support"] == 1
        assert m["per_class"]["positive"]["recall"] == pytest.approx(0.0)
        # negative: support 1, TP 1, predicted twice -> recall 1.0, precision 0.5
        assert m["per_class"]["negative"]["recall"] == pytest.approx(1.0)
        assert m["per_class"]["negative"]["precision"] == pytest.approx(0.5)
        assert m["per_class"]["negative"]["f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)
        assert m["accuracy"] == pytest.approx(0.5)
        # a label with zero support and zero predictions gives 0 via zero_division
        m2 = compute_metrics(["positive", "negative"], ["positive", "negative"], ["negative", "positive", "neutral"])
        assert m2["per_class"]["neutral"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}

    def test_unknown_prediction_raises_by_default(self):
        with pytest.raises(ValueError):
            compute_metrics(["positive"], ["garbage"])

    def test_unknown_prediction_allowed_counts_as_miss(self):
        m = compute_metrics(
            ["positive", "positive", "negative"],
            ["positive", "garbage", "negative"],
            allow_unknown_predictions=True,
        )
        assert m["accuracy"] == pytest.approx(2 / 3)
        assert m["unmapped_predictions"] == 1
        assert m["per_class"]["positive"]["recall"] == pytest.approx(0.5)
        assert m["per_class"]["positive"]["precision"] == pytest.approx(1.0)
        assert m["per_class"]["negative"]["f1"] == pytest.approx(1.0)
        # macro F1 over 3 classes: negative=1, neutral=0, positive=2/3
        assert m["macro_f1"] == pytest.approx((1.0 + 0.0 + 2 / 3) / 3)
        # confusion matrix only holds mapped predictions
        assert np.asarray(m["confusion_matrix"]).sum() == 2

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            compute_metrics(["positive"], [])

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            compute_metrics([], [])


class TestConfusionMatrixCsv:
    def test_roundtrip_and_layout(self, tmp_path):
        cm = confusion_matrix(Y_TRUE, Y_PRED, LABELS)
        path = tmp_path / "cm.csv"
        returned = confusion_matrix_to_csv(cm, LABELS, path)
        assert returned == path
        assert path.exists()

        rows = list(csv.reader(path.open(encoding="utf-8")))
        assert rows[0] == ["true\\pred", "negative", "neutral", "positive", "support"]
        assert rows[1] == ["negative", "1", "1", "0", "2"]
        assert rows[2] == ["neutral", "1", "0", "0", "1"]
        assert rows[3] == ["positive", "0", "0", "2", "2"]
        assert rows[4] == ["total", "2", "1", "2", "5"]

        loaded, labels = confusion_matrix_from_csv(path)
        assert labels == list(LABELS)
        np.testing.assert_array_equal(loaded, cm)

    def test_shape_mismatch_raises(self, tmp_path):
        with pytest.raises(ValueError):
            confusion_matrix_to_csv(np.zeros((2, 2), dtype=int), LABELS, tmp_path / "cm.csv")


class TestErrorAnalysisExport:
    def test_only_errors_by_default(self, tmp_path):
        path = tmp_path / "errors.csv"
        n = export_error_analysis(
            path,
            ["متن یک", "متن دو", "متن سه"],
            ["positive", "negative", "neutral"],
            ["positive", "positive", "neutral"],
            confidence=[0.99, 0.61, 0.80],
        )
        assert n == 1
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        assert len(rows) == 1
        assert rows[0]["index"] == "1"
        assert rows[0]["text"] == "متن دو"
        assert rows[0]["true_label"] == "negative"
        assert rows[0]["predicted_label"] == "positive"
        assert rows[0]["confidence"] == "0.6100"
        assert rows[0]["correct"] == "false"

    def test_all_rows_and_no_confidence(self, tmp_path):
        path = tmp_path / "all.csv"
        n = export_error_analysis(
            path,
            ["a", "b"],
            ["positive", "negative"],
            ["positive", "positive"],
            only_errors=False,
        )
        assert n == 2
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        assert [r["correct"] for r in rows] == ["true", "false"]
        assert rows[0]["confidence"] == ""

    def test_confidence_length_mismatch(self, tmp_path):
        with pytest.raises(ValueError):
            export_error_analysis(tmp_path / "x.csv", ["a"], ["positive"], ["positive"], confidence=[0.1, 0.2])

    def test_texts_length_mismatch(self, tmp_path):
        with pytest.raises(ValueError):
            export_error_analysis(tmp_path / "x.csv", ["a", "b"], ["positive"], ["positive"])


class TestSaveMetricsAndCli:
    def test_save_metrics_json_preserves_persian(self, tmp_path):
        path = tmp_path / "nested" / "metrics.json"
        save_metrics_json(path, {"نکته": "مقدار", "accuracy": 0.5})
        raw = path.read_text(encoding="utf-8")
        assert "نکته" in raw
        assert json.loads(raw)["accuracy"] == 0.5

    def test_cli_computes_and_writes(self, tmp_path):
        true_csv = tmp_path / "true.csv"
        pred_csv = tmp_path / "pred.csv"
        with true_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "label"])
            for t, l in zip(["الف", "ب", "ج", "د"], ["positive", "negative", "neutral", "positive"]):
                w.writerow([t, l])
        with pred_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["text", "label"])
            for t, l in zip(["الف", "ب", "ج", "د"], ["positive", "positive", "neutral", "positive"]):
                w.writerow([t, l])
        out_dir = tmp_path / "out"
        rc = main(["--true", str(true_csv), "--pred", str(pred_csv), "--out-dir", str(out_dir), "--prefix", "demo"])
        assert rc == 0
        metrics = json.loads((out_dir / "demo_metrics.json").read_text(encoding="utf-8"))
        assert metrics["accuracy"] == pytest.approx(0.75)
        assert metrics["n_samples"] == 4
        assert (out_dir / "demo_confusion_matrix.csv").exists()
