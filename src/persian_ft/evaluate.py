"""Shared evaluation utilities (pure Python + numpy, no scikit-learn needed).

Provides
--------
- :func:`confusion_matrix` — labeled confusion matrix (rows=true, cols=pred).
- :func:`compute_metrics` — accuracy, macro/weighted precision/recall/F1 and
  per-class metrics, matching scikit-learn's definitions (including
  ``zero_division=0.0``) so results are directly comparable.
- :func:`confusion_matrix_to_csv` / :func:`confusion_matrix_from_csv`.
- :func:`export_error_analysis` — CSV of misclassified examples.
- :func:`save_metrics_json`.

A small CLI is included::

    python -m persian_ft.evaluate --true labels_true.csv --pred labels_pred.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .labels import LABELS, decode_label

DEFAULT_LABELS: tuple[str, ...] = LABELS


def _as_str_list(values: Iterable[str]) -> list[str]:
    return [str(v) for v in values]


def _validate_pair(y_true: Sequence[str], y_pred: Sequence[str]) -> tuple[list[str], list[str]]:
    y_true_l = _as_str_list(y_true)
    y_pred_l = _as_str_list(y_pred)
    if len(y_true_l) != len(y_pred_l):
        raise ValueError(
            f"y_true and y_pred must have the same length "
            f"({len(y_true_l)} != {len(y_pred_l)})"
        )
    if not y_true_l:
        raise ValueError("Cannot compute metrics on empty inputs")
    return y_true_l, y_pred_l


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = DEFAULT_LABELS,
) -> np.ndarray:
    """Compute a confusion matrix with rows = true label, columns = predicted.

    Parameters
    ----------
    y_true, y_pred:
        Sequences of label strings (e.g. ``["positive", "negative", ...]``).
    labels:
        Ordered list of labels that defines the matrix axes.

    Raises
    ------
    ValueError
        On length mismatch, empty input, or any label (true or predicted)
        that is not in ``labels``.
    """
    labels_l = _as_str_list(labels)
    if len(set(labels_l)) != len(labels_l):
        raise ValueError(f"labels contains duplicates: {labels_l}")
    index = {lbl: i for i, lbl in enumerate(labels_l)}

    y_true_l, y_pred_l = _validate_pair(y_true, y_pred)
    n = len(labels_l)
    cm = np.zeros((n, n), dtype=np.int64)

    for i, (t, p) in enumerate(zip(y_true_l, y_pred_l)):
        if t not in index:
            raise ValueError(f"Unknown true label {t!r} at index {i}")
        if p not in index:
            raise ValueError(f"Unknown predicted label {p!r} at index {i}")
        cm[index[t], index[p]] += 1

    return cm


def _safe_divide(numerator: float, denominator: float, zero_division: float = 0.0) -> float:
    if denominator == 0:
        return float(zero_division)
    return float(numerator) / float(denominator)


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = DEFAULT_LABELS,
    *,
    zero_division: float = 0.0,
    allow_unknown_predictions: bool = False,
) -> dict:
    """Compute classification metrics from string labels.

    Returns a JSON-serializable dict with:

    - ``accuracy``
    - ``macro_precision``, ``macro_recall``, ``macro_f1`` (unweighted mean
      over ``labels``)
    - ``weighted_precision``, ``weighted_recall``, ``weighted_f1`` (support
      weighted mean over ``labels``)
    - ``per_class``: ``{label: {precision, recall, f1, support}}``
    - ``labels``, ``support`` (number of samples), ``n_samples``
    - ``confusion_matrix``: list of lists (rows=true, cols=pred)
    - ``unmapped_predictions``: count of predictions outside ``labels``
      (always 0 unless ``allow_unknown_predictions=True``)

    With ``allow_unknown_predictions=True`` a predicted label outside
    ``labels`` counts as a miss for the true class (it lowers recall and
    accuracy, never precision) — the same convention as
    ``sklearn.metrics.f1_score(labels=labels)``.
    """
    labels_l = _as_str_list(labels)
    if len(set(labels_l)) != len(labels_l):
        raise ValueError(f"labels contains duplicates: {labels_l}")

    y_true_l, y_pred_l = _validate_pair(y_true, y_pred)
    index = {lbl: i for i, lbl in enumerate(labels_l)}

    for i, t in enumerate(y_true_l):
        if t not in index:
            raise ValueError(f"Unknown true label {t!r} at index {i}")

    unmapped = 0
    tp = np.zeros(len(labels_l), dtype=np.int64)
    pred_count = np.zeros(len(labels_l), dtype=np.int64)
    support = np.zeros(len(labels_l), dtype=np.int64)

    for p, t in zip(y_pred_l, y_true_l):
        ti = index[t]
        support[ti] += 1
        if p in index:
            pi = index[p]
            pred_count[pi] += 1
            if pi == ti:
                tp[ti] += 1
        else:
            if not allow_unknown_predictions:
                raise ValueError(
                    f"Unknown predicted label {p!r}; pass "
                    "allow_unknown_predictions=True to count it as incorrect"
                )
            unmapped += 1

    n = len(y_true_l)
    n_correct = int(np.sum((np.asarray(y_true_l) == np.asarray(y_pred_l))))
    accuracy = _safe_divide(n_correct, n, zero_division)

    per_class: dict[str, dict[str, float | int]] = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, lbl in enumerate(labels_l):
        precision = _safe_divide(tp[i], pred_count[i], zero_division)
        recall = _safe_divide(tp[i], support[i], zero_division)
        f1 = _safe_divide(2 * precision * recall, precision + recall, zero_division)
        per_class[lbl] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support[i]),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(int(support[i]))

    total_support = int(sum(supports))

    def _weighted(values: list[float]) -> float:
        if total_support == 0:
            return float(zero_division)
        return float(sum(v * s for v, s in zip(values, supports)) / total_support)

    cm = np.zeros((len(labels_l), len(labels_l)), dtype=np.int64)
    for t, p in zip(y_true_l, y_pred_l):
        if p in index:
            cm[index[t], index[p]] += 1

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)) if precisions else float(zero_division),
        "macro_recall": float(np.mean(recalls)) if recalls else float(zero_division),
        "macro_f1": float(np.mean(f1s)) if f1s else float(zero_division),
        "weighted_precision": _weighted(precisions),
        "weighted_recall": _weighted(recalls),
        "weighted_f1": _weighted(f1s),
        "per_class": per_class,
        "labels": labels_l,
        "support": total_support,
        "n_samples": n,
        "n_correct": n_correct,
        "unmapped_predictions": int(unmapped),
        "confusion_matrix": cm.tolist(),
    }


def confusion_matrix_to_csv(
    cm: np.ndarray | Sequence[Sequence[int]],
    labels: Sequence[str],
    path: str | Path,
) -> Path:
    """Write a confusion matrix to CSV (rows=true label, cols=predicted label)."""
    labels_l = _as_str_list(labels)
    matrix = np.asarray(cm)
    if matrix.shape != (len(labels_l), len(labels_l)):
        raise ValueError(
            f"Confusion matrix shape {matrix.shape} does not match "
            f"{len(labels_l)} labels"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\pred", *labels_l, "support"])
        for i, lbl in enumerate(labels_l):
            writer.writerow([lbl, *[int(v) for v in matrix[i]], int(matrix[i].sum())])
        writer.writerow(["total", *[int(v) for v in matrix.sum(axis=0)], int(matrix.sum())])
    return path


def confusion_matrix_from_csv(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read a matrix written by :func:`confusion_matrix_to_csv`."""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError(f"Empty confusion matrix CSV: {path}")
    header = rows[0]
    labels = header[1:-1]  # drop corner cell and trailing 'support'
    matrix_rows = [r for r in rows[1:] if r and r[0] != "total"]
    matrix = np.asarray([[int(v) for v in r[1 : 1 + len(labels)]] for r in matrix_rows], dtype=np.int64)
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError(f"Malformed confusion matrix CSV: {path}")
    return matrix, labels


def export_error_analysis(
    path: str | Path,
    texts: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    confidence: Sequence[float] | None = None,
    only_errors: bool = True,
) -> int:
    """Export misclassified examples (or all examples) to a CSV file.

    Columns: ``index,text,true_label,predicted_label,confidence,correct``.
    ``confidence`` is blank when not supplied. Returns the number of rows
    written (excluding the header).
    """
    texts_l = _as_str_list(texts)
    y_true_l, y_pred_l = _validate_pair(y_true, y_pred)
    if len(texts_l) != len(y_true_l):
        raise ValueError(
            f"texts length ({len(texts_l)}) must match labels ({len(y_true_l)})"
        )
    conf_l: list[float | None]
    if confidence is None:
        conf_l = [None] * len(y_true_l)
    else:
        if len(confidence) != len(y_true_l):
            raise ValueError("confidence length must match labels")
        conf_l = [float(c) if c is not None else None for c in confidence]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "text", "true_label", "predicted_label", "confidence", "correct"])
        for i, (txt, t, p) in enumerate(zip(texts_l, y_true_l, y_pred_l)):
            correct = t == p
            if only_errors and correct:
                continue
            conf = conf_l[i]
            writer.writerow(
                [i, txt, t, p, "" if conf is None else f"{conf:.4f}", str(correct).lower()]
            )
            written += 1
    return written


def save_metrics_json(path: str | Path, payload: dict) -> Path:
    """Save a metrics dict as pretty-printed UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def _read_label_column(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "label" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a CSV with a 'label' column")
        return [row["label"] for row in reader]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m persian_ft.evaluate",
        description="Compute accuracy/macro-F1 and a confusion matrix from two label CSVs.",
    )
    parser.add_argument("--true", required=True, help="CSV with a 'label' column (gold labels)")
    parser.add_argument("--pred", required=True, help="CSV with a 'label' column (predicted labels)")
    parser.add_argument("--out-dir", default="results", help="Directory for metrics.json and confusion_matrix.csv")
    parser.add_argument("--prefix", default="eval", help="Output file prefix")
    args = parser.parse_args(argv)

    y_true = _read_label_column(args.true)
    y_pred = _read_label_column(args.pred)
    metrics = compute_metrics(y_true, y_pred)
    out_dir = Path(args.out_dir)
    save_metrics_json(out_dir / f"{args.prefix}_metrics.json", metrics)
    confusion_matrix_to_csv(
        np.asarray(metrics["confusion_matrix"]),
        metrics["labels"],
        out_dir / f"{args.prefix}_confusion_matrix.csv",
    )
    print(
        f"accuracy={metrics['accuracy']:.4f}  macro_f1={metrics['macro_f1']:.4f}  "
        f"n={metrics['n_samples']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
