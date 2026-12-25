"""Runnable CPU baseline: TF-IDF + Logistic Regression / Linear SVM.

This is the only model in the repository whose numbers are *measured* in this
environment (laptop CPU, no GPU). It trains on any CSV with ``text`` and
``label`` columns and writes:

- ``baseline_metrics.json`` — holdout metrics, stratified K-fold CV summary,
  dataset metadata, per-class metrics and confusion matrices;
- ``confusion_matrix_<model>.csv`` — rows=true, cols=predicted;
- ``predictions_test_<model>.csv`` — every test example with confidence;
- ``error_analysis_<model>.csv`` — misclassified test examples.

Usage::

    python -m persian_ft.baseline --data data/sample_reviews.csv --out-dir results

tokens are word (1-2)-grams plus character (2-5)-grams inside a TF-IDF
``FeatureUnion``; input text is passed through :func:`persian_ft.normalize`.
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from .evaluate import (
    compute_metrics,
    confusion_matrix_to_csv,
    export_error_analysis,
    save_metrics_json,
)
from .labels import ID2LABEL, LABELS, decode_label, encode_label, encode_labels
from .normalize import normalize

MODEL_REGISTRY = ("logreg", "svm")
MODEL_DISPLAY_NAMES = {
    "logreg": "tfidf_logreg",
    "svm": "tfidf_linearsvm",
}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_dataset(
    data_path: str | Path,
    text_col: str = "text",
    label_col: str = "label",
) -> tuple[list[str], list[str]]:
    """Load and validate a UTF-8 CSV with text and label columns.

    Returns raw texts and canonical string labels (``negative``/``neutral``/
    ``positive``). Rows with an empty text are rejected so that metrics are
    not silently computed over missing inputs.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    texts: list[str] = []
    labels: list[str] = []
    with data_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{data_path} is empty")
        missing = [c for c in (text_col, label_col) if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{data_path} is missing column(s) {missing}; "
                f"found {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader, start=2):
            text = (row.get(text_col) or "").strip()
            raw_label = (row.get(label_col) or "").strip()
            if not text:
                raise ValueError(f"{data_path}:{row_idx}: empty text")
            try:
                label = ID2LABEL[encode_label(raw_label)]
            except ValueError as exc:
                raise ValueError(f"{data_path}:{row_idx}: {exc}") from exc
            texts.append(text)
            labels.append(label)

    if not texts:
        raise ValueError(f"{data_path} contains no rows")
    return texts, labels


def class_counts(labels: Sequence[str]) -> dict[str, int]:
    """Count occurrences of every canonical label (all labels present)."""
    return {lbl: int(sum(1 for x in labels if x == lbl)) for lbl in LABELS}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def build_pipeline(model: str = "logreg", *, seed: int = 42, C: float | None = None):
    """Build a TF-IDF + linear classifier scikit-learn pipeline.

    ``model`` is ``"logreg"`` (default) or ``"svm"`` (LinearSVC).
    Text normalization is applied inside the vectorizer ``preprocessor`` so the
    pipeline is the single source of truth for preprocessing.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    if model not in MODEL_REGISTRY:
        raise ValueError(f"model must be one of {MODEL_REGISTRY}, got {model!r}")

    word_vectorizer = TfidfVectorizer(
        preprocessor=normalize,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_df=0.95,
        lowercase=True,
    )
    char_vectorizer = TfidfVectorizer(
        preprocessor=normalize,
        analyzer="char_wb",
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=2,
        lowercase=True,
    )
    features = FeatureUnion(
        [("word_tfidf", word_vectorizer), ("char_tfidf", char_vectorizer)]
    )

    if model == "logreg":
        import inspect

        c_value = 5.0 if C is None else C
        kwargs: dict = {
            "max_iter": 2000,
            "random_state": seed,
            "solver": "lbfgs",
        }
        # scikit-learn 1.10+ deprecates ``C`` in favour of ``alpha`` (alpha = 1/C).
        if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
            kwargs["alpha"] = 1.0 / c_value
        else:
            kwargs["C"] = c_value
        classifier = LogisticRegression(**kwargs)
    else:
        classifier = LinearSVC(
            C=0.5 if C is None else C,
            random_state=seed,
        )

    return Pipeline([("features", features), ("classifier", classifier)])


def _predict_labels_and_confidence(pipe, texts: Sequence[str]) -> tuple[list[str], list[float] | None]:
    """Return predicted label strings and a confidence score per example.

    For probabilistic classifiers the confidence is ``max P(class | x)``. For
    margin classifiers it is the softmax of the decision function (a
    heuristic ranking score, documented as not calibrated).
    """
    classes = list(pipe.classes_)
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(list(texts))
        idx = proba.argmax(axis=1)
        conf = proba[np.arange(len(idx)), idx].astype(float)
        return [decode_label(classes[i]) for i in idx], [float(c) for c in conf]

    decision = pipe.decision_function(list(texts))
    decision = np.asarray(decision)
    if decision.ndim == 1:
        decision = np.column_stack([-decision, decision])
        classes = classes[:2]
    shifted = decision - decision.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    idx = decision.argmax(axis=1)
    conf = probs[np.arange(len(idx)), idx].astype(float)
    return [decode_label(classes[i]) for i in idx], [float(c) for c in conf]


def _write_predictions_csv(
    path: Path,
    texts: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidence: Sequence[float] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "text", "true_label", "predicted_label", "confidence", "correct"])
        for i, (txt, t, p) in enumerate(zip(texts, y_true, y_pred)):
            conf = confidence[i] if confidence is not None else None
            writer.writerow(
                [i, txt, t, p, "" if conf is None else f"{conf:.4f}", str(t == p).lower()]
            )


# --------------------------------------------------------------------------- #
# Experiment runner
# --------------------------------------------------------------------------- #
def run_baseline(
    data_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 42,
    test_size: float = 0.2,
    cv_folds: int = 5,
    models: Sequence[str] = MODEL_REGISTRY,
    text_col: str = "text",
    label_col: str = "label",
    verbose: bool = True,
) -> dict:
    """Train, evaluate and persist the CPU baseline. Returns the metrics dict."""
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

    started = time.perf_counter()
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in models:
        if model not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {model!r}; choose from {MODEL_REGISTRY}")

    raw_texts, labels = load_dataset(data_path, text_col=text_col, label_col=label_col)
    y_ids = encode_labels(labels)

    counts = class_counts(labels)
    min_count = min(counts.values())
    if min_count < 2:
        raise ValueError(
            f"Every class needs at least 2 examples for a stratified split; got {counts}"
        )

    try:
        train_texts, test_texts, train_ids, test_ids = train_test_split(
            raw_texts, y_ids, test_size=test_size, random_state=seed, stratify=y_ids
        )
    except ValueError as exc:
        raise ValueError(
            f"Stratified split failed (class counts {counts}, test_size={test_size}); "
            "add more examples per class or change --test-size"
        ) from exc

    train_labels = [decode_label(i) for i in train_ids]
    test_labels = [decode_label(i) for i in test_ids]

    cv_n_splits = min(cv_folds, min_count)
    cv = (
        StratifiedKFold(n_splits=cv_n_splits, shuffle=True, random_state=seed)
        if cv_n_splits >= 2
        else None
    )

    models_payload: dict[str, dict] = {}
    for model in models:
        name = MODEL_DISPLAY_NAMES[model]
        pipe = build_pipeline(model, seed=seed)
        pipe.fit(train_texts, train_ids)

        pred_labels, confidence = _predict_labels_and_confidence(pipe, test_texts)
        metrics = compute_metrics(test_labels, pred_labels, labels=LABELS)

        cm_path = confusion_matrix_to_csv(
            np.asarray(metrics["confusion_matrix"]),
            LABELS,
            out_dir / f"confusion_matrix_{name}.csv",
        )
        pred_path = out_dir / f"predictions_test_{name}.csv"
        _write_predictions_csv(pred_path, test_texts, test_labels, pred_labels, confidence)

        err_path = out_dir / f"error_analysis_{name}.csv"
        n_errors = export_error_analysis(
            err_path,
            test_texts,
            test_labels,
            pred_labels,
            confidence=confidence,
            only_errors=True,
        )

        cv_result = None
        if cv is not None:
            scoring = {
                "accuracy": "accuracy",
                "macro_f1": "f1_macro",
                "weighted_f1": "f1_weighted",
            }
            cv_scores = cross_validate(
                build_pipeline(model, seed=seed),
                raw_texts,
                y_ids,
                cv=cv,
                scoring=scoring,
                error_score="raise",
            )
            cv_result = {
                "n_splits": int(cv_n_splits),
                "folds": {
                    metric: [float(v) for v in values]
                    for metric, values in cv_scores.items()
                    if metric.startswith("test_")
                },
                "mean": {
                    metric.replace("test_", ""): float(np.mean(values))
                    for metric, values in cv_scores.items()
                    if metric.startswith("test_")
                },
                "std": {
                    metric.replace("test_", ""): float(np.std(values, ddof=0))
                    for metric, values in cv_scores.items()
                    if metric.startswith("test_")
                },
            }

        models_payload[name] = {
            "algorithm": (
                "TF-IDF (word 1-2 grams + char_wb 2-5 grams) + LogisticRegression"
                if model == "logreg"
                else "TF-IDF (word 1-2 grams + char_wb 2-5 grams) + LinearSVC "
                "(softmax of decision_function used as heuristic confidence)"
            ),
            "classifier": "LogisticRegression(C=5.0, max_iter=2000, solver=lbfgs)"
            if model == "logreg"
            else "LinearSVC(C=0.5)",
            "metrics": metrics,
            "cv": cv_result,
            "artifacts": {
                "confusion_matrix_csv": str(cm_path.relative_to(out_dir)),
                "predictions_csv": str(pred_path.relative_to(out_dir)),
                "error_analysis_csv": str(err_path.relative_to(out_dir)),
                "n_test_errors": int(n_errors),
            },
        }

        if verbose:
            print(
                f"[{name}] test accuracy={metrics['accuracy']:.4f}  "
                f"macro_f1={metrics['macro_f1']:.4f}  "
                f"errors={n_errors}/{len(test_labels)}"
            )
            if cv_result is not None:
                print(
                    f"[{name}] {cv_n_splits}-fold CV "
                    f"accuracy={cv_result['mean']['accuracy']:.4f}"
                    f"±{cv_result['std']['accuracy']:.4f}  "
                    f"macro_f1={cv_result['mean']['macro_f1']:.4f}"
                    f"±{cv_result['std']['macro_f1']:.4f}"
                )

    try:
        rel_data = str(data_path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        rel_data = str(data_path)

    try:
        import sklearn

        sklearn_version = sklearn.__version__
    except Exception:  # pragma: no cover - sklearn is a hard dependency here
        sklearn_version = "unknown"

    payload = {
        "kind": "measured_local_cpu_baseline",
        "note": (
            "Numbers below were measured by running this script on CPU on the "
            "small sample fixture in data/sample_reviews.csv. They say nothing "
            "about ParsBERT or Qwen fine-tuning quality, which is not run here."
        ),
        "dataset": {
            "path": rel_data,
            "n_samples": len(raw_texts),
            "class_counts": counts,
            "n_train": len(train_texts),
            "n_test": len(test_texts),
            "test_size": test_size,
            "seed": seed,
            "normalization": {
                "digit_strategy": "ascii",
                "zwnj_strategy": "keep",
                "remove_diacritics": True,
            },
        },
        "split": {
            "train_class_counts": class_counts(train_labels),
            "test_class_counts": class_counts(test_labels),
        },
        "primary_model": MODEL_DISPLAY_NAMES["logreg"],
        "models": models_payload,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn_version,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_seconds": round(time.perf_counter() - started, 3),
        },
    }

    metrics_path = save_metrics_json(out_dir / "baseline_metrics.json", payload)
    if verbose:
        print(f"wrote {metrics_path}")
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m persian_ft.baseline",
        description="CPU TF-IDF + Logistic Regression / Linear SVM baseline for Persian sentiment.",
    )
    parser.add_argument("--data", default="data/sample_reviews.csv", help="CSV with text,label columns")
    parser.add_argument("--out-dir", default="results", help="Output directory")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY),
        choices=list(MODEL_REGISTRY),
        help="Which classifiers to fit (default: logreg svm)",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_baseline(
        args.data,
        args.out_dir,
        seed=args.seed,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        models=tuple(args.models),
        text_col=args.text_col,
        label_col=args.label_col,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
