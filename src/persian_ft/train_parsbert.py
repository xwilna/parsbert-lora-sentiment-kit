"""Fine-tune ParsBERT (``HooshvareLab/bert-fa-base-uncased``) for Persian sentiment.

Executed end-to-end as a smoke test on a free Google Colab Tesla T4
(2026-12-25, ``transformers 5.24.1`` / ``peft 0.22.0``) on the bundled
150-row synthetic fixture (105 train / 22 val / 23 test). Measured test
accuracy 0.6522, macro-F1 0.6179 — see README.md for the full results table
and split caveat. Use a real labeled corpus for meaningful numbers.

Features
--------
- CLI arguments for data, model name, epochs, learning rate, batch size, etc.
- Mixed-precision training (``fp16`` on T4; auto-disabled on CPU).
- Early stopping on validation macro-F1.
- Optional partial fine-tuning (freeze embeddings / all-but-last-N encoder
  layers) via ``--unfrozen-layers`` and ``--freeze-embeddings``.
- Evaluation on a held-out fold: test metrics JSON, confusion matrix CSV,
  predictions CSV, error-analysis CSV.
- Optional push to Hugging Face Hub (``--push-to-hub --hub-model-id ...``).

Heavy imports (torch, transformers, sklearn) are deferred to call time, so
``--help`` and importing this module work in a CPU-only environment.

Example (Colab T4)::

    python -m persian_ft.train_parsbert \\
        --data data/sample_reviews.csv \\
        --output-dir outputs/parsbert \\
        --fp16 --epochs 4 --batch-size 16
"""

from __future__ import annotations

import argparse
import csv
import inspect
import random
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
from .labels import ID2LABEL, LABEL2ID, LABELS, decode_label, encode_label
from .baseline import load_dataset
from .normalize import normalize

DEFAULT_MODEL_NAME = "HooshvareLab/bert-fa-base-uncased"


def apply_training_args_compat(
    ta_kwargs: dict,
    ta_params,
    *,
    warmup_ratio: float,
    eval_strategy: str = "epoch",
) -> None:
    """Fill version-dependent ``TrainingArguments`` kwargs in place.

    * ``transformers < 4.41`` used ``evaluation_strategy``; newer versions use
      ``eval_strategy``.
    * ``transformers 5.24+`` removed ``warmup_ratio`` from ``TrainingArguments``.
      Its ``warmup_steps`` parameter accepts a float in ``[0, 1)`` interpreted
      as a ratio of total optimizer steps, so passing the ratio there keeps the
      same meaning as the old ``warmup_ratio``.
    """
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = eval_strategy
    else:  # transformers < 4.41
        ta_kwargs["evaluation_strategy"] = eval_strategy
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in ta_params:  # transformers 5.x
        ta_kwargs["warmup_steps"] = warmup_ratio


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persian_ft.train_parsbert",
        description=(
            "Fine-tune ParsBERT (HooshvareLab/bert-fa-base-uncased) for 3-class "
            "Persian sentiment analysis. GPU recommended (T4 16GB is enough for "
            "the default settings)."
        ),
    )
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Base model id or path (default: %(default)s)")
    p.add_argument("--data", default="data/sample_reviews.csv", help="CSV with text,label columns")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--output-dir", default="outputs/parsbert")

    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--epochs", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--logging-steps", type=int, default=25)

    # Mixed precision: None = auto (fp16 when CUDA is available, else off).
    p.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use fp16 mixed precision. Default: auto (on when CUDA is available).",
    )
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use bf16 (Ampere+ GPUs only; not supported on T4).",
    )

    p.add_argument("--early-stopping-patience", type=int, default=2)
    p.add_argument("--early-stopping-threshold", type=float, default=0.001)
    p.add_argument(
        "--metric-for-best-model",
        default="macro_f1",
        choices=["macro_f1", "accuracy", "weighted_f1"],
    )

    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--report-to", default="none", help="Trainer report_to value (default: none)")

    # Partial fine-tuning controls.
    p.add_argument(
        "--unfrozen-layers",
        type=int,
        default=0,
        help="0 = full fine-tune (default). N>0 = freeze the encoder except the last N layers.",
    )
    p.add_argument(
        "--freeze-embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the embedding layer (useful for partial fine-tuning on small data).",
    )

    # Hugging Face Hub.
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hub-model-id", default=None, help="e.g. your-name/parsbert-fa-sentiment")
    p.add_argument("--private", action="store_true", help="Create a private Hub repo when pushing")

    p.add_argument(
        "--normalize-input",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply persian_ft.normalize to input text before tokenization (default: on).",
    )
    return p


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def configure_partial_finetune(model, unfrozen_layers: int = 0, freeze_embeddings: bool = False):
    """Freeze parts of a ``*ForSequenceClassification`` BERT model.

    - ``unfrozen_layers == 0``: full fine-tune (no encoder freezing).
    - ``unfrozen_layers == N > 0``: freeze embeddings, pooler is kept trainable,
      and only the last N encoder layers + classifier are trained.
    - ``freeze_embeddings=True``: always freeze embeddings.

    Returns ``(trainable_params, total_params)``.
    """
    if unfrozen_layers < 0:
        raise ValueError("unfrozen_layers must be >= 0")

    bert = getattr(model, "bert", None)
    if bert is None:
        raise ValueError(
            "Expected a BERT-style model with a `.bert` attribute "
            f"(got {type(model).__name__})"
        )
    layers = bert.encoder.layer

    if unfrozen_layers > 0:
        for param in bert.parameters():
            param.requires_grad = False
        n_unfreeze = min(unfrozen_layers, len(layers))
        for layer in layers[-n_unfreeze:]:
            for param in layer.parameters():
                param.requires_grad = True
        pooler = getattr(bert, "pooler", None)
        if pooler is not None:
            for param in pooler.parameters():
                param.requires_grad = True

    if freeze_embeddings:
        for param in bert.embeddings.parameters():
            param.requires_grad = False

    classifier = getattr(model, "classifier", None)
    if classifier is not None:
        for param in classifier.parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def split_train_val_test(
    texts: Sequence[str],
    label_ids: Sequence[int],
    *,
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
):
    """Stratified 3-way split. Returns index lists ``(train, val, test)``."""
    from sklearn.model_selection import train_test_split

    if not (0 < val_size < 1) or not (0 < test_size < 1) or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be in (0, 1) and sum to < 1")

    idx = np.arange(len(texts))
    y = np.asarray(label_ids)
    train_idx, temp_idx = train_test_split(
        idx, test_size=val_size + test_size, random_state=seed, stratify=y
    )
    rel_val = val_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=1 - rel_val, random_state=seed, stratify=y[temp_idx]
    )
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _load_and_split(
    args,
    *,
    seed: int,
    val_size: float,
    test_size: float,
):
    """Load CSV, normalize text, encode labels and return three lists of rows."""
    raw_texts, label_strings = load_dataset(args.data, text_col=args.text_col, label_col=args.label_col)
    texts = (
        [normalize(t) for t in raw_texts]
        if getattr(args, "normalize_input", True)
        else list(raw_texts)
    )
    label_ids = np.asarray([encode_label(lbl) for lbl in label_strings], dtype=np.int64)

    counts = {lbl: int((label_ids == LABEL2ID[lbl]).sum()) for lbl in LABELS}
    if min(counts.values()) < 4:
        raise ValueError(
            f"Each class needs at least 4 examples for a stratified train/val/test split; got {counts}"
        )

    train_idx, val_idx, test_idx = split_train_val_test(
        texts, label_ids, seed=seed, val_size=val_size, test_size=test_size
    )

    def _subset(indices):
        return (
            [texts[i] for i in indices],
            [int(label_ids[i]) for i in indices],
        )

    return _subset(train_idx), _subset(val_idx), _subset(test_idx), counts


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def run_training(args) -> dict:
    """Run ParsBERT fine-tuning and return the summary payload."""
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "train_parsbert requires torch + transformers. Install with: "
            "pip install -r requirements-gpu.txt"
        ) from exc

    if args.push_to_hub and not args.hub_model_id:
        raise ValueError("--push-to-hub requires --hub-model-id")

    started = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cuda = torch.cuda.is_available()
    use_fp16 = (cuda if args.fp16 is None else bool(args.fp16))
    if use_fp16 and not cuda:
        raise ValueError("--fp16 was requested but CUDA is not available (use --no-fp16 on CPU)")
    use_bf16 = bool(args.bf16)
    if use_bf16 and not (cuda and torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA device with bf16 support (e.g. Ampere+)")

    (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels), counts = (
        _load_and_split(args, seed=args.seed, val_size=args.val_size, test_size=args.test_size)
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )

    trainable, total = configure_partial_finetune(
        model,
        unfrozen_layers=args.unfrozen_layers,
        freeze_embeddings=args.freeze_embeddings,
    )

    class _EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(list(texts), truncation=True, max_length=args.max_length)
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = self.labels[idx]
            return item

    train_ds = _EncodedDataset(train_texts, train_labels)
    val_ds = _EncodedDataset(val_texts, val_labels)
    test_ds = _EncodedDataset(test_texts, test_labels)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_trainer_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = np.argmax(logits, axis=-1)
        y_true = [ID2LABEL[int(i)] for i in labels]
        y_pred = [ID2LABEL[int(i)] for i in preds]
        m = compute_metrics(y_true, y_pred, labels=LABELS)
        return {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "weighted_f1": m["weighted_f1"],
        }

    metric_name = f"eval_{args.metric_for_best_model}"
    ta_kwargs = dict(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
        greater_is_better=True,
        fp16=use_fp16,
        bf16=use_bf16,
        report_to=args.report_to,
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
    )
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    apply_training_args_compat(ta_kwargs, ta_params, warmup_ratio=args.warmup_ratio)
    training_args = TrainingArguments(**ta_kwargs)

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    tokenizer_kw = {"processing_class": tokenizer} if "processing_class" in trainer_sig else {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_trainer_metrics,
        callbacks=callbacks,
        **tokenizer_kw,
    )

    train_result = trainer.train()
    train_metrics = {k: float(v) for k, v in train_result.metrics.items() if isinstance(v, (int, float))}

    # ---- Test evaluation ----
    pred_output = trainer.predict(test_ds)
    logits = pred_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    probs = _softmax(np.asarray(logits))
    pred_ids = probs.argmax(axis=-1)
    y_true = [decode_label(int(i)) for i in pred_output.label_ids]
    y_pred = [decode_label(int(i)) for i in pred_ids]
    confidence = [float(c) for c in probs[np.arange(len(pred_ids)), pred_ids]]

    test_metrics = compute_metrics(y_true, y_pred, labels=LABELS)
    save_metrics_json(output_dir / "test_metrics.json", {"metrics": test_metrics})
    confusion_matrix_to_csv(
        np.asarray(test_metrics["confusion_matrix"]),
        LABELS,
        output_dir / "confusion_matrix_test.csv",
    )
    with (output_dir / "predictions_test.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "text", "true_label", "predicted_label", "confidence", "correct"])
        for i, (txt, t, p) in enumerate(zip(test_texts, y_true, y_pred)):
            writer.writerow([i, txt, t, p, f"{confidence[i]:.4f}", str(t == p).lower()])
    export_error_analysis(
        output_dir / "error_analysis_test.csv",
        test_texts,
        y_true,
        y_pred,
        confidence=confidence,
        only_errors=True,
    )

    # ---- Save final model + tokenizer ----
    final_dir = output_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if args.push_to_hub:
        model.push_to_hub(
            args.hub_model_id,
            private=args.private,
            commit_message="Upload ParsBERT sentiment model",
        )
        tokenizer.push_to_hub(
            args.hub_model_id,
            private=args.private,
            commit_message="Upload ParsBERT tokenizer",
        )

    summary = {
        "kind": "parsbert_finetune",
        "note": (
            "Measured by this run only. Fill the resulting numbers into README.md "
            "and MODEL_CARD_TEMPLATE.md; do not report numbers from other runs."
        ),
        "model_name": args.model_name,
        "dataset": {
            "path": str(args.data),
            "n_train": len(train_texts),
            "n_val": len(val_texts),
            "n_test": len(test_texts),
            "class_counts": counts,
        },
        "hyperparameters": {
            "max_length": args.max_length,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "fp16": use_fp16,
            "bf16": use_bf16,
            "early_stopping_patience": args.early_stopping_patience,
            "metric_for_best_model": metric_name,
            "unfrozen_layers": args.unfrozen_layers,
            "freeze_embeddings": args.freeze_embeddings,
            "seed": args.seed,
        },
        "parameters": {"trainable": int(trainable), "total": int(total)},
        "training": train_metrics,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "test": test_metrics,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_available": bool(cuda),
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_runtime_seconds": round(time.perf_counter() - started, 2),
            "trainer_runtime_seconds": float(train_result.metrics.get("train_runtime", 0.0)),
        },
    }
    save_metrics_json(output_dir / "training_summary.json", summary)
    print(
        f"[parsbert] test accuracy={test_metrics['accuracy']:.4f}  "
        f"macro_f1={test_metrics['macro_f1']:.4f}  -> {output_dir}"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_training(args)
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
