"""LoRA / QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for Persian sentiment.

Executed end-to-end as a smoke test on a free Google Colab Tesla T4
(2026-12-25, ``transformers 5.24.1`` / ``peft 0.22.0``, 4-bit NF4, ``r=16``,
``alpha=32``) on the bundled 150-row synthetic fixture (105 train / 22 val /
23 test). Measured test accuracy 0.6957, macro-F1 0.6898 with 0 unparsed
outputs — see README.md for the full results table and split caveat. Use a
real labeled corpus for meaningful numbers.

It uses ``peft`` LoRA (with optional 4-bit QLoRA via ``bitsandbytes``) on
instruction-formatted Persian sentiment examples and evaluates the fine-tuned
adapter by generating a label word (مثبت / خنثی / منفی) for each test review.

Features
--------
- Instruction prompt: system + user message -> one Persian label word.
- Configurable LoRA: ``--r``, ``--lora-alpha``, ``--lora-dropout``,
  ``--target-modules``.
- Optional 4-bit QLoRA (``--use-4bit``) suitable for a free Colab T4 (16 GB).
- Loss is computed on the answer tokens only (prompt tokens are masked).
- Held-out evaluation with accuracy / macro-F1 / confusion matrix / error CSV.
- Optional adapter merge (``--merge-and-save``) and Hub push
  (``--push-to-hub --hub-model-id ...``).

Heavy imports (torch, transformers, peft, bitsandbytes) are deferred to call
time, so ``--help`` and importing this module work in a CPU-only environment.

Example (Colab T4, QLoRA)::

    python -m persian_ft.train_qwen_lora \\
        --data data/sample_reviews.csv \\
        --output-dir outputs/qwen-lora \\
        --use-4bit --r 16 --lora-alpha 32 \\
        --epochs 2 --batch-size 2 --gradient-accumulation-steps 8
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

from .baseline import load_dataset
from .evaluate import (
    compute_metrics,
    confusion_matrix_to_csv,
    export_error_analysis,
    save_metrics_json,
)
from .labels import (
    ID2LABEL,
    LABEL2ID,
    LABEL_TO_FA,
    LABELS,
    decode_label,
    encode_label,
    parse_label_from_generation,
)
from .normalize import normalize
from .train_parsbert import apply_training_args_compat, split_train_val_test

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SYSTEM_PROMPT = (
    "تو یک تحلیل‌گر احساسات فارسی هستی. متن کاربر را بخوان و فقط یکی از این "
    "سه برچسب را بنویس: منفی، خنثی، مثبت. هیچ توضیح دیگری اضافه نکن."
)
USER_TEMPLATE = "احساس این متن را مشخص کن:\n{text}"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persian_ft.train_qwen_lora",
        description=(
            "LoRA / QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for 3-class Persian "
            "sentiment analysis (instruction-formatted). A T4 16GB GPU is enough "
            "when --use-4bit is enabled."
        ),
    )
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Base model id or path (default: %(default)s)")
    p.add_argument("--data", default="data/sample_reviews.csv", help="CSV with text,label columns")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--output-dir", default="outputs/qwen-lora")

    p.add_argument("--max-seq-length", type=int, default=384)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--save-total-limit", type=int, default=2)

    # LoRA hyperparameters.
    p.add_argument("--r", type=int, default=16, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument(
        "--target-modules",
        nargs="+",
        default=list(DEFAULT_TARGET_MODULES),
        help="Projection modules to adapt (Qwen2 attention + MLP by default)",
    )

    # Quantization / precision.
    p.add_argument(
        "--use-4bit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load the base model in 4-bit NF4 (QLoRA; needs bitsandbytes + CUDA)",
    )
    p.add_argument(
        "--compute-dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Compute dtype for 4-bit / model loading (T4: float16)",
    )
    p.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Evaluation.
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--eval-max-samples", type=int, default=0, help="0 = evaluate on the full test split")
    p.add_argument("--skip-eval", action="store_true", help="Skip generation-based test evaluation")

    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-to", default="none")

    # Export.
    p.add_argument("--merge-and-save", action="store_true", help="Merge the LoRA adapter into a full model")
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hub-model-id", default=None)
    p.add_argument("--private", action="store_true")

    p.add_argument(
        "--normalize-input",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return p


# --------------------------------------------------------------------------- #
# Prompt construction (pure helpers, importable without torch)
# --------------------------------------------------------------------------- #
def build_prompt_text(text: str) -> str:
    """Fallback ChatML-style prompt used if a tokenizer has no chat template."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{USER_TEMPLATE.format(text=text)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def format_prompt(tokenizer, text: str) -> str:
    """Return the generation prompt (ends where the assistant answer starts)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(text=text)},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return build_prompt_text(text)


def build_training_text(tokenizer, text: str, label: str) -> tuple[str, str]:
    """Return ``(prompt, prompt + answer)`` for one training example.

    ``label`` is a canonical label (negative/neutral/positive); the answer is
    the corresponding Persian label word followed by EOS.
    """
    prompt = format_prompt(tokenizer, text)
    eos = tokenizer.eos_token or ""
    answer = LABEL_TO_FA[label] + eos
    return prompt, prompt + answer


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _resolve_dtype(torch, name: str):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def run_training(args) -> dict:
    """Run LoRA/QLoRA fine-tuning and return the summary payload."""
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "train_qwen_lora requires torch, transformers, peft, accelerate and "
            "(for --use-4bit) bitsandbytes. Install with: pip install -r requirements-gpu.txt"
        ) from exc

    if args.push_to_hub and not args.hub_model_id:
        raise ValueError("--push-to-hub requires --hub-model-id")
    if args.use_4bit and not torch.cuda.is_available():
        raise ValueError("--use-4bit requires a CUDA GPU + bitsandbytes")

    started = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cuda = torch.cuda.is_available()
    compute_dtype = _resolve_dtype(torch, args.compute_dtype)
    if compute_dtype == torch.bfloat16 and cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("--compute-dtype bfloat16 is not supported on this GPU (T4 supports float16)")

    # ---- Data ----
    raw_texts, label_strings = load_dataset(args.data, text_col=args.text_col, label_col=args.label_col)
    texts = [normalize(t) for t in raw_texts] if args.normalize_input else list(raw_texts)
    label_ids = np.asarray([encode_label(lbl) for lbl in label_strings], dtype=np.int64)

    counts = {lbl: int((label_ids == LABEL2ID[lbl]).sum()) for lbl in LABELS}
    if min(counts.values()) < 4:
        raise ValueError(
            f"Each class needs at least 4 examples for a stratified train/val/test split; got {counts}"
        )

    train_idx, val_idx, test_idx = split_train_val_test(
        texts, label_ids, seed=args.seed, val_size=args.val_size, test_size=args.test_size
    )
    train_rows = [(texts[i], decode_label(int(label_ids[i]))) for i in train_idx]
    val_rows = [(texts[i], decode_label(int(label_ids[i]))) for i in val_idx]
    test_rows = [(texts[i], decode_label(int(label_ids[i]))) for i in test_idx]

    # ---- Model + tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if args.use_4bit:
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_kwargs: dict = {"torch_dtype": compute_dtype}
    if cuda:
        model_kwargs["device_map"] = "auto"
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False
    if args.use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(args.target_modules),
        bias="none",
        inference_mode=False,
    )
    peft_model = get_peft_model(model, lora_config)
    trainable_params, total_params = peft_model.get_nb_trainable_parameters()

    # ---- Tokenized dataset with prompt masking ----
    max_len = args.max_seq_length
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _encode_example(text: str, label: str):
        prompt, full = build_training_text(tokenizer, text, label)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        # Mask the prompt tokens in the loss; if truncation cut into the
        # prompt, the example gets no answer tokens and is skipped for loss.
        labels = list(full_ids)
        n_mask = min(len(prompt_ids), len(full_ids))
        for j in range(n_mask):
            labels[j] = -100
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    class _InstructionDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.examples = [_encode_example(t, lbl) for t, lbl in rows]
            # Drop examples that ended up with zero supervised tokens.
            self.examples = [ex for ex in self.examples if any(x != -100 for x in ex["labels"])]
            if not self.examples:
                raise ValueError(
                    "No training examples left after truncation; increase --max-seq-length"
                )

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    train_ds = _InstructionDataset(train_rows)
    val_ds = _InstructionDataset(val_rows)

    def collate(batch):
        max_b = max(len(ex["input_ids"]) for ex in batch)
        input_ids, attention_mask, labels = [], [], []
        for ex in batch:
            pad = max_b - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [pad_id] * pad)
            attention_mask.append(ex["attention_mask"] + [0] * pad)
            labels.append(ex["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    use_fp16 = bool(cuda and compute_dtype == torch.float16)
    ta_kwargs = dict(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        fp16=use_fp16,
        report_to=args.report_to,
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    apply_training_args_compat(ta_kwargs, ta_params, warmup_ratio=args.warmup_ratio)

    trainer = Trainer(
        model=peft_model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
    )

    train_result = trainer.train()
    train_metrics = {k: float(v) for k, v in train_result.metrics.items() if isinstance(v, (int, float))}

    adapter_dir = output_dir / "final_adapter"
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # ---- Generation-based test evaluation ----
    eval_payload: dict | None = None
    if not args.skip_eval:
        rows = test_rows[: args.eval_max_samples] if args.eval_max_samples > 0 else test_rows
        predictions, raw_outputs, confidences = _generate_predictions(
            torch, peft_model, tokenizer, [t for t, _ in rows], args.max_new_tokens
        )
        y_true = [lbl for _, lbl in rows]
        eval_payload = _save_eval_artifacts(
            output_dir, rows, y_true, predictions, raw_outputs, confidences
        )

    # ---- Optional merge / push ----
    merged_dir = None
    if args.merge_and_save:
        merged_dir = output_dir / "merged_model"
        _merge_and_save(
            torch=torch,
            peft_model=peft_model,
            model_name=args.model_name,
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            use_4bit=args.use_4bit,
            compute_dtype=compute_dtype,
            AutoModelForCausalLM=AutoModelForCausalLM,
            PeftModel=PeftModel,
        )

    if args.push_to_hub:
        peft_model.push_to_hub(
            args.hub_model_id,
            private=args.private,
            commit_message="Upload Qwen2.5 LoRA adapter (Persian sentiment)",
        )
        tokenizer.push_to_hub(
            args.hub_model_id,
            private=args.private,
            commit_message="Upload tokenizer",
        )

    summary = {
        "kind": "qwen_lora_finetune",
        "note": (
            "Measured by this run only. Fill the resulting numbers into README.md "
            "and MODEL_CARD_TEMPLATE.md; do not report numbers from other runs."
        ),
        "model_name": args.model_name,
        "dataset": {
            "path": str(args.data),
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_rows),
            "class_counts": counts,
        },
        "lora": {
            "r": args.r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": list(args.target_modules),
            "use_4bit": bool(args.use_4bit),
            "compute_dtype": args.compute_dtype,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_percent": round(100.0 * trainable_params / max(total_params, 1), 4),
        },
        "hyperparameters": {
            "max_seq_length": args.max_seq_length,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "gradient_checkpointing": bool(args.gradient_checkpointing),
            "seed": args.seed,
        },
        "training": train_metrics,
        "test": eval_payload,
        "merged_model_dir": str(merged_dir) if merged_dir else None,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peft": __import__("peft").__version__,
            "cuda_available": bool(cuda),
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_runtime_seconds": round(time.perf_counter() - started, 2),
            "trainer_runtime_seconds": float(train_result.metrics.get("train_runtime", 0.0)),
        },
    }
    save_metrics_json(output_dir / "training_summary.json", summary)
    if eval_payload is not None:
        print(
            f"[qwen-lora] test accuracy={eval_payload['metrics']['accuracy']:.4f}  "
            f"macro_f1={eval_payload['metrics']['macro_f1']:.4f}  -> {output_dir}"
        )
    else:
        print(f"[qwen-lora] training finished (eval skipped) -> {output_dir}")
    return summary


def _generate_predictions(torch, model, tokenizer, texts: Sequence[str], max_new_tokens: int):
    """Greedy-decode a label word for each text. Returns (preds, raw, confs)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    predictions: list[str | None] = []
    raw_outputs: list[str] = []
    confidences: list[float | None] = []

    with torch.no_grad():
        for text in texts:
            prompt = format_prompt(tokenizer, text)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            raw_outputs.append(raw)
            predictions.append(parse_label_from_generation(raw))
            # Generation confidence is not available from greedy decoding; leave blank.
            confidences.append(None)

    if was_training:
        model.train()
    return predictions, raw_outputs, confidences


def _save_eval_artifacts(
    output_dir: Path,
    rows: Sequence[tuple[str, str]],
    y_true: Sequence[str],
    predictions: Sequence[str | None],
    raw_outputs: Sequence[str],
    confidences: Sequence[float | None],
) -> dict:
    """Write eval metrics, confusion matrix, predictions and error-analysis CSVs."""
    missing = sum(1 for p in predictions if p is None)
    y_pred = [p if p is not None else "__unparsed__" for p in predictions]

    metrics = compute_metrics(
        list(y_true), y_pred, labels=LABELS, allow_unknown_predictions=True
    )
    save_metrics_json(output_dir / "test_metrics.json", {"metrics": metrics})
    confusion_matrix_to_csv(
        np.asarray(metrics["confusion_matrix"]),
        LABELS,
        output_dir / "confusion_matrix_test.csv",
    )
    with (output_dir / "predictions_test.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["index", "text", "true_label", "predicted_label", "raw_output", "correct"]
        )
        for i, ((txt, true_lbl), pred, raw) in enumerate(zip(rows, predictions, raw_outputs)):
            writer.writerow(
                [i, txt, true_lbl, pred or "", raw.replace("\n", " "), str(pred == true_lbl).lower()]
            )
    export_error_analysis(
        output_dir / "error_analysis_test.csv",
        [t for t, _ in rows],
        y_true,
        y_pred,
        confidence=None,
        only_errors=True,
    )
    return {
        "metrics": metrics,
        "n_eval": len(rows),
        "n_unparsed_outputs": int(missing),
        "artifacts": {
            "metrics_json": "test_metrics.json",
            "confusion_matrix_csv": "confusion_matrix_test.csv",
            "predictions_csv": "predictions_test.csv",
            "error_analysis_csv": "error_analysis_test.csv",
        },
    }


def _merge_and_save(
    *,
    torch,
    peft_model,
    model_name: str,
    adapter_dir: Path,
    merged_dir: Path,
    use_4bit: bool,
    compute_dtype,
    AutoModelForCausalLM,
    PeftModel,
) -> None:
    """Merge LoRA weights into the base model and save a standalone checkpoint."""
    merged_dir.mkdir(parents=True, exist_ok=True)
    if use_4bit:
        # 4-bit weights cannot be merged in place; reload base in half precision.
        base = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=compute_dtype, device_map="cpu"
        )
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    else:
        merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    del merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
