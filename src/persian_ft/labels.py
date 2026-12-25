"""Canonical sentiment labels, encoding helpers and Persian label words.

The canonical label order is alphabetical — the same order scikit-learn and
Hugging Face produce by default — which keeps label IDs stable across the
baseline, ParsBERT and Qwen LoRA pipelines:

    0 -> negative  1 -> neutral  2 -> positive
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

LABELS: tuple[str, str, str] = ("negative", "neutral", "positive")
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

# Persian surface forms used by the instruction-tuned / generative (Qwen) path.
LABEL_TO_FA: dict[str, str] = {
    "negative": "منفی",
    "neutral": "خنثی",
    "positive": "مثبت",
}
FA_TO_LABEL: dict[str, str] = {v: k for k, v in LABEL_TO_FA.items()}

# Aliases accepted in CSV label columns (case-insensitive).
_LABEL_ALIASES: dict[str, str] = {
    "negative": "negative",
    "neg": "negative",
    "منفی": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "خنثی": "neutral",
    "بیطرف": "neutral",
    "positive": "positive",
    "pos": "positive",
    "مثبت": "positive",
}


def encode_label(label: str | int) -> int:
    """Encode one label (string or int ID) to an integer class ID.

    Raises
    ------
    ValueError
        If the label is unknown or the integer ID is out of range.
    """
    if isinstance(label, (int, np.integer)) and not isinstance(label, bool):
        idx = int(label)
        if idx not in ID2LABEL:
            raise ValueError(f"Unknown label id {idx}; valid ids: {sorted(ID2LABEL)}")
        return idx

    if isinstance(label, str):
        key = label.strip().lower()
        if key in _LABEL_ALIASES:
            return LABEL2ID[_LABEL_ALIASES[key]]
        # Persian words are not affected by lower(); check the raw strip too.
        raw = label.strip()
        if raw in FA_TO_LABEL:
            return LABEL2ID[FA_TO_LABEL[raw]]

    raise ValueError(
        f"Unknown label {label!r}; expected one of {LABELS} (or Persian "
        f"equivalents {tuple(LABEL_TO_FA.values())})"
    )


def encode_labels(labels: Iterable[str | int]) -> np.ndarray:
    """Encode a sequence of labels into an ``int64`` numpy array."""
    return np.asarray([encode_label(lbl) for lbl in labels], dtype=np.int64)


def decode_label(idx: int | np.integer) -> str:
    """Decode an integer class ID back to its canonical label string."""
    idx = int(idx)
    if idx not in ID2LABEL:
        raise ValueError(f"Unknown label id {idx}; valid ids: {sorted(ID2LABEL)}")
    return ID2LABEL[idx]


def decode_labels(ids: Sequence[int] | np.ndarray) -> list[str]:
    """Decode a sequence of integer class IDs to canonical label strings."""
    return [decode_label(i) for i in ids]


def parse_label_from_generation(text: str) -> str | None:
    """Extract a canonical label from a generative model's output text.

    Looks for Persian (مثبت / خنثی / منفی) and English (positive / neutral /
    negative) label words and returns the canonical label whose *first*
    occurrence in ``text`` comes earliest. Returns ``None`` when no label word
    is found. This is a simple first-match parser intended for short,
    constrained model answers (prompted to output a single label word), not a
    full natural-language parser.
    """
    if not text:
        return None

    candidates: list[tuple[int, str]] = []
    lowered = text.lower()

    for label, fa_word in LABEL_TO_FA.items():
        pos = text.find(fa_word)
        if pos != -1:
            candidates.append((pos, label))

    for label in LABELS:
        pos = lowered.find(label)
        if pos != -1:
            candidates.append((pos, label))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]
