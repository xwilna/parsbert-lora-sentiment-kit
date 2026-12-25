"""persian_ft — a small, honest Persian sentiment fine-tuning toolkit.

Public helpers
--------------
- ``persian_ft.normalize``: Persian text normalization (Arabic Yeh/Kaf, ZWNJ,
  diacritics, Persian/Arabic digits).
- ``persian_ft.labels``: canonical labels, label encoding/decoding and
  Persian label words.
- ``persian_ft.evaluate``: dependency-light metrics, confusion matrix and
  error-analysis export.
- ``persian_ft.baseline``: CPU TF-IDF + Logistic Regression / Linear SVM
  baseline (actually runnable on any laptop CPU).
- ``persian_ft.train_parsbert`` / ``persian_ft.train_qwen_lora``: GPU-ready
  fine-tuning entry points (heavy imports are lazy; see requirements-gpu.txt).
"""

from .normalize import normalize, normalize_batch
from .labels import (
    LABELS,
    LABEL2ID,
    ID2LABEL,
    LABEL_TO_FA,
    FA_TO_LABEL,
    encode_label,
    encode_labels,
    decode_label,
    decode_labels,
    parse_label_from_generation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "normalize",
    "normalize_batch",
    "LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "LABEL_TO_FA",
    "FA_TO_LABEL",
    "encode_label",
    "encode_labels",
    "decode_label",
    "decode_labels",
    "parse_label_from_generation",
]
