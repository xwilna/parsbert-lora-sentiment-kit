"""Persian text normalization.

The function :func:`normalize` applies a small, deterministic and idempotent
set of rules commonly needed before Persian NLP preprocessing:

1. Unicode NFKC normalization (optional, on by default).
2. Character unification: Arabic Yeh (ي), Alef Maksura (ى) → Farsi Yeh (ی),
   Arabic Kaf (ك) → Keheh (ک), Teh Marbuta (ة) → Heh (ه).
3. Digit conversion: Persian (۰-۹) and Arabic-Indic (٠-٩) digits →
   ASCII digits by default (or to Persian digits on request).
4. Diacritic (harakat), superscript Alef, Qur'anic marks and tatweel/kashida
   removal (optional, on by default).
5. ZWNJ (U+200C) handling: ``keep`` (default), ``space`` or ``remove``.
   Zero-width joiners/spaces, BOM and bidi control marks are always removed.
6. Whitespace collapsing (optional, on by default).

The module has no third-party dependencies and is safe to import anywhere.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Literal

ZwnjStrategy = Literal["keep", "space", "remove"]
DigitStrategy = Literal["ascii", "persian", "keep"]

ZWNJ = "\u200C"
ZWJ = "\u200D"
ZERO_WIDTH_SPACE = "\u200B"
BOM = "\uFEFF"
TATWEEL = "\u0640"

# Arabic letter forms that should be unified with their Persian counterparts.
CHAR_UNIFICATION = {
    "\u064A": "\u06CC",  # ARABIC LETTER YEH -> FARSI YEH
    "\u0649": "\u06CC",  # ARABIC LETTER ALEF MAKSURA -> FARSI YEH
    "\u0643": "\u06A9",  # ARABIC LETTER KAF -> KEHEH
    "\u0629": "\u0647",  # ARABIC LETTER TEH MARBUTA -> HEH
    "\u06C0": "\u0647",  # HEH WITH YEH ABOVE -> HEH
}

# Invisible formatting characters that carry no linguistic content.
INVISIBLE_CHARS = (
    ZERO_WIDTH_SPACE,
    ZWJ,
    BOM,
    "\u200E",  # LEFT-TO-RIGHT MARK
    "\u200F",  # RIGHT-TO-LEFT MARK
    "\u202A", "\u202B", "\u202C", "\u202D", "\u202E",  # bidi embedding/override
    "\u2066", "\u2067", "\u2068", "\u2069",  # bidi isolates
)

# Ranges considered diacritics / vocalization marks.
_DIACRITIC_RANGES = (
    (0x064B, 0x065F),  # Arabic harakat
    (0x0670, 0x0670),  # Superscript (dagger) Alef
    (0x06D6, 0x06ED),  # Qur'anic annotation marks
    (0x0610, 0x061A),  # Arabic signs (Fathatan etc. extended)
    (0x08D3, 0x08FF),  # Arabic extended-A combining marks
)

_PERSIAN_DIGITS = "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9"
_ARABIC_DIGITS = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
_ASCII_DIGITS = "0123456789"

_ASCII_TO_PERSIAN_DIGITS = str.maketrans(_ASCII_DIGITS, _PERSIAN_DIGITS)
_PERSIAN_TO_ASCII_DIGITS = str.maketrans(_PERSIAN_DIGITS, _ASCII_DIGITS)
_ARABIC_TO_ASCII_DIGITS = str.maketrans(_ARABIC_DIGITS, _ASCII_DIGITS)
# Any digit script (ASCII, Persian, Arabic-Indic) -> Persian digits.
_ANY_TO_PERSIAN_DIGITS = str.maketrans(
    _ASCII_DIGITS + _ARABIC_DIGITS, _PERSIAN_DIGITS + _PERSIAN_DIGITS
)

_UNICODE_CHAR_MAP = str.maketrans({**CHAR_UNIFICATION})

_MULTI_ZWNJ_RE = re.compile(ZWNJ + "+")
# ZWNJ touching a whitespace / string boundary is almost always noise.
_ZWNJ_EDGE_RE = re.compile(rf"(^|\s){ZWNJ}+|{ZWNJ}+(\s|$)")
_WHITESPACE_RE = re.compile(r"\s+")

VALID_ZWNJ_STRATEGIES = ("keep", "space", "remove")
VALID_DIGIT_STRATEGIES = ("ascii", "persian", "keep")


def _check_choice(name: str, value: str, valid: tuple[str, ...]) -> None:
    if value not in valid:
        raise ValueError(f"{name} must be one of {valid}, got {value!r}")


def unify_characters(text: str) -> str:
    """Unify Arabic Yeh/Kaf and related letter forms to Persian forms."""
    return text.translate(_UNICODE_CHAR_MAP)


def normalize_digits(text: str, target: DigitStrategy = "ascii") -> str:
    """Convert digits between Persian (۰-۹), Arabic-Indic (٠-٩) and ASCII.

    Parameters
    ----------
    target:
        ``"ascii"`` (default) → every digit becomes ``0-9``.
        ``"persian"`` → every digit becomes ``۰-۹``.
        ``"keep"`` → digits are left untouched.
    """
    _check_choice("target", target, VALID_DIGIT_STRATEGIES)
    if target == "keep":
        return text
    if target == "ascii":
        return text.translate(_PERSIAN_TO_ASCII_DIGITS).translate(_ARABIC_TO_ASCII_DIGITS)
    return text.translate(_ANY_TO_PERSIAN_DIGITS)


def strip_diacritics(text: str) -> str:
    """Remove Arabic/Persian diacritics (harakat), superscript Alef and tatweel."""
    out = []
    for ch in text:
        code = ord(ch)
        if ch == TATWEEL:
            continue
        if any(lo <= code <= hi for lo, hi in _DIACRITIC_RANGES):
            continue
        out.append(ch)
    return "".join(out)


def normalize_zwnj(text: str, strategy: ZwnjStrategy = "keep") -> str:
    """Handle ZWNJ (U+200C).

    ``keep``   collapse repeats and trim ZWNJ at token boundaries (default).
    ``space``  replace ZWNJ with a normal space.
    ``remove`` delete ZWNJ entirely (joins the two halves, e.g. ``میشود``).
    """
    _check_choice("strategy", strategy, VALID_ZWNJ_STRATEGIES)
    text = _MULTI_ZWNJ_RE.sub(ZWNJ, text)
    if strategy == "space":
        text = text.replace(ZWNJ, " ")
    elif strategy == "remove":
        text = text.replace(ZWNJ, "")
    else:
        # Trim ZWNJ next to whitespace or at the edges; iterate until stable.
        prev = None
        while prev != text:
            prev = text
            text = _ZWNJ_EDGE_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
    return text


def normalize(
    text: str | None,
    *,
    digit_strategy: DigitStrategy = "ascii",
    zwnj_strategy: ZwnjStrategy = "keep",
    remove_diacritics: bool = True,
    collapse_whitespace: bool = True,
    apply_nfkc: bool = True,
) -> str:
    """Normalize a single Persian text string.

    ``None`` is treated as an empty string so that missing CSV cells do not
    crash a training pipeline.

    The function is idempotent: ``normalize(normalize(x)) == normalize(x)``.
    """
    _check_choice("digit_strategy", digit_strategy, VALID_DIGIT_STRATEGIES)
    _check_choice("zwnj_strategy", zwnj_strategy, VALID_ZWNJ_STRATEGIES)

    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"text must be str or None, got {type(text).__name__}")

    out = text
    if apply_nfkc:
        out = unicodedata.normalize("NFKC", out)

    out = unify_characters(out)

    # Remove invisible formatting characters (including stray ZWJ/BOM).
    for ch in INVISIBLE_CHARS:
        if ch in out:
            out = out.replace(ch, "")

    if remove_diacritics:
        out = strip_diacritics(out)

    out = normalize_zwnj(out, zwnj_strategy)
    out = normalize_digits(out, digit_strategy)

    if collapse_whitespace:
        # Also normalize non-breaking spaces and other unicode spaces.
        out = out.replace("\u00A0", " ").replace("\u202F", " ").replace("\u2009", " ")
        out = _WHITESPACE_RE.sub(" ", out).strip()

    return out


def normalize_batch(texts: Iterable[str | None], **kwargs) -> list[str]:
    """Normalize an iterable of texts with the same options as :func:`normalize`."""
    return [normalize(t, **kwargs) for t in texts]
