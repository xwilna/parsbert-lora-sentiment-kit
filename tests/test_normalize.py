from __future__ import annotations

import pytest

from persian_ft.normalize import (
    normalize,
    normalize_batch,
    normalize_digits,
    normalize_zwnj,
    strip_diacritics,
    unify_characters,
)

ZWNJ = "\u200C"


class TestCharacterUnification:
    def test_arabic_yeh_and_kaf_become_persian(self):
        assert unify_characters("كتاب علي") == "کتاب علی"
        assert unify_characters("مدرسة") == "مدرسه"
        assert unify_characters("موسى") == "موسی"

    def test_persian_letters_unchanged(self):
        text = "سلام دنیای قشنگ"
        assert unify_characters(text) == text

    def test_hamza_forms_preserved(self):
        # Persian words such as مؤدب / مسئله keep their hamza letters.
        assert unify_characters("مؤدب و مسئله") == "مؤدب و مسئله"

    def test_normalize_applies_unification(self):
        assert normalize("اين كتاب خيلي خوبه") == "این کتاب خیلی خوبه"


class TestDigits:
    def test_persian_digits_to_ascii(self):
        assert normalize_digits("۱۲۳۴۵۶۷۸۹۰", "ascii") == "1234567890"

    def test_arabic_indic_digits_to_ascii(self):
        assert normalize_digits("١٢٣٤٥٦٧٨٩٠", "ascii") == "1234567890"

    def test_mixed_digits_to_ascii(self):
        assert normalize_digits("سال ۱۴۰۳ و ٢٠٢٤", "ascii") == "سال 1403 و 2024"

    def test_digits_to_persian(self):
        assert normalize_digits("2024 and ٢٠٢٤", "persian") == "۲۰۲۴ and ۲۰۲۴"

    def test_digits_keep(self):
        assert normalize_digits("۱۲٣ 123", "keep") == "۱۲٣ 123"

    def test_normalize_default_digit_strategy_is_ascii(self):
        assert normalize("قیمت ۲۵۰۰۰ تومان") == "قیمت 25000 تومان"

    def test_invalid_digit_strategy(self):
        with pytest.raises(ValueError):
            normalize_digits("1", "roman")


class TestDiacritics:
    def test_harakat_and_tatweel_removed(self):
        assert strip_diacritics("کَتابٌ ســـلام") == "کتاب سلام"

    def test_normalize_removes_diacritics_and_unifies_arabic_kaf(self):
        assert normalize("كَتابٌ ســـلام") == "کتاب سلام"

    def test_superscript_alef_removed(self):
        assert strip_diacritics("هٰذا") == "هذا"

    def test_normalize_removes_diacritics_by_default(self):
        assert normalize("كِتَابُ‌ها") == "کتاب‌ها"

    def test_keep_diacritics_when_disabled(self):
        out = normalize("كَتاب", remove_diacritics=False)
        assert "َ" in out and out.startswith("ک")


class TestZwnj:
    def test_keep_collapses_repeated_zwnj(self):
        assert normalize_zwnj(f"می{ZWNJ}{ZWNJ}شوم", "keep") == f"می{ZWNJ}شوم"

    def test_keep_trims_boundary_zwnj(self):
        assert normalize_zwnj(f"{ZWNJ}سلام{ZWNJ} دنیا {ZWNJ}خوب", "keep") == "سلام دنیا خوب"

    def test_space_strategy(self):
        assert normalize_zwnj(f"می{ZWNJ}شوم", "space") == "می شوم"

    def test_remove_strategy(self):
        assert normalize_zwnj(f"می{ZWNJ}شوم", "remove") == "میشوم"

    def test_invalid_strategy(self):
        with pytest.raises(ValueError):
            normalize_zwnj("x", "weird")  # type: ignore[arg-type]

    def test_normalize_keep_default(self):
        assert normalize(f"می{ZWNJ}روم") == f"می{ZWNJ}روم"


class TestWhitespaceAndInvisibles:
    def test_collapse_whitespace(self):
        assert normalize("سلام   دنیا\n\tخوب  ") == "سلام دنیا خوب"

    def test_nbsp_becomes_space(self):
        assert normalize("سلام\u00A0دنیا") == "سلام دنیا"

    def test_invisible_marks_removed(self):
        text = "س\u200Bلام\uFEFF دنیا\u200F \u202Bخوب\u202C"
        assert normalize(text) == "سلام دنیا خوب"

    def test_zwj_removed(self):
        assert normalize("می\u200Dشوم") == "میشوم"


class TestMisc:
    def test_none_becomes_empty(self):
        assert normalize(None) == ""

    def test_empty_string(self):
        assert normalize("") == ""

    def test_non_string_raises(self):
        with pytest.raises(TypeError):
            normalize(123)  # type: ignore[arg-type]

    def test_emoji_preserved(self):
        assert normalize("عالی بود 👍🔥") == "عالی بود 👍🔥"

    def test_nfkc_compatibility_letters(self):
        # Arabic ligature LAM-ALEF presentation form -> decomposed letters.
        assert normalize("ﻻ") == "لا"

    def test_idempotent_across_strategies(self):
        samples = [
            "كِتابُ‌های خوب ۱۲۳ 👍",
            f"می{ZWNJ}{ZWNJ}روم به   دانشگاه ٢٠٢٤",
            "ســـلام\u00A0دنیا\uFEFF",
            "مؤدب و مسئله",
        ]
        for text in samples:
            for zwnj in ("keep", "space", "remove"):
                for digits in ("ascii", "persian", "keep"):
                    once = normalize(text, zwnj_strategy=zwnj, digit_strategy=digits)
                    twice = normalize(once, zwnj_strategy=zwnj, digit_strategy=digits)
                    assert once == twice

    def test_normalize_batch(self):
        result = normalize_batch(["كتاب ۱۲", None, "علي"])
        assert result == ["کتاب 12", "", "علی"]

    def test_full_sample(self):
        raw = "  اين كتابِ خيلي خوب ۱۲۳ بود👍  "
        out = normalize(raw)
        assert out == "این کتاب خیلی خوب 123 بود👍"
