from __future__ import annotations

import numpy as np
import pytest

from persian_ft.labels import (
    FA_TO_LABEL,
    ID2LABEL,
    LABEL2ID,
    LABEL_TO_FA,
    LABELS,
    decode_label,
    decode_labels,
    encode_label,
    encode_labels,
    parse_label_from_generation,
)


def test_label_order_and_mapping():
    assert LABELS == ("negative", "neutral", "positive")
    assert LABEL2ID == {"negative": 0, "neutral": 1, "positive": 2}
    assert ID2LABEL == {0: "negative", 1: "neutral", 2: "positive"}
    # IDs round-trip.
    for i, lbl in enumerate(LABELS):
        assert LABEL2ID[lbl] == i
        assert ID2LABEL[i] == lbl


def test_fa_label_bijection():
    assert set(LABEL_TO_FA) == set(LABELS)
    assert set(LABEL_TO_FA.values()) == {"منفی", "خنثی", "مثبت"}
    for canonical, fa in LABEL_TO_FA.items():
        assert FA_TO_LABEL[fa] == canonical
        assert len(set(LABEL_TO_FA.values())) == 3


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("positive", 2),
        ("POSITIVE", 2),
        ("  Neutral ", 1),
        ("neg", 0),
        ("pos", 2),
        ("مثبت", 2),
        ("منفی", 0),
        ("خنثی", 1),
        (0, 0),
        (1, 1),
        (2, 2),
        (np.int64(2), 2),
    ],
)
def test_encode_label_accepts_aliases(raw, expected):
    assert encode_label(raw) == expected


@pytest.mark.parametrize("bad", ["maybe", "", "neutral-ish", 3, -1, 99, 1.5, True, None])
def test_encode_label_rejects_unknown(bad):
    with pytest.raises(ValueError):
        encode_label(bad)


def test_encode_labels_returns_int64_array():
    arr = encode_labels(["positive", "negative", "neutral", "pos", "منفی"])
    assert arr.dtype == np.int64
    assert arr.tolist() == [2, 0, 1, 2, 0]


def test_encode_labels_reports_bad_value():
    with pytest.raises(ValueError):
        encode_labels(["positive", "wrong"])
    assert encode_labels([]).tolist() == []


def test_decode_label_and_labels():
    assert decode_label(0) == "negative"
    assert decode_label(np.int64(2)) == "positive"
    assert decode_labels([2, 0, 1]) == ["positive", "negative", "neutral"]
    with pytest.raises(ValueError):
        decode_label(5)
    with pytest.raises(ValueError):
        decode_labels([0, 3])


def test_encode_decode_roundtrip():
    labels = ["positive", "neutral", "negative", "positive", "neutral"]
    assert decode_labels(encode_labels(labels)) == labels


class TestParseLabelFromGeneration:
    def test_persian_words(self):
        assert parse_label_from_generation("مثبت") == "positive"
        assert parse_label_from_generation("منفی") == "negative"
        assert parse_label_from_generation("خنثی") == "neutral"

    def test_english_words_case_insensitive(self):
        assert parse_label_from_generation("Positive.") == "positive"
        assert parse_label_from_generation("  NEGATIVE ") == "negative"
        assert parse_label_from_generation("neutral") == "neutral"

    def test_earliest_occurrence_wins(self):
        assert parse_label_from_generation("این متن منفی است نه مثبت") == "negative"
        assert parse_label_from_generation("مثبت، نه منفی") == "positive"

    def test_no_label_returns_none(self):
        assert parse_label_from_generation("نمی‌دانم") is None
        assert parse_label_from_generation("") is None
        assert parse_label_from_generation("   ") is None
