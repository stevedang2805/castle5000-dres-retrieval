"""ATLAS + đọc đề nhiều sự kiện. Các ca ATLAS lấy từ test của AIC26
(tests/unit/retrieval/test_trake_align.py — tái hiện self-check của lab gốc) để giữ đúng hành vi đã đo."""
import numpy as np
import pytest

from src.chain import (DEFAULT_GAP, atlas_align, parse_events, split_leading_gap_phrase,
                       translate_gap_phrase)

TS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def _self_check():
    s0 = np.full((3, 6), 0.01)
    s0[0, 1], s0[1, 3], s0[2, 5] = 0.8, 0.7, 0.6      # thứ tự đúng, tổng 2.1
    s1 = np.full((3, 6), 0.01)
    s1[0, 3], s1[1, 1], s1[2, 5] = 0.95, 0.9, 0.9     # đỉnh E2 đứng TRƯỚC đỉnh E1
    s2 = np.full((3, 6), 0.01)
    s2[0, 0], s2[1, 4], s2[2, 5] = 0.85, 0.85, 0.75   # thứ tự đúng, tổng 2.45, khoảng đầu 8s
    return s0, s1, s2


def test_atlas_order_only_reproduces_lab_reference():
    s0, s1, s2 = _self_check()
    r0, r1, r2 = (atlas_align(s, TS) for s in (s0, s1, s2))
    assert r0[0][0] == (1, 3, 5) and r0[0][1] == pytest.approx(2.1)
    assert r2[0][0] == (0, 4, 5) and r2[0][1] == pytest.approx(2.45)
    assert r2[0][1] > r0[0][1] > r1[0][1]


def test_atlas_tight_max_gap_penalizes_long_gap():
    s0, _, s2 = _self_check()
    gaps = [(0.0, 4.0), (0.0, 4.0)]
    r0 = atlas_align(s0, TS, gaps, alpha=0.05, beta=0.05)
    r2 = atlas_align(s2, TS, gaps, alpha=0.05, beta=0.05)
    assert r0[0][0] == (1, 3, 5) and r0[0][1] == pytest.approx(2.1)
    assert r0[0][1] > r2[0][1]


def test_atlas_min_gap_penalizes_short_gap():
    s0, _, s2 = _self_check()
    gaps = [(5.0, 20.0), (0.0, 20.0)]
    r0 = atlas_align(s0, TS, gaps, alpha=0.05, beta=0.05)
    r2 = atlas_align(s2, TS, gaps, alpha=0.05, beta=0.05)
    assert r2[0][1] == pytest.approx(2.45)
    assert r2[0][1] > r0[0][1]


def test_atlas_prefers_gap_compliant_frame_over_higher_raw_score():
    scores = np.array([[0.5, 0.01, 0.01, 0.01], [0.01, 0.5, 0.01, 0.9]])
    r = atlas_align(scores, (0.0, 1.0, 2.0, 10.0), [(0.0, 2.0)], alpha=1.0, beta=1.0)
    assert r[0][0] == (0, 1) and r[0][1] == pytest.approx(1.0)


def test_atlas_empty_when_too_few_frames():
    assert atlas_align(np.full((3, 2), 0.9), (0.0, 1.0)) == []


def test_atlas_never_puts_two_events_on_same_or_earlier_frame():
    scores = np.array([[0.1, 0.9, 0.1], [0.1, 0.9, 0.1]])  # cả 2 sự kiện thích frame 1
    for cols, _ in atlas_align(scores, (0.0, 1.0, 2.0), top_n=10):
        assert cols[0] < cols[1]


def test_atlas_multiple_distinct_ranked_chains_and_top_n_cap():
    scores = np.array([[0.9, 0.6, 0.1, 0.1, 0.1], [0.1, 0.1, 0.8, 0.7, 0.5]])
    r = atlas_align(scores, (0.0, 1.0, 2.0, 3.0, 4.0), [(0.0, 300.0)], top_n=3)
    assert 1 < len(r) <= 3
    assert [s for _, s in r] == sorted((s for _, s in r), reverse=True)
    assert len({c for c, _ in r}) == len(r)
    assert len(atlas_align(scores, (0.0, 1.0, 2.0, 3.0, 4.0), top_n=1)) == 1


def test_atlas_deterministic():
    _, _, s2 = _self_check()
    assert atlas_align(s2, TS) == atlas_align(s2, TS)


# ------------------------------------------------------------------ cụm từ nối / đọc đề
@pytest.mark.parametrize("phrase, expected", [
    ("ngay sau đó", (0.0, 10.0)), ("liền", (0.0, 10.0)), ("rồi", (0.0, 60.0)),
    ("sau đó", (0.0, 60.0)), ("một lúc sau", (30.0, 300.0)), ("lát sau", (30.0, 300.0)),
    ("right after", (0.0, 10.0)), ("a while later", (30.0, 300.0)), ("then", (0.0, 60.0)),
])
def test_gap_phrase_ranges(phrase, expected):
    assert translate_gap_phrase(phrase) == expected


def test_gap_phrase_prefers_specific_and_falls_back():
    assert translate_gap_phrase("Ngay sau đó") == (0.0, 10.0)   # không bị "sau đó" che
    assert translate_gap_phrase("một lúc sau đó") == (30.0, 300.0)
    assert translate_gap_phrase("") == DEFAULT_GAP
    assert translate_gap_phrase("xyz", default=(0.0, 60.0)) == (0.0, 60.0)


def test_leading_phrase_only_at_start():
    assert split_leading_gap_phrase("ngay sau đó, anh ấy mở tủ lạnh") == ("ngay sau đó", "anh ấy mở tủ lạnh")
    assert split_leading_gap_phrase("nhảy lên rồi tiếp đất") == ("", "nhảy lên rồi tiếp đất")


def test_parse_numbered_events_with_preamble_and_wrapped_line():
    text = ("Trong bếp có ba người.\nE1. Người đàn ông mở tủ lạnh\nlấy ra hộp sữa\n"
            "E2: ngay sau đó, anh ta rót sữa vào cốc\nE3) một lúc sau, hai người ngồi ăn")
    events, gaps = parse_events(text)
    assert events == ["Người đàn ông mở tủ lạnh lấy ra hộp sữa", "anh ta rót sữa vào cốc", "hai người ngồi ăn"]
    assert gaps == ["ngay sau đó", "một lúc sau"]


def test_parse_plain_lines_one_event_each():
    events, gaps = parse_events("mở tủ lạnh\nrồi rót sữa\n\nngồi ăn")
    assert events == ["mở tủ lạnh", "rót sữa", "ngồi ăn"]
    assert gaps == ["rồi", ""]


def test_parse_refuses_non_sequential_numbering():
    with pytest.raises(ValueError):
        parse_events("E1 mở tủ lạnh\nE3 ngồi ăn")
