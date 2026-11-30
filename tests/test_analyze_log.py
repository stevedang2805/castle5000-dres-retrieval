"""Ghép nhật ký truy vấn với sổ ghi nộp bài."""
import json

from bench.analyze_log import analyze


def _key(d):
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def test_joins_search_submit_and_ledger_and_exports_only_correct_kis():
    log = [
        {"ts": "2026-12-01 09:00:00", "kind": "search", "vi": "người giơ laptop có mã QR", "en": "laptop QR"},
        {"ts": "2026-12-01 09:00:40", "kind": "submit_kis", "eval": "E", "stem": "08_353", "sent": True,
         "rank_in_results": 3, "event_rank": 2, "sec_after_search": 40.0},
        {"ts": "2026-12-01 09:06:00", "kind": "search", "vi": "cây thông Noel", "en": "christmas tree"},
        {"ts": "2026-12-01 09:06:30", "kind": "submit_kis", "eval": "E", "stem": "12_940", "sent": True,
         "rank_in_results": 1, "event_rank": 1, "sec_after_search": 30.0},
        {"ts": "2026-12-01 09:12:00", "kind": "submit_qa", "eval": "E", "answer": "3", "sent": True},
    ]
    ledger = [
        {"ts": "2026-12-01 09:00:41", "eval": "E", "task": "KIS01", "kind": "kis", "outcome": "sent",
         "verdict": "CORRECT", "key": _key({"mediaItemName": "day1_Kitchen_08_353", "mediaItemCollectionName": "castle5000"})},
        {"ts": "2026-12-01 09:06:31", "eval": "E", "task": "KIS02", "kind": "kis", "outcome": "sent",
         "verdict": "WRONG", "key": _key({"mediaItemName": "day1_Kitchen_12_940", "mediaItemCollectionName": "castle5000"})},
        {"ts": "2026-12-01 09:12:01", "eval": "E", "task": "QA01", "kind": "qa", "outcome": "sent",
         "verdict": "INDETERMINATE", "key": _key({"text": "3"})},
    ]
    rows, bench = analyze(log, ledger)
    assert [r["kết quả"] for r in rows] == ["CORRECT", "WRONG", "INDETERMINATE"]
    assert rows[0]["hạng sự kiện"] == 2 and rows[0]["câu tìm cuối"] == "người giơ laptop có mã QR"
    assert rows[1]["câu tìm cuối"] == "cây thông Noel"
    assert [b["targets"] for b in bench] == [["08_353"]]  # chỉ bài KIS CORRECT
    assert bench[0]["labeled"].startswith("DRES CORRECT")


def test_empty_inputs():
    assert analyze([], []) == ([], [])
