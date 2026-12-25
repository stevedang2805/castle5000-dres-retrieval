"""Đáp án QA cùng nghĩa + lớp bảo vệ nộp bài (DRES giả, không gọi mạng)."""
import json

import pytest

from src.guard import SubmitGuard
from src.qa_match import equivalent


@pytest.mark.parametrize("a, b", [
    ("3", "ba"), ("3", "3 người"), ("ba người", "3"), ("three", "3 people"), ("3", " 3. "),
    ("12", "mười hai"), ("mười hai người", "12"), ("20", "hai mươi"), ("07", "7"),
    ("Đỏ", "red"), ("grey", "xám"), ("xanh lá", "green"), ("có", "yes"), ("không", "no"),
    ("không có ai", "0"), ("Tủ lạnh", "tủ lạnh!"),
])
def test_equivalent(a, b):
    assert equivalent(a, b) and equivalent(b, a)


@pytest.mark.parametrize("a, b", [
    ("3", "4"), ("bà", "ba"), ("đỏ", "do"), ("xanh", "green"), ("xanh", "blue"), ("3", "3 4"),
    ("3", "13"), ("năm 2024", "5"), ("", ""), ("tủ lạnh", "lò vi sóng"),
])
def test_not_equivalent(a, b):
    assert not equivalent(a, b)


class FakeDRES:
    def __init__(self, verdict="INDETERMINATE", code=202, ttype="LSC Question & Answer Text"):
        self.verdict, self.code, self.ttype = verdict, code, ttype
        self.sent = []

    def current_task(self, eval_id):
        return {"name": "QA01", "taskType": self.ttype}

    def state(self, eval_id):
        return {"taskStatus": "RUNNING"}

    def submit(self, eval_id, answers, task_name=None):
        self.sent.append(answers[0])
        return self.code in (200, 202), self.code, {"submission": self.verdict}


def _guard(tmp_path, **kw):
    c = FakeDRES(**kw)
    return SubmitGuard(c, tmp_path / "ledger.jsonl"), c


def test_equivalent_answer_while_pending_needs_override(tmp_path):
    g, c = _guard(tmp_path)
    assert g.submit("e", {"text": "3"}, "qa", allowed=True)[0]
    ok, msg = g.submit("e", {"text": "ba người"}, "qa", allowed=True)
    assert not ok and "cùng nghĩa" in msg and len(c.sent) == 1
    ok, _ = g.submit("e", {"text": "ba người"}, "qa", allowed=True, override=True)
    assert ok and len(c.sent) == 2


def test_equivalent_to_wrong_answer_is_hard_blocked_even_with_override(tmp_path):
    g, c = _guard(tmp_path, verdict="WRONG", code=200)
    g.submit("e", {"text": "6"}, "qa", allowed=True)
    ok, msg = g.submit("e", {"text": "sáu"}, "qa", allowed=True, override=True)
    assert not ok and "WRONG" in msg and len(c.sent) == 1


def test_different_answer_still_goes_through(tmp_path):
    g, c = _guard(tmp_path, verdict="WRONG", code=200)
    g.submit("e", {"text": "6"}, "qa", allowed=True)
    assert g.submit("e", {"text": "7"}, "qa", allowed=True)[0] and len(c.sent) == 2


def test_equivalence_survives_restart_via_ledger(tmp_path):
    g, _ = _guard(tmp_path)
    g.submit("e", {"text": "3"}, "qa", allowed=True)
    g2, c2 = _guard(tmp_path)  # app khởi động lại: đọc lại sổ ghi
    ok, msg = g2.submit("e", {"text": "three"}, "qa", allowed=True)
    assert not ok and not c2.sent


def test_network_error_answer_counts_as_maybe_sent(tmp_path):
    import requests

    g, c = _guard(tmp_path)

    def boom(*a, **k):
        raise requests.ConnectionError("timeout")
    c.submit = boom
    g.submit("e", {"text": "3"}, "qa", allowed=True)
    ok, msg = g.submit("e", {"text": "ba"}, "qa", allowed=True)
    assert not ok and "lỗi mạng" in msg


def test_other_task_is_not_affected(tmp_path):
    g, c = _guard(tmp_path, verdict="WRONG", code=200)
    g.submit("e", {"text": "3"}, "qa", allowed=True)
    rows = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["task"] = "QA00"  # bài cũ thuộc task khác
    (tmp_path / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    g2, c2 = _guard(tmp_path, verdict="WRONG", code=200)
    assert g2.submit("e", {"text": "ba"}, "qa", allowed=True)[0]


def test_different_answer_while_previous_pending_is_warned(tmp_path):
    g, c = _guard(tmp_path)                       # INDETERMINATE = đang chờ trọng tài
    assert g.submit("e", {"text": "3"}, "qa", allowed=True)[0]
    ok, msg = g.submit("e", {"text": "7"}, "qa", allowed=True)
    assert not ok and "chờ trọng tài" in msg and len(c.sent) == 1
    assert g.submit("e", {"text": "7"}, "qa", allowed=True, override=True)[0] and len(c.sent) == 2
    g.rows[0]["ts"] = "2000-01-01 00:00:00"       # bài cũ đã quá 90 s -> không còn coi là đang chờ
    g.rows[1]["ts"] = "2000-01-01 00:00:00"
    assert g.submit("e", {"text": "9"}, "qa", allowed=True)[0]
