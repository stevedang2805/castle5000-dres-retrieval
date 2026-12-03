"""Lớp bảo vệ nộp bài: mọi lần nộp (UI hay dòng lệnh) đều phải đi qua đây.

Chặn:
  - chưa bật quyền nộp (chỉ máy của người nộp bài mới bật),
  - không có task đang RUNNING (tránh 400 "wrong state"),
  - nộp nhầm loại (ảnh vào task QA / chữ vào task KIS),
  - task đã có đáp án CORRECT (DRES sẽ từ chối, mọi lần nộp sau là vô ích),
  - nộp trùng đáp án đã nộp (kể cả sau khi khởi động lại app — sổ ghi lưu ra file),
  - QA: nộp đáp án CÙNG NGHĨA với bài đã nộp ("3" / "ba" / "3 người") — chặn cứng nếu bài đó đã WRONG,
    cảnh báo (cần 'bỏ qua cảnh báo') nếu bài đó đang chờ chấm,
  - nộp lại đáp án mà lần trước bị lỗi mạng chưa rõ server đã nhận hay chưa
    (phải kiểm tra Viewer rồi tự bật "bỏ qua cảnh báo"),
  - QA: gửi thêm đáp án KHÁC khi bài trước (≤ 90 s) còn đang chờ chấm (cần 'bỏ qua cảnh báo'),
  - đáp án QA dài bất thường (quy chế: chỉ ghi đáp án ngắn).
Một khoá (lock) đảm bảo 2 nút bấm cùng lúc không gửi 2 bài.
"""
from __future__ import annotations

import json
import re
import unicodedata
import threading
import time
from pathlib import Path

import requests

from .dres import DRESClient
from .qa_match import equivalent

# giải thích mã lỗi theo quy chế BTC (mục 7.3 / 8)
HINTS = [
    (400, "wrong state", "Không có task đang chạy (chưa bắt đầu hoặc đã hết giờ)."),
    (None, "could not find media", "Sai tên ảnh hoặc sai collection — kiểm tra submission.media_item / collection."),
    (401, "", "Session hết hạn hoặc sai — đăng nhập lại (điền mật khẩu ở cell 3)."),
    (404, "", "Sai Evaluation ID hoặc tài khoản không thuộc evaluation này."),
    (412, "duplicate", "Đáp án này team đã nộp rồi (không bị tính thêm)."),
    (412, "textual", "Task QA cần trường text — không gửi tên ảnh."),
    (412, "rejected by filter", "Bị từ chối: đã nộp rồi, team đã có bài đúng, hoặc gửi chữ vào task KIS."),
]


def explain(code: int, body: dict) -> str:
    desc = str(body.get("description", "")).lower()
    for c, key, msg in HINTS:
        if (c is None or c == code) and key in desc:
            return msg
    for c, key, msg in HINTS:
        if c == code and key == "":
            return msg
    return ""


def normalize_qa(answer: str) -> str:
    """Quy chế: không dấu cách thừa đầu/cuối. Gộp khoảng trắng lặp, bỏ dấu chấm cuối câu."""
    a = re.sub(r"\s+", " ", unicodedata.normalize("NFC", answer or "").strip())
    return a.rstrip(".").strip()


class SubmitGuard:
    def __init__(self, client: DRESClient, ledger_path: str | Path, max_qa_words: int = 5):
        self.c = client
        self.path = Path(ledger_path)
        self.max_qa_words = max_qa_words
        self.lock = threading.Lock()
        self.rows: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self.rows.append(json.loads(line))
                except ValueError:
                    pass

    # ------------------------------------------------------------- ledger
    def _record(self, row: dict):
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def history(self, eval_id: str, task: str) -> list[dict]:
        return [r for r in self.rows if r["eval"] == eval_id and r["task"] == task]

    # ------------------------------------------------------------- checks
    @staticmethod
    def _qa_equivalent(hist: list[dict], text: str, override: bool) -> str:
        """Trọng tài chấm QA theo NGHĨA: '3', 'ba', '3 người' là cùng 1 đáp án.
        Đáp án tương đương đã bị chấm WRONG -> chặn cứng (nộp lại chắc chắn bị trừ điểm).
        Tương đương với bài đã gửi khác (chờ chấm / không rõ) -> cảnh báo, tick 'bỏ qua' mới nộp."""
        prev = []
        for r in hist:
            if r.get("kind") != "qa" or r.get("outcome") not in ("sent", "uncertain"):
                continue
            try:
                ptext = json.loads(r["key"]).get("text", "")
            except (ValueError, AttributeError):
                continue
            if equivalent(text, ptext):
                prev.append((ptext, r.get("verdict"), r.get("outcome")))
        wrong = [p for p, v, _ in prev if v == "WRONG"]
        if wrong:
            return (f"❌ '{text}' cùng nghĩa với '{wrong[0]}' — đã bị chấm WRONG. Trọng tài chấm theo nghĩa nên "
                    f"nộp lại chắc chắn sai và bị trừ điểm. Không nộp.")
        if prev and not override:
            p, v, o = prev[0]
            state = "lỗi mạng, chưa rõ" if o == "uncertain" else (v or "đã gửi")
            return (f"⚠️ '{text}' cùng nghĩa với '{p}' đã nộp ({state}) — trọng tài chấm theo nghĩa nên gần như "
                    f"chắc chắn bị tính là cùng 1 đáp án. Chờ kết quả chấm; chỉ tick 'bỏ qua cảnh báo' nếu chắc "
                    f"chắn 2 đáp án KHÁC nghĩa.")
        return ""

    PENDING_SEC = 90  # đáp án QA gửi trong vòng ngần này giây mà còn INDETERMINATE = chưa chấm xong

    def _pending_qa(self, hist: list[dict], key: str):
        """(đáp án, số giây) của bài QA khác đang chờ chấm; None nếu không có."""
        now = time.time()
        for r in reversed(hist):
            if r.get("kind") != "qa" or r.get("outcome") != "sent" or r.get("verdict") != "INDETERMINATE" or r["key"] == key:
                continue
            try:
                age = now - time.mktime(time.strptime(r["ts"], "%Y-%m-%d %H:%M:%S"))
                text = json.loads(r["key"]).get("text", "")
            except (ValueError, KeyError):
                continue
            if 0 <= age <= self.PENDING_SEC:
                return text, age
        return None

    def _context(self, eval_id: str) -> tuple[dict, dict]:
        task = self.c.current_task(eval_id) or {}
        state = self.c.state(eval_id) or {}
        return task, state

    def submit(self, eval_id: str, answer: dict, kind: str, *, allowed: bool, override: bool = False) -> tuple[bool, str]:
        """kind = 'kis' | 'qa'. Trả về (đã gửi?, thông báo)."""
        if not allowed:
            return False, "🔒 Chưa bật quyền nộp. Chỉ người nộp bài của team tick ô '🔓 Tôi là người nộp bài'."
        if not eval_id:
            return False, "⚠️ Chưa chọn evaluation."
        if kind == "qa":
            answer = {"text": normalize_qa(answer.get("text", ""))}
            if not answer["text"]:
                return False, "⚠️ Đáp án rỗng."
            n_words = len(answer["text"].split())
            if n_words > self.max_qa_words and not override:
                return False, (f"⚠️ Đáp án dài {n_words} từ — quy chế yêu cầu chỉ ghi đáp án ngắn. "
                               f"Rút gọn, hoặc tick 'bỏ qua cảnh báo' nếu chắc chắn.")
        key = json.dumps(answer, sort_keys=True, ensure_ascii=False)
        if not self.lock.acquire(blocking=False):
            return False, "⏳ Đang gửi một bài khác — bấm 1 lần thôi."
        try:
            try:
                task, state = self._context(eval_id)
            except requests.RequestException as e:
                return False, f"❌ Không kiểm tra được task hiện tại (mạng): {e}"
            name, ttype = task.get("name", ""), str(task.get("taskType", ""))
            status = state.get("taskStatus")
            if status and status != "RUNNING":
                return False, f"⛔ Task '{name}' không đang chạy (trạng thái {status}) — không nộp."
            if ttype:
                is_qa = "Question" in ttype
                if kind == "kis" and is_qa:
                    return False, f"⛔ Task '{name}' là QA — nộp câu trả lời bằng chữ, không nộp ảnh."
                if kind == "qa" and not is_qa:
                    return False, f"⛔ Task '{name}' là KIS — nộp ảnh, không nộp chữ."
            hist = self.history(eval_id, name)
            if any(r.get("verdict") == "CORRECT" for r in hist):
                return False, f"✅ Task '{name}' đã có đáp án CORRECT — không cần (và không thể) nộp thêm."
            same = [r for r in hist if r["key"] == key]
            if any(r["outcome"] == "sent" for r in same):
                return False, f"⏭️ Đã nộp {key} cho task '{name}' rồi — bỏ qua để tránh bị trừ điểm."
            if any(r["outcome"] == "uncertain" for r in same) and not override:
                return False, ("⚠️ Lần nộp trước của đáp án này bị lỗi mạng — KHÔNG rõ server đã nhận chưa. "
                               "Xem Viewer: nếu chưa có thì tick 'bỏ qua cảnh báo' rồi nộp lại.")
            if kind == "qa":
                blocked = self._qa_equivalent(hist, answer["text"], override)
                if blocked:
                    return False, blocked
            if kind == "qa" and not override:
                pend = self._pending_qa(hist, key)
                if pend:
                    return False, (f"⏳ Đáp án '{pend[0]}' gửi cách đây {pend[1]:.0f} giây vẫn đang chờ trọng tài chấm. "
                                   f"Nộp thêm đáp án KHÁC lúc này dễ thành 2 bài sai (mỗi bài sai bị trừ điểm). "
                                   f"Xem Viewer; chỉ tick 'bỏ qua cảnh báo' nếu đã thấy bài kia bị chấm sai.")
            row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "eval": eval_id, "task": name, "kind": kind,
                   "key": key}
            try:
                ok, code, body = self.c.submit(eval_id, [answer])
            except requests.RequestException as e:
                self._record({**row, "outcome": "uncertain", "code": None, "verdict": None, "desc": str(e)})
                return True, (f"❓ Lỗi mạng khi gửi {key}: {e}. Server CÓ THỂ đã nhận — kiểm tra Viewer "
                              f"trước khi nộp lại.")
            verdict = body.get("submission")
            outcome = "sent" if ok or code == 412 else "rejected"  # 412 = server đã có/không nhận lại
            self._record({**row, "outcome": outcome, "code": code, "verdict": verdict,
                          "desc": body.get("description", "")})
            icon = {"CORRECT": "✅", "WRONG": "❌", "INDETERMINATE": "⏳"}.get(str(verdict), "📨" if ok else "⚠️")
            hint = explain(code, body)
            extra = " (⏳ = đang chờ trọng tài chấm, CHƯA phải đúng)" if verdict == "INDETERMINATE" else ""
            return True, (f"{icon} {key} → HTTP {code}: {verdict or body.get('description', '')}{extra}"
                          + (f" — {hint}" if hint else ""))
        finally:
            self.lock.release()
