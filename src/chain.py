"""Chuỗi k sự kiện theo thứ tự thời gian ("A rồi B rồi C") — thuật toán ATLAS.

Port từ hệ thống AIC26 (src/mvr/retrieval/trake_align.py: AtlasAlignment,
trake_events.py: bảng cụm từ nối + đọc đề E1/E2/...), đã đo trên đề TRAKE thật
(Final 0.639, ngang Lucifer, không có "vách" tham số nguy hiểm).

Quy hoạch động trên ma trận điểm (k sự kiện x n frame của 1 giờ/video):
  - mỗi sự kiện khớp đúng 1 frame, frame tăng dần nghiêm ngặt theo thời gian,
  - khoảng cách giữa 2 sự kiện liền nhau bị phạt 2 phía theo [min, max]:
        alpha * max(0, dt - max)^2 + beta * max(0, min - dt)^2
  - trả về N chuỗi tốt nhất (backtrack từ N cột cuối điểm cao nhất), không chỉ 1.

Castle5000: frame index trong tên file ≈ giây trong giờ, nên [min, max] tính bằng frame.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

# Thứ tự quan trọng: khớp chuỗi con, cụm dài hơn chứa cụm ngắn ("ngay sau đó" chứa "sau đó")
# phải đứng trước. Giá trị = (min, max) giây. Bảng tiếng Việt lấy nguyên từ AIC26 (giảng viên
# hiệu chỉnh trên đề AIC 2025); bản tiếng Anh thêm cho câu đã dịch / tự gõ.
GAP_PHRASE_TABLE: dict[str, tuple[float, float]] = {
    "ngay sau đó": (0.0, 10.0),
    "ngay sau": (0.0, 10.0),
    "liền": (0.0, 10.0),
    "một lúc sau": (30.0, 300.0),
    "lát sau": (30.0, 300.0),
    "rồi": (0.0, 60.0),
    "sau đó": (0.0, 60.0),
    "right after": (0.0, 10.0),
    "immediately": (0.0, 10.0),
    "a while later": (30.0, 300.0),
    "later": (30.0, 300.0),
    "after that": (0.0, 60.0),
    "then": (0.0, 60.0),
}
DEFAULT_GAP: tuple[float, float] = (0.0, 300.0)

_EVENT_MARKER = re.compile(r"^E\s*(\d+)\s*[.:)\-]?\s+(\S.*)$", re.IGNORECASE)


def translate_gap_phrase(text: str, default: tuple[float, float] = DEFAULT_GAP) -> tuple[float, float]:
    """Cụm từ nối -> (min, max) giây; không khớp cụm nào -> default."""
    low = (text or "").lower()
    for phrase, bounds in GAP_PHRASE_TABLE.items():
        if phrase in low:
            return bounds
    return default


def split_leading_gap_phrase(event_text: str) -> tuple[str, str]:
    """Tách cụm từ nối ở ĐẦU câu sự kiện ("ngay sau đó, người đàn ông...").
    Chỉ ở đầu câu: "rồi"/"liền" là từ thường gặp giữa câu ("nhảy lên rồi tiếp đất")."""
    low = event_text.lower()
    for phrase in GAP_PHRASE_TABLE:
        if low.startswith(phrase):
            rest = event_text[len(phrase):].lstrip(" ,;:-")
            if rest:
                return phrase, rest
    return "", event_text


def parse_events(text: str) -> tuple[list[str], list[str]]:
    """Đọc nhiều sự kiện từ 1 ô chữ -> (các câu sự kiện, k-1 cụm từ nối).

    - Có đánh số E1/E2/... -> theo đánh số (dòng không đánh số nối vào sự kiện phía trên,
      phần trước E1 là câu dẫn, bỏ qua). Đánh số phải liên tục từ 1.
    - Không đánh số -> mỗi dòng khác rỗng là 1 sự kiện.
    Cụm từ nối ở đầu mỗi sự kiện (trừ sự kiện đầu) được tách ra làm khoảng cách.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    marked = [_EVENT_MARKER.match(ln) for ln in lines]
    if any(marked):
        nums, events = [], []
        for ln, m in zip(lines, marked):
            if m:
                nums.append(int(m.group(1)))
                events.append([m.group(2).strip()])
            elif events:
                events[-1].append(ln)
        if nums != list(range(1, len(nums) + 1)):
            raise ValueError(f"Sự kiện phải đánh số liên tục từ E1, nhận được {nums}")
        texts = [" ".join(e) for e in events]
    else:
        texts = lines
    gaps = []
    for i in range(1, len(texts)):
        phrase, texts[i] = split_leading_gap_phrase(texts[i])
        gaps.append(phrase)
    return texts, gaps


def _penalty(dt: np.ndarray, gap: tuple[float, float] | None, alpha: float, beta: float) -> np.ndarray:
    if gap is None:
        return np.zeros_like(dt)
    lo, hi = gap
    return alpha * np.maximum(0.0, dt - hi) ** 2 + beta * np.maximum(0.0, lo - dt) ** 2


def atlas_align(scores: np.ndarray, times: Sequence[float], gaps: Sequence[tuple[float, float] | None] = (),
                alpha: float = 0.01, beta: float = 0.01, min_sim: float | None = None,
                top_n: int = 5) -> list[tuple[tuple[int, ...], float]]:
    """ATLAS trên 1 giờ/video. scores: (k, n), cột sắp theo times tăng dần.
    gaps[i] = (min, max) giữa sự kiện i và i+1 (None / thiếu = không phạt).
    Trả về [(chỉ số cột cho từng sự kiện, điểm chuỗi)] tốt nhất trước; [] nếu không có chuỗi hợp lệ."""
    scores = np.asarray(scores, dtype=np.float64)
    k, n = scores.shape
    if n < k or k == 0:
        return []
    t = np.asarray(times, dtype=np.float64)
    neg = -1e18
    ok = np.ones_like(scores, bool) if min_sim is None else scores >= min_sim
    dt = t[:, None] - t[None, :]          # dt[cur, prev]
    order = dt > 0                        # sự kiện sau phải ở frame muộn hơn hẳn
    dp = np.where(ok[0], scores[0], neg)
    back = np.zeros((k, n), dtype=np.int64)
    for e in range(1, k):
        gap = gaps[e - 1] if e - 1 < len(gaps) else None
        trans = np.where(order, dp[None, :] - _penalty(dt, gap, alpha, beta), neg)
        back[e] = trans.argmax(axis=1)
        dp = np.where(ok[e], scores[e] + trans.max(axis=1), neg)
    out = []
    for end in np.argsort(-dp, kind="stable")[:top_n]:
        if dp[end] <= neg / 2:
            continue
        cols = [0] * k
        cols[-1] = c = int(end)
        for e in range(k - 1, 0, -1):
            c = int(back[e, c])
            cols[e - 1] = c
        out.append((tuple(cols), float(dp[end])))
    return out
