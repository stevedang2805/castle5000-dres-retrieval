"""Đọc mốc thời gian trong câu gợi ý -> các giờ (video) nên ưu tiên.

Dữ liệu: 1 ngày, camera quay giờ 08..20, ảnh tên {giờ}_{frame}. Gợi ý của BTC hay có "buổi sáng", "bữa sáng",
"sau bữa ăn trưa", "buổi chiều", "khoảng 7 giờ tối", "3h chiều", "sáng sớm hoặc tối muộn".
Lúc thi đội KHÔNG dùng ô lọc giờ lần nào (bench/dres_export.py log), 16/25 lần nộp KIS sai là sai giờ
-> app tự đọc giờ từ câu, hiện rõ, có nút tắt.

Khoảng giờ theo nghĩa thông thường, để rộng: sáng 08-11, trưa 11-14, sau bữa trưa 13-16, chiều 13-17, tối 18-20;
giờ cụ thể -> ±1 giờ; "lúc 7 giờ" không nói sáng/tối -> 19 giờ (camera chỉ quay 08–20).
Kiểm tra trên gợi ý BTC (bench/kis_official.jsonl, mức h6): 15/16 câu KIS có nói giờ, cả 15 đều có ít nhất 1 ảnh
đúng trong giờ đọc được (trung bình 3,9/13 giờ). Gợi ý giờ thường chỉ xuất hiện ở gợi ý CUỐI (giây 250)
(lưu ý khi báo cáo: kiểm tra trên chính bộ dùng để đo).
"""
from __future__ import annotations

import re
import unicodedata

HOURS = list(range(8, 21))

# (mẫu, khoảng giờ) — chỉ khớp cụm rõ nghĩa thời gian: "sáng"/"tối" đứng một mình còn nghĩa là sáng/tối màu.
_PHRASES = [
    (r"sáng sớm|early morning", (8, 9)),
    (r"tối muộn|khuya|late (?:at )?night|late evening", (19, 20)),
    (r"(?:sau|xong)(?: khi)?(?: (?:bữa|ăn))*(?: ăn)? trưa|after lunch", (13, 16)),
    (r"(?:buổi|bữa|ăn|giờ|lúc|vào) sáng|breakfast|(?:in the |this )?morning", (8, 11)),
    (r"(?:buổi|bữa|ăn|giờ) trưa|(?:at )?noon|lunch", (11, 14)),
    (r"(?:buổi|giờ|lúc|vào) chiều|afternoon", (13, 17)),
    (r"(?:buổi|bữa|ăn|giờ|lúc|vào) tối|dinner|evening|(?:at )?night", (18, 20)),
]
# "7 giờ tối", "khoảng 3h chiều", "19h", "7 pm", "lúc 15:30"
# 'h'/'g' phải đứng riêng (không dính chữ cái sau): "10 hộp", "3 ghế" không phải giờ
_CLOCK = re.compile(r"(\d{1,2})\s*(?:giờ|h(?![^\W\d_])|g(?![^\W\d_])|:\d{2})\s*(\d{1,2})?\s*(sáng|trưa|chiều|tối|pm|am)?"
                    r"|(\d{1,2})\s*(pm|am)\b")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").lower()


def parse_hours(text: str) -> tuple[list[int], list[str]]:
    """-> (danh sách giờ nên ưu tiên, các cụm đã khớp). Rỗng nếu câu không nói giờ."""
    t = _nfc(text)
    hours: set[int] = set()
    found: list[str] = []
    for m in _CLOCK.finditer(t):
        h = int(m.group(1) or m.group(4))
        part = m.group(3) or m.group(5)
        if part in ("chiều", "tối", "pm") and h < 12:
            h += 12
        if part == "trưa" and h < 6:
            h += 12
        cand = [h] if 8 <= h <= 20 else []
        if part is None and 1 <= h <= 8:  # camera chỉ quay 08–20: "lúc 7 giờ" = 19 giờ, "8 giờ" = 08 hoặc 20
            cand.append(h + 12)
        for c in cand:
            hours |= {x for x in (c - 1, c, c + 1) if 8 <= x <= 20}
        if cand:
            found.append(m.group(0).strip())
    if not hours:  # giờ cụ thể đã đủ rõ — chỉ dùng cụm "buổi …" khi không có giờ cụ thể
        taken = []
        for pat, (a, b) in _PHRASES:
            for m in re.finditer(pat, t):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue  # "sau bữa ăn trưa" đã khớp -> không khớp thêm "bữa trưa"
                taken.append((m.start(), m.end()))
                hours |= set(range(a, b + 1))
                found.append(m.group(0))
    return sorted(hours), found


# Buổi trong ngày cho ô chọn tay ở tab KIS — cùng khoảng giờ với _PHRASES (đọc tự động) để hai cách cho kết quả như nhau.
DAY_PARTS: dict[str, tuple[int, int]] = {"Sáng": (8, 11), "Trưa": (11, 14), "Chiều": (13, 17), "Tối": (18, 20)}


def day_part_choices() -> list[str]:
    """Nhãn hiện trên giao diện: 'Sáng (08–11)', ..."""
    return [f"{k} ({a:02d}–{b:02d})" for k, (a, b) in DAY_PARTS.items()]


def hours_from_parts(parts) -> list[int]:
    """['Sáng (08–11)', 'Tối'] -> [8, 9, 10, 11, 18, 19, 20]. Nhận cả nhãn có khoảng giờ lẫn tên buổi trơn; bỏ qua giá trị lạ."""
    hours: set[int] = set()
    for p in parts or []:
        name = _nfc(str(p)).split("(")[0].strip()
        for k, (a, b) in DAY_PARTS.items():
            if _nfc(k) == name:
                hours |= set(range(a, b + 1))
    return sorted(hours)


def hour_label(hours: list[int]) -> str:
    """[8, 9, 10, 11, 19, 20] -> '08–11, 19–20'."""
    if not hours:
        return ""
    runs, start, prev = [], hours[0], hours[0]
    for h in hours[1:] + [None]:
        if h is not None and h == prev + 1:
            prev = h
            continue
        runs.append(f"{start:02d}" if start == prev else f"{start:02d}–{prev:02d}")
        if h is not None:
            start = prev = h
    return ", ".join(runs)


_COUNT = re.compile(r"^\s*(?:(≥|>=|>|≤|<=|<)\s*(\d+)|(\d+)\s*(\+)|(\d+)\s*[-–—~]\s*(\d+)|(\d+))\s*$")


def parse_count_range(text: str) -> tuple[int, int] | None:
    """'10' -> (10, 10) · '8-12' -> (8, 12) · '≥8' / '8+' / '>=8' -> (8, ∞) · '<=3' -> (0, 3). Rỗng/không hiểu -> None.
    Máy đếm người thường thiếu 1-3 người (ảnh đông) — nên nhập khoảng, vd ảnh '10 người' -> '7-11'."""
    m = _COUNT.match(text or "")
    if not m:
        return None
    op, a, b, plus, lo, hi, one = m.groups()
    if op:
        n = int(a)
        return {"≥": (n, 10**6), ">=": (n, 10**6), ">": (n + 1, 10**6), "≤": (0, n), "<=": (0, n), "<": (0, n - 1)}[op]
    if plus:
        return int(b), 10**6
    if lo:
        return min(int(lo), int(hi)), max(int(lo), int(hi))
    return int(one), int(one)


def mentioned_count(text: str) -> int | None:
    """'Có 10 người trong bức ảnh' -> 10 (để gợi ý lọc theo số người).
    Câu có nhiều số ('1 người đàn ông nâng máy tính… Có 4 người trong bức ảnh') -> lấy số LỚN NHẤT: số nhỏ thường là
    một nhóm con (1 người đàn ông, 2 người mặc áo xanh), tổng số người trong ảnh không nhỏ hơn nhóm con."""
    ms = re.findall(r"(\d{1,2})\s*(?:người|people|persons|men|women)\b", _nfc(text))
    return max(int(m) for m in ms) if ms else None
