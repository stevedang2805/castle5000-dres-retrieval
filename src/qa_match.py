"""Hai đáp án QA có "cùng nghĩa" không — trọng tài DRES chấm theo NGHĨA, không theo chuỗi.

Dùng trong lớp bảo vệ nộp bài: "3" đã nộp thì "ba", "3 người", "three" gần như chắc chắn được chấm
giống hệt -> nộp thêm chỉ tốn lượt (nếu lần trước WRONG thì chắc chắn bị trừ điểm thêm).

Port + mở rộng từ AIC26 (src/mvr/evaluation/aic_qna.py, đã chạy trên đề thật):
  - chuẩn hoá: NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng,
  - số <-> chữ số tiếng Việt / tiếng Anh (0–20),
  - THÊM cho Castle5000: số lượng kèm danh từ ("3 người", "ba cái cốc", "3 people") -> "3";
    có/không <-> yes/no; tên màu Việt <-> Anh.
Cố ý KHÔNG bỏ dấu tiếng Việt khi so: "bà" (bà) khác "ba" (3), "đỏ" khác "do".
Chỉ so tương đương chắc chắn; không dùng embedding/LLM (báo nhầm "trùng" còn tệ hơn bỏ sót).
"""
from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[.,!?;:'\"()\[\]]")
_WS = re.compile(r"\s+")

_VI_NUM = {
    "không": "0", "một": "1", "hai": "2", "ba": "3", "bốn": "4", "tư": "4",
    "năm": "5", "sáu": "6", "bảy": "7", "bẩy": "7", "tám": "8", "chín": "9", "mười": "10",
    "mười một": "11", "mười hai": "12", "mười ba": "13", "mười bốn": "14",
    "mười lăm": "15", "mười sáu": "16", "mười bảy": "17", "mười tám": "18",
    "mười chín": "19", "hai mươi": "20",
}
_EN_NUM = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}
NUMBER_WORDS = {**_VI_NUM, **_EN_NUM}

# đáp án có/không. "không" cũng là số 0 ở trên -> "không" ~ "no" ~ "0" (cùng nghĩa "không có").
_YES_NO = {"có": "yes", "yes": "yes", "không": "no", "no": "no"}

# màu: chỉ những màu dịch 1-1. "xanh" một mình (xanh lá hay xanh dương?) cố ý không quy đổi.
_COLORS = {
    "đỏ": "red", "vàng": "yellow", "đen": "black", "trắng": "white", "xám": "gray", "ghi": "gray",
    "grey": "gray", "nâu": "brown", "hồng": "pink", "tím": "purple", "cam": "orange",
    "xanh lá": "green", "xanh lá cây": "green", "xanh dương": "blue", "xanh nước biển": "blue",
    "xanh da trời": "blue", "be": "beige",
}


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").casefold().strip()
    t = _PUNCT.sub("", t)
    return _WS.sub(" ", t).strip()


def _number(tok: str) -> str | None:
    if tok.isdigit():
        return str(int(tok))
    return NUMBER_WORDS.get(tok)


def _leading_quantity(norm: str) -> str | None:
    """'3 người' / 'ba cái cốc' / 'mười hai người' / 'three people' -> '3' / '3' / '12' / '3'.
    Chỉ khi SỐ đứng đầu và phía sau là chữ (danh từ đếm), không phải số khác ('3 4' -> None)."""
    words = norm.split(" ")
    for n in (2, 1):  # thử cụm 2 từ trước ("mười hai" chứ không phải "mười")
        if len(words) > n:
            num = _number(" ".join(words[:n]))
            rest = words[n:]
            if num is not None and not any(_number(w) is not None or w.isdigit() for w in rest[:1]):
                return num
    return None


def keys(text: str) -> set[str]:
    """Mọi dạng chuẩn hoá mà 1 đáp án có thể mang; 2 đáp án tương đương nếu có key chung."""
    norm = normalize(text)
    if not norm:
        return set()
    out = {norm}
    num = _number(norm) or _leading_quantity(norm)
    if num is not None:
        out.add("#" + num)
    if norm in _YES_NO:
        out.add("?" + _YES_NO[norm])
    if norm in _COLORS or norm in _COLORS.values():
        out.add("color:" + _COLORS.get(norm, norm))
    return out


def equivalent(a: str, b: str) -> bool:
    ka, kb = keys(a), keys(b)
    return bool(ka and kb and ka & kb)
