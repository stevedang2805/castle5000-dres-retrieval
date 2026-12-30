"""Công cụ cho task QA: nhận dạng loại câu hỏi, tách phần mô tả cảnh để tìm ảnh,
đếm người/vật từ kết quả YOLO, xếp hạng ảnh đông nhất, chuẩn hoá & so khớp đáp án.

Dùng chung cho app.py (tab ❓ QA) và bench/qa_bench.py (để số đo phản ánh đúng thứ người dùng chạy).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- loại câu hỏi
# (loại, regex trên câu hỏi đã viết thường, gợi ý cách làm)
QTYPES = [
    ("people_distinct", r"^(?!.*\b(khi|lúc|trong cảnh|trong khung|trong ảnh|đang)\b).*(bao nhiêu|mấy) người",
     "Đếm số người KHÁC NHAU trong toàn bộ dữ liệu → bấm **👥 Tự đếm người khác nhau**. Máy gom ảnh của cùng 1 "
     "người thành nhóm, (nếu có thuộc tính) cho VLM kiểm tra từng nhóm, rồi đưa ra con số. Xem lưới ảnh đại diện: "
     "mỗi ảnh = 1 người theo máy; thấy 2 ảnh là cùng 1 người thì trừ đi, thấy ảnh sai thuộc tính thì trừ đi."),
    ("max_count", r"(nhiều|đông)( \w+){0,2} nhất|tối đa|most|maximum",
     "Đếm lớn nhất: chọn lớp cần đếm → **📈 Ảnh có nhiều … nhất** (phạm vi *Toàn bộ dữ liệu* hoặc lọc giờ) → "
     "mở vài ảnh đầu, đếm lại bằng mắt (YOLO hay đếm THIẾU người bị che) và so các khung lân cận."),
    ("count", r"bao nhiêu|mấy (người|cái|chiếc|quả|ly|cốc|đĩa|ghế|chai|con)|how many|number of",
     "Đếm trong 1 cảnh: **🔎 Tìm cảnh** → bấm đúng ảnh của cảnh đó → số đếm YOLO + khung hiện bên phải, kèm số ở "
     "±3 khung lân cận → đếm lại bằng mắt. Đừng dùng 📈 cho câu này (ảnh đông nhất chưa chắc là cảnh được hỏi). "
     "Vật ngoài 80 lớp COCO (đèn, dứa…) phải đếm bằng mắt / hỏi VLM."),
    ("time", r"mấy giờ|giờ nào|lúc nào|khi nào|thời điểm|what time|when",
     "Thời gian: tên ảnh là GIỜ_frame (vd 13_2481 → giờ 13). Tìm cảnh rồi đọc giờ ở ô thông tin ảnh."),
    ("color", r"màu gì|màu nào|màu sắc|what colou?r",
     "Màu: tìm cảnh → phóng to ảnh → hỏi VLM với 1–3 ảnh rõ nhất. Đáp án 1 từ (vd: đỏ)."),
    ("text", r"chữ gì|dòng chữ|ghi gì|viết gì|hãng nào|thương hiệu|nhãn hiệu|what (does it|is) (say|written)|brand",
     "Chữ/nhãn hiệu: chọn ảnh chữ to nhất, phóng to; VLM 3B đọc chữ nhỏ kém → tự đọc lại."),
    ("action", r"đang làm gì|làm gì|hành động|what is .* doing|doing",
     "Hành động: xem dải khung lân cận (hành động diễn ra theo thời gian), hỏi VLM với 3 ảnh liên tiếp."),
    ("holding", r"(cầm|bưng|xách|mang|ôm|giữ|đưa)( \w+){0,3} (gì|cái gì|thứ gì|vật gì)|holding|carrying",
     "Đang cầm gì: tìm cảnh → bấm ảnh → **👥 Hỏi VLM từng người** (cắt riêng từng người, phóng to tay cầm — rõ hơn "
     "hỏi cả khung). Chỉ hỏi vài người → gõ số người (theo số trên khung). Kiểm tra lại ở 2–3 khung lân cận vì tay hay bị che."),
    ("food", r"món (gì|nào)|ăn gì|uống gì|nấu (gì|món)|đồ ăn|thức ăn|đồ uống|what (food|dish|drink)|cooking",
     "Món ăn / đồ uống: tìm cảnh có nồi, chảo, đĩa → chọn ảnh gần nhất → hỏi VLM với 3 khung liên tiếp; "
     "hỏi từng người nếu là đồ trên tay. Đáp án tên chung (mì, cơm, salad, trà…)."),
    ("where", r"ở đâu|chỗ nào|vị trí nào|nơi nào|đặt ở|để ở|where",
     "Vị trí: tìm cảnh → nhìn ảnh lớn; đáp án là tên vật mốc trong bếp: đảo bếp, bồn rửa, bếp nấu, tủ lạnh, "
     "bàn ăn, sofa, cửa sổ, lò nướng, sàn nhà."),
    ("who", r"^ai\b|\bai (đang|đã|là|mặc)|người nào|who",
     "Ai: model không biết tên người → đáp án nên là đặc điểm nhìn thấy (áo, tóc, kính). Dùng tab 👥 Người để tìm "
     "mọi lần xuất hiện của người đó, rồi hỏi VLM 'người này mặc gì'."),
    ("object", r"mở (cái )?gì|cái gì|vật gì|đồ gì|thứ gì|có (gì|những gì)|what object|what is (on|in)",
     "Vật thể: tìm cảnh → chọn lớp ở ô 'Đếm gì' để xem YOLO thấy gì → hỏi VLM (ảnh / từng người). "
     "Đáp án là danh từ ngắn (vd: cốc)."),
    ("yesno", r"có .+ không\??$|phải không|đúng không|^(is|are|does|do|did|was|were) ",
     "Có/không: kiểm tra trên nhiều khung lân cận trước khi trả lời. Đáp án: có / không."),
]
HINT_OTHER = "Tìm đúng cảnh trước, rồi hỏi VLM với 1–3 ảnh rõ nhất; đáp án ≤ 5 từ."
LABEL = {"people_distinct": "đếm số người khác nhau (cả dữ liệu)", "holding": "đang cầm gì", "food": "món ăn / đồ uống", "where": "vị trí", "who": "ai",
         "max_count": "đếm lớn nhất", "count": "đếm số lượng", "time": "thời gian", "color": "màu sắc", "text": "đọc chữ / nhãn hiệu",
         "action": "hành động", "object": "vật thể", "yesno": "có / không", "other": "khác"}


_MULTI = r"mấy (ông|bà|anh|chị|người|bạn)|những người|mọi người|các (ông|bà|anh|chị|bạn|người)|\bhọ\b|" \
         r"cả (hai|ba|bốn)|(hai|ba|bốn|2|3|4) người|these|those|they|people"


def nfc(s: str) -> str:
    """Bàn phím macOS / một số bộ gõ tạo chữ Việt dạng TÁCH dấu (NFD) -> regex & so khớp hỏng. Luôn đưa về NFC."""
    return unicodedata.normalize("NFC", s or "")


def is_multi(question: str) -> bool:
    """Câu hỏi về NHIỀU người ('mấy ông này', 'những người', 'họ'...)."""
    return bool(re.search(_MULTI, nfc(question).lower()))


def classify(question: str) -> tuple[str, str]:
    q = nfc(question).strip().lower()
    for t, pat, hint in QTYPES:
        if re.search(pat, q):
            if re.search(_MULTI, q) and t not in ("count", "max_count"):
                hint += (" · Câu hỏi về NHIỀU người: dùng **👥 Hỏi VLM từng người**, rồi gộp — nếu mọi người giống "
                         "nhau trả 1 từ (vd: cốc), nếu khác nhau thì liệt kê ngắn (≤ 5 từ).")
            return t, hint
    return "other", HINT_OTHER


_NONE = {"không", "không có", "không cầm gì", "không cầm", "nothing", "none", "no", "không gì", "không có gì",
         "empty", "empty hands", "nothing visible", "không rõ", "unclear", "khong cam gi"}


def aggregate(answers: list[str]) -> tuple[str, list[tuple[str, int]]]:
    """Gộp câu trả lời từng người -> (gợi ý đáp án, [(câu trả lời, số người)]). Bỏ 'không cầm gì' khi chọn gợi ý."""
    from collections import Counter

    cnt = Counter(norm_answer(a) for a in answers if norm_answer(a))
    ranked = cnt.most_common()
    real = [(a, n) for a, n in ranked if a not in _NONE and strip_accents(a) not in {strip_accents(x) for x in _NONE}]
    return (real[0][0] if real else (ranked[0][0] if ranked else "")), ranked


# ------------------------------------------------- tách mô tả cảnh khỏi câu hỏi
_LEAD = r"^(trong (cảnh|khung hình|ảnh)( mà| khi)?|khi|lúc|vào lúc|tại thời điểm)\s+"
# Chỉ bỏ TỪ ĐỂ HỎI, giữ mọi chi tiết còn lại kể cả phần đứng SAU từ để hỏi. Bản cũ cắt từ chữ "bao nhiêu" tới hết câu nên đề thi
# "Tổng cộng bao nhiêu lát bánh mì được nướng…" chỉ còn "Tổng cộng" (30/12, docs/nang_cap_dot4.md mục 3).
_ASK = [
    (r"\bhow many\b", ""),
    (r"^((xin|cho)\s+)?hỏi\s*:?\s+((rằng|xem|là)\s+)?|\s*[,.;]\s*((xin|cho)\s+)?hỏi\b.*$", ""),
    (r"\b(trong\s+)?(suốt\s+)?(cả|suốt)\s+(một\s+)?ngày(\s+hôm\s+(đó|ấy|nay))?\b|\btrong\s+ngày(\s+hôm\s+(đó|ấy))?\b|\bngày\s+hôm\s+(đó|ấy)\b", ""),
    (r"\b(tổng\s+cộng|tổng\s+số|tất\s+cả)\b", ""),
    (r"\b(xuất hiện\s+)?(trong video\s+)?(vào\s+)?(lúc\s+)?(mấy giờ|giờ nào|khi nào|lúc nào)\b", ""),
    # "Khi người đàn ông X mở tủ lạnh, có bao nhiêu người trong bếp?": vế trước đã tả cảnh có người thì bỏ hẳn vế hỏi
    (r"^(.*?\b(?:người|ông|bà|anh|chị|cô)\b.*?)\s*,?\s*\b(thì\s+)?(có\s+)?(bao nhiêu|mấy) người\s+(ở\s+)?trong\s+(bếp|khung hình|ảnh|cảnh)$", r"\1"),
    (r",?\s*\b(thì\s+)?((có|là)\s+)?(bao nhiêu|mấy)\b", ""),
    (r"\b(món|vật|cái|chiếc|thứ|đồ|loại)\s+(gì|nào)\b", r"\1"),
    (r"\s*\b((có|là)\s+)?(màu\s+sắc|màu|dòng\s+chữ|chữ|của\s+hãng|hãng|thương\s+hiệu|nhãn\s+hiệu)\s+(gì|nào)\b", ""),
    (r"\s*\b(được\s+)?(đặt|để|treo|vắt)?\s*ở\s+(đâu|chỗ nào|vị trí nào|nơi nào)\b", ""),
    (r"\s*\b((đang\s+)?(làm|ghi|viết|hiển\s+thị)|là|có)?\s*(những\s+)?gì\b", ""),
    (r"\s+có\s+([^,]{1,40}?)\s+không$", r" \1"),
    (r"\s+(vật|cái|chiếc|thứ|đồ|loại|là)$", ""),
]


def scene_query(question: str) -> str:
    """Bỏ từ để hỏi, giữ phần mô tả cảnh để đưa vào ô tìm ảnh. Heuristic: luôn xem lại trước khi bấm Tìm."""
    q = re.sub(r"\s+", " ", nfc(question)).strip(" ?.!")
    # "Buổi tối, khi X, ..." -> "buổi tối X, ..."
    q = re.sub(r"^(buổi (sáng|trưa|chiều|tối)),?\s*(khi|lúc)\s+", r"\1 ", q, flags=re.I)
    q = re.sub(_LEAD, "", q, flags=re.I)
    q = re.sub(r"^ai\s+(là\s+người\s+)?", "người ", q, flags=re.I)                      # "Ai đang rửa bát" -> "người đang rửa bát"
    q = re.sub(r"^mấy (ông|anh|chú|bác)( này| đó| kia)?", r"những người đàn ông", q, flags=re.I)
    q = re.sub(r"^mấy (bà|chị|cô)( này| đó| kia)?", r"những người phụ nữ", q, flags=re.I)
    for pat, rep in _ASK:
        q = re.sub(pat, rep, q, flags=re.I)
    q = re.sub(r"\s+", " ", re.sub(r"\s+([,.;)])", r"\1", q)).strip(" ,.;?")
    return q or re.sub(r"\s+", " ", nfc(question)).strip(" ?.!")  # câu chỉ toàn từ để hỏi -> giữ nguyên, đừng để ô tìm trống


def people_attr(question: str) -> str:
    """'Có bao nhiêu người đeo camera trên đầu?' -> 'đeo camera trên đầu' (rỗng = đếm mọi người)."""
    q = re.sub(r"\s+", " ", nfc(question).strip().lower()).strip(" ?.")
    q = re.sub(r"^(trong (toàn bộ |cả )?(dữ liệu|bộ dữ liệu|video|các video),?\s*)", "", q)
    q = re.sub(r"^.*?(có )?(bao nhiêu|mấy) người( khác nhau)?\s*", "", q)
    q = re.sub(r"\s*(khác nhau|xuất hiện|trong (toàn bộ |cả )?(dữ liệu|bộ dữ liệu|video|bếp|các video)).*$", "", q)
    q = re.sub(r"^(mà|có|đã|là)\s+", "", q)
    if re.match(r"^(trong|ở|tại|vào|suốt)\b", q):  # "trong buổi thu hình", "ở trong bếp" = bối cảnh, không phải thuộc tính
        return ""
    return q.strip(" ,?")


# danh từ tiếng Việt / Anh -> lớp COCO mà YOLO đếm được (thứ tự: cụm dài trước)
_COCO_VI = [("tủ lạnh", "refrigerator"), ("bồn rửa", "sink"), ("lò vi sóng", "microwave"), ("lò nướng", "oven"),
            ("máy nướng bánh", "toaster"), ("điện thoại", "cell phone"), ("máy tính", "laptop"), ("bình hoa", "vase"),
            ("chậu cây", "potted plant"), ("cây cảnh", "potted plant"), ("sofa", "couch"), ("ghế sofa", "couch"),
            ("bàn ăn", "dining table"), ("đồng hồ", "clock"), ("ly rượu", "wine glass"), ("cốc", "cup"), ("ly", "cup"),
            ("tách", "cup"), ("chai", "bottle"), ("bình", "bottle"), ("ghế", "chair"), ("bát", "bowl"), ("tô", "bowl"),
            ("dao", "knife"), ("nĩa", "fork"), ("dĩa ăn", "fork"), ("thìa", "spoon"), ("muỗng", "spoon"),
            ("chuối", "banana"), ("quả cam", "orange"), ("táo", "apple"), ("sách", "book"), ("kéo", "scissors"),
            ("túi", "handbag"), ("ba lô", "backpack"), ("người", "person")]


def count_target(question: str) -> str | None:
    """Câu đếm -> lớp COCO cần đếm ('person', 'cup'...). None = vật ngoài COCO (đèn, dứa...) -> phải hỏi VLM."""
    q = nfc(question).lower()
    m = re.search(r"(bao nhiêu|mấy)\s+(.*)", q)
    tail = m.group(2) if m else q
    for vi, en in _COCO_VI:
        if re.search(rf"(^|\s|chiếc |cái |quả |con ){re.escape(vi)}(\s|$|\?|,)", tail):
            return en
    for en in sorted({e for _, e in _COCO_VI}, key=len, reverse=True):
        if en in tail:
            return en
    return None


# ------------------------------------------------------------ chuẩn hoá đáp án
_NUM = {"không": 0, "một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8,
        "chín": 9, "mười": 10, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_UNITS = r"\b(người|chiếc|cái|quả|trái|con|chai|ly|cốc|đĩa|màu|people|persons?|pieces?)\b"


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm_answer(s: str) -> str:
    s = nfc(s).lower().strip()
    s = re.sub(r"[\"'“”.,!?;:()\[\]]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_number(s: str) -> int | None:
    s = norm_answer(s)
    m = re.search(r"\b(\d+)\b", s)
    if m:
        return int(m.group(1))
    for w in s.split():
        if w in _NUM:
            return _NUM[w]
    return None


def is_match(pred: str, accept: list[str], qtype: str = "") -> bool:
    """Đúng nếu (a) câu hỏi đếm/giờ: số đầu tiên trong pred = số trong đáp án; hoặc
    (b) pred (đã chuẩn hoá, bỏ dấu) == một đáp án chấp nhận, hoặc chứa nguyên cụm đáp án đó.
    (b) hơi dễ dãi với câu VLM trả lời dài — bench báo riêng tỉ lệ 'đúng nguyên văn ≤5 từ'."""
    p = norm_answer(pred)
    if not p:
        return False
    if qtype in ("count", "max_count", "people_distinct", "count_people", "count_object", "time"):
        pn = to_number(p)
        golds = {to_number(a) for a in accept} - {None}
        if golds:
            return pn in golds
    pa = strip_accents(p)
    for a in accept:
        a2 = strip_accents(norm_answer(a))
        if not a2:
            continue
        if pa == a2 or re.search(rf"(^|\s){re.escape(a2)}($|\s)", pa):
            return True
    return False


def strict_ok(pred: str, accept: list[str], qtype: str = "", max_words: int = 5) -> bool:
    """Đúng VÀ nộp được nguyên văn (≤ max_words từ) — giống điều kiện thật khi bấm Nộp QA."""
    return is_match(pred, accept, qtype) and 0 < len(norm_answer(pred).split()) <= max_words


# ------------------------------------------------------------------- đếm (YOLO)
def person_boxes(det: pd.DataFrame, row: int, conf: float = 0.3) -> list[tuple[float, float, float, float]]:
    """Khung người của 1 ảnh, ĐÚNG thứ tự đánh số trên ảnh có khung (ObjectIndex.annotate với lớp person)."""
    g = det[(det.row == row) & (det.conf >= conf) & (det.name == "person")]
    return [(r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()]


def count_in_row(det: pd.DataFrame, row: int, name: str = "person", conf: float = 0.3) -> int:
    g = det[(det.row == row) & (det.conf >= conf)]
    return int((g.name == name).sum())


def counts_table(det: pd.DataFrame, name: str, conf: float) -> pd.Series:
    """Số đối tượng 'name' trên mỗi ảnh (chỉ những ảnh có >= 1)."""
    g = det[(det.name == name) & (det.conf >= conf)]
    return g.groupby("row").size()


def most_crowded(det: pd.DataFrame, name: str, conf: float, rows_allowed: np.ndarray | None = None,
                 top: int = 30) -> list[tuple[int, int]]:
    """Các ảnh có nhiều 'name' nhất (toàn bộ dữ liệu hoặc trong rows_allowed). Trả [(row, số lượng)]."""
    s = counts_table(det, name, conf)
    if rows_allowed is not None:
        s = s[s.index.isin(rows_allowed)]
    s = s.sort_values(ascending=False, kind="stable")
    return [(int(r), int(c)) for r, c in s.head(top).items()]


def neighbor_counts(det: pd.DataFrame, engine, row: int, name: str, conf: float, n: int = 3) -> list[tuple[int, int]]:
    """Số lượng trên ảnh đang chọn và n ảnh liền trước/sau trong cùng video (người hay bị che ở 1 khung)."""
    rows = engine.neighbors(row, n) if n else [row]
    if row not in rows:
        rows = sorted(set(rows) | {row}, key=lambda r: engine.frame[r])
    return [(int(r), count_in_row(det, r, name, conf)) for r in rows]
