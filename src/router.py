"""Bộ điều phối MỨC 0 (luật, không model): đọc câu gợi ý -> "kế hoạch" mà người dùng/app có thể làm theo.

Ý tưởng lấy từ bài giảng (Buổi 2 tr.42, Buổi 5 tr.58 MemoriEase, Tuần 8 tr.19, Tuần 9 tr.29): tách câu tự nhiên thành
bộ lọc/hành động có cấu trúc. Mức 0 chỉ dùng regex — chạy tức thì, kiểm thử được, KHÔNG tự nộp, KHÔNG đổi điểm tìm kiếm:
app chỉ hiện gợi ý ở dòng trạng thái (và có nút điền sẵn ô chuỗi). docs/doi_chieu_bai_giang.md mục 3 mô tả mức 1 (SLM điền JSON).

Plan gồm:
- hours / people: đã có sẵn ở app (src/timehint.py); chép vào kế hoạch cho đủ bộ, không nhắc lại ở notes().
- events + gaps: "A. Sau đó B." -> [A, B] + cụm nối; "Trước đó C" xếp lên trước. Câu chỉ nói giờ ("Lúc đó là vào buổi tối") tách
  riêng vào time_text (giờ áp cho cả chuỗi ở app, nên nút điền chuỗi gắn lại vào sự kiện cuối).
- position: 'first' / 'last' khi câu nói "ảnh đầu tiên / tấm hình cuối cùng" (đáp án chỉ 1 ảnh: KIS08, KIS13, KIS15).
- negation: "1 mình", "không có ai" — CLIP không hiểu phủ định (B5 tr.38). Cố ý hẹp: 'không' trần ('khi không có gì để chiếu') KHÔNG tính.
- names: tên riêng (bản dịch tiếng Anh đã đổi thành 'a person' ở translate.GLOSSARY; câu tiếng Việt đưa cho SigLIP2 vẫn còn tên).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .timehint import hour_label, mentioned_count, parse_hours
from .translate import PERSON_NAMES, split_sentences

_NOUN = r"(?:ảnh|hình|tấm|bức|frame|khung hình|image|photo|picture|shot)"
_LAST = re.compile(
    rf"{_NOUN}(?:\s+\w+){{0,2}}?\s+(?:cuối cùng|sau cùng|last|final)\b"
    rf"|{_NOUN}\s+cuối\b(?!\s+(?:xuống|người|đầu))"          # 'tấm cuối còn đĩa cheese'; 'cuối xuống' là gõ sai 'cúi xuống'
    rf"|\b(?:last|final)\s+{_NOUN}")
_FIRST = re.compile(rf"{_NOUN}(?:\s+\w+){{0,2}}?\s+(?:đầu tiên|first)\b|\b(?:first)\s+{_NOUN}")
_NEG = re.compile(r"\b(?:một|1)\s+mình\b|không\s+có\s+(?:ai|người\s+nào)\b|\bkhông\s+ai\b|\balone\b|\bby\s+(?:him|her)self\b")
_NAME = re.compile(rf"(?:(?:thầy|thày|cô|anh|chị|ông|bà)\s+)?\b(?:{PERSON_NAMES})\b", re.IGNORECASE)

# cụm nối ở ĐẦU câu -> cụm chuẩn trong chain.GAP_PHRASE_TABLE ('' = để mặc định "cách nhau tối đa")
_AFTER = [(re.compile(rf"^(?:và\s+)?{p}\b[\s,;:-]*(?:thì\s+)?", re.IGNORECASE), canon) for p, canon in (
    ("ngay sau đó", "ngay sau đó"), ("ngay sau", "ngay sau đó"), ("một lúc sau", "một lúc sau"), ("lát sau", "lát sau"),
    ("sau đó", "sau đó"), ("tiếp theo", "sau đó"), ("tiếp đến", "sau đó"), ("rồi", "rồi"), ("after that", "sau đó"))]
_BEFORE = re.compile(r"^(?:và\s+)?(?:trước đó|trước khi đó|before that|earlier)\b[\s,;:-]*(?:thì\s+)?", re.IGNORECASE)
_MID_CUE = re.compile(r"[,;]\s*(?=(?:ngay sau đó|một lúc sau|lát sau|sau đó)\b)", re.IGNORECASE)  # 'A, sau đó B' -> tách tại dấu phẩy
_TIME_LEAD = re.compile(r"^(?:lúc đó|đó là|đó|có thể tìm thấy|khoảng|vào|thời điểm|ảnh này chụp)\b", re.IGNORECASE)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def _is_time_sentence(s: str) -> bool:
    """'Lúc đó là vào buổi tối' / 'Đó là vào bữa sáng' — chỉ nói giờ, không tả cảnh."""
    return bool(_TIME_LEAD.match(s.strip().lower())) and len(s.split()) <= 12 and bool(parse_hours(s)[0])


@dataclass
class Plan:
    text: str = ""
    hours: list[int] = field(default_factory=list)
    hour_cues: list[str] = field(default_factory=list)
    people: int | None = None
    negation: list[str] = field(default_factory=list)
    position: str | None = None            # 'first' | 'last' | None
    position_cue: str = ""
    names: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)   # >= 2 phần tử khi có cụm 'sau đó/trước đó'; còn lại []
    gaps: list[str] = field(default_factory=list)     # len(events) - 1 cụm nối chuẩn ('' = mặc định)
    time_text: str = ""

    @property
    def is_chain(self) -> bool:
        return len(self.events) >= 2

    def event_texts(self) -> list[str]:
        """Các sự kiện đã tách, KHÔNG kèm cụm nối (cụm nối ở self.gaps). Câu chỉ nói giờ gắn vào sự kiện cuối
        (giống chain_boxes). Không phải chuỗi -> [câu gốc]."""
        if not self.is_chain:
            return [self.text]
        ev = list(self.events)
        if self.time_text:
            ev[-1] = f"{ev[-1]} {self.time_text}".strip()
        return ev

    def chain_boxes(self) -> tuple[str, str]:
        """-> (nội dung ô truy vấn = sự kiện 1, nội dung ô 'SAU đó' = các sự kiện còn lại, mỗi dòng 'cụm nối, câu').
        Câu chỉ nói giờ gắn vào sự kiện cuối để app vẫn đọc được giờ (giờ áp cho cả chuỗi)."""
        if not self.is_chain:
            return self.text, ""
        ev = list(self.events)
        if self.time_text:
            ev[-1] = f"{ev[-1]} {self.time_text}".strip()
        lines = [f"{g}, {e}" if g else e for g, e in zip(self.gaps, ev[1:])]
        return ev[0], "\n".join(lines)

    def summary(self) -> dict:
        """Gọn, để ghi vào query_log.jsonl (phân tích sau)."""
        return {k: v for k, v in {
            "chain": len(self.events) if self.is_chain else 0, "position": self.position,
            "negation": self.negation, "names": self.names, "people": self.people}.items() if v}

    def notes(self, skip_chain: bool = False) -> str:
        """Dòng gợi ý hiện ở trạng thái tìm kiếm. Giờ và số người đã có ghi chú riêng ở app nên không lặp lại.
        skip_chain: đang ở chế độ tìm chuỗi rồi thì khỏi gợi ý chuỗi nữa."""
        out = []
        if self.is_chain and not skip_chain:
            ev = " → ".join(f"E{i + 1}: {e[:48]}{'…' if len(e) > 48 else ''}" for i, e in enumerate(self.events))
            out.append(f" 🧭 Câu có cụm nối thời gian → có thể là CHUỖI {len(self.events)} sự kiện ({ev}). "
                       f"Bấm '🔗 Tìm chuỗi theo gợi ý' để thử (không đổi kết quả tìm thường).")
        if self.position:
            which, btn = ("CUỐI", "Cuối đoạn khớp ↦") if self.position == "last" else ("ĐẦU", "↤ Đầu đoạn khớp")
            out.append(f" 🧭 Câu hỏi ảnh {which} của sự kiện ('{self.position_cue}', đáp án thường chỉ 1 ảnh) → "
                       f"chọn ảnh đúng sự kiện rồi bấm '{btn}'.")
        if self.negation:
            out.append(f" 🧭 Có phủ định ('{self.negation[0]}') — model ảnh không hiểu 'không/một mình' → "
                       f"thử ô '👤 Số người' = 1-2 hoặc loại ảnh đông người bằng 👎.")
        return "".join(out)


def _split_events(text: str) -> tuple[list[str], list[str], str]:
    """-> (events, gaps, time_text). events chỉ có >= 2 phần tử khi thấy cụm nối ở đầu câu / sau dấu phẩy."""
    sents = []
    for s in split_sentences(_nfc(text)):
        sents += [p.strip() for p in _MID_CUE.split(s) if p.strip()]
    events: list[list[str]] = []
    gap_before: list[str] = []    # gap_before[i] = cụm nối giữa events[i-1] và events[i] (phần tử 0 không dùng)
    time_parts: list[str] = []
    cur = -1                      # sự kiện đang mở: câu thường tiếp theo được nối vào đó
    cued = False
    for s in sents:
        if _is_time_sentence(s):
            time_parts.append(s)
            continue
        m_before = _BEFORE.match(s)
        m_after = next(((m, canon) for rx, canon in _AFTER if (m := rx.match(s)) and s[m.end():].strip()), None)
        if m_before and s[m_before.end():].strip():
            cued = True
            body = s[m_before.end():].strip()
            if events:                    # 'Trước đó …': xếp LIỀN TRƯỚC sự kiện đang mở -> [trước đó] rồi [sự kiện đó]
                cur = max(cur, 0)
                gap_before.insert(cur, gap_before[cur])
                gap_before[cur + 1] = ""
                events.insert(cur, [body])
            else:
                events.append([body])
                gap_before.append("")
                cur = 0
            continue
        if m_after and events:
            cued = True
            events.append([s[m_after[0].end():].strip()])
            gap_before.append(m_after[1])
            cur = len(events) - 1
            continue
        if events:
            events[cur].append(s)
        else:
            events.append([s])
            gap_before.append("")
            cur = 0
    if not cued or len(events) < 2:
        return [], [], " ".join(time_parts)
    return [" ".join(e) for e in events], gap_before[1:], " ".join(time_parts)


def plan(text: str) -> Plan:
    """Đọc 1 câu (đã nối các gợi ý) -> Plan. Không dùng model; chỉ regex."""
    t = _nfc(text).strip()
    p = Plan(text=t)
    if not t:
        return p
    p.hours, p.hour_cues = parse_hours(t)
    p.people = mentioned_count(t)
    low = t.lower()
    m = _LAST.search(low)
    if m:
        p.position, p.position_cue = "last", m.group(0)
    else:
        m = _FIRST.search(low)
        if m:
            p.position, p.position_cue = "first", m.group(0)
    p.negation = [m.group(0) for m in _NEG.finditer(low)]
    p.names = list(dict.fromkeys(m.group(0).strip() for m in _NAME.finditer(t)))
    p.events, p.gaps, p.time_text = _split_events(t)
    return p


def hours_note(p: Plan) -> str:
    return hour_label(p.hours)
