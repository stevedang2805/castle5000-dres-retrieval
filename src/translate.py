"""Dịch truy vấn Việt -> Anh.

Thứ tự: Google Translate (deep-translator, có timeout) -> model offline Helsinki-NLP/opus-mt-vi-en.
- Chỉ cache bản dịch THÀNH CÔNG (bản cũ cache cả lỗi -> câu đó không bao giờ dịch lại được).
- Google lỗi thì tạm tắt Google 10 phút, dùng thẳng model offline cho nhanh.

Sửa các lỗi thấy trong buổi thi 1/12 (nhật ký query_log.jsonl):
  'trái thơm' -> chuỗi "yeah, yeah, yeah…", 'quả thơm' -> 'scented fruit', 'Thầy Linh' -> 'The priest',
  'kẻ ô' -> 'umbrella shirt', 'máy nướng bánh mì' -> 'bread-waterer', 'cắt dứa' / 'covid 19' không được dịch.
  1) GLOSSARY: đổi từ chuyên biệt của bộ dữ liệu sang tiếng Anh TRƯỚC khi dịch (từ tiếng Anh chen giữa câu
     tiếng Việt được các bộ dịch giữ nguyên).
  2) looks_bad(): bản dịch hỏng (không đổi gì, còn chữ Việt, lặp vô nghĩa, dài bất thường) bị loại -> thử nguồn kế
     tiếp; mọi nguồn hỏng thì trả 'lỗi' (app khi đó chỉ dùng SigLIP2 với câu tiếng Việt).

Sửa thêm (03/12, đo trên đề thi thật — docs/de_xuat_nang_cap.md mục 2): Google không gọi được từ Colab -> cả 120 câu
benchmark rơi về model offline opus-mt-vi-en, và model này DỊCH HỎNG cả những từ tiếng Anh GLOSSARY đã chèn sẵn vào câu
('toaster' -> 'carster', 'cutting board' -> 'plying boards', 'pineapple' -> 'batteries' — không giống Google, vốn giữ
nguyên từ tiếng Anh chen giữa câu Việt). 3) repair_glossary(): sau khi dịch, nếu thuật ngữ GLOSSARY đã chèn bị dịch hỏng
(không còn thấy trong bản dịch) thì thêm lại nguyên văn vào cuối câu — không ảnh hưởng gì vì câu chỉ để đưa vào CLIP text
encoder, không phải để người đọc. Cũng thêm `chai` (bình) -> bottle, `tóc xoăn` -> curly hair (chưa có trong bảng cũ).
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

_cache: dict[str, tuple[str, str]] = {}
_pool = ThreadPoolExecutor(max_workers=2)
_google_off_until = 0.0
_marian = None  # (tokenizer, model, device)

BACKEND = "auto"  # auto | google | offline — app.py gán theo config
OFFLINE_MODEL = "Helsinki-NLP/opus-mt-vi-en"  # config.yaml: translate_offline_model. CHỈ model họ Marian (nạp bằng
                                               # MarianMTModel); model họ khác (vd vinai-translate-vi2en-v2, MBart) cần thêm code nạp
GOOGLE_TIMEOUT = 4.0


PERSON_NAMES = "linh|kiệt|kiet|luca|tien|klaus|florian|bjorn|onanong|stevan"  # tên riêng hay gặp trong đề

# (mẫu, tiếng Anh). Thứ tự quan trọng: cụm dài trước từ ngắn. Chỉ đổi những từ mà bộ dịch tự động hay dịch sai.
GLOSSARY: list[tuple[str, str]] = [
    (rf"(?:thầy|thày|cô|anh|chị|ông|bà)\s+(?:{PERSON_NAMES})\b", "a person"),
    (r"\b(?:luca|linh|tien|klaus|florian|bjorn|onanong|stevan)\b", "a person"),  # tên riêng: model hình ảnh không biết
    (r"(?:quả|trái)\s+(?:thơm|dứa|khóm)|\b(?:dứa|khóm)\b", "pineapple"),
    (r"\b(cắt|cầm|gọt|bổ|lấy)\s+thơm\b", r"\1 pineapple"),  # 'thơm' đứng một mình thường là mùi thơm
    (r"(?:miếng|lát)\s+(?:bánh mì)(?:\s+nướng)?", "slice of toast"),
    (r"máy\s+(?:nướng|làm|nước)\s+bánh mì", "toaster"),
    (r"(?:chai|bình)\s+nước\s+(?:màu\s+)?cam", "orange juice bottle"),
    (r"(?:hộp|gói)\s+nước cam", "orange juice carton"),
    (r"(?:đĩa|dĩa)\s+(?:phô mai|pho mát|phomai|cheese)", "cheese plate"),
    (r"ấm\s+trà", "teapot"),
    (r"túi\s+trà|gói\s+trà", "tea bag box"),
    (r"(?:sọc\s+)?(?:kẻ\s+ô|caro|ca rô|sọc\s+vuông)", "checkered"),
    (r"áo\s+(?:thun|phông)", "t-shirt"),
    (r"\bthớt\b", "cutting board"),
    (r"\bchảo\b", "frying pan"),
    (r"\bchanh\b", "lemon"),
    (r"tóc\s+(?:xù|xoăn)", "curly hair"),
    (r"\bkhăn\b", "towel"),
    (r"đảo\s+bếp|bàn\s+đảo", "kitchen island"),
    (r"covid[\s-]*19", "Covid-19"),
    (r"mã\s+qr|qr\s+code", "QR code"),
    (r"đeo\s+camera\s+(?:trên\s+)?(?:trán|đầu)", "wearing a head camera"),
    (r"\b(?:chai|bình)\b", "bottle"),  # đặt SAU các mẫu 'chai/bình nước (màu) cam' ở trên (đã tiêu thụ các cụm đó)
]
_GLOSSARY_RE = [(re.compile(p, re.IGNORECASE), e) for p, e in GLOSSARY]
_VI_CHARS = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.IGNORECASE)


def apply_glossary(text: str) -> str:
    """Đổi các từ hay bị dịch sai sang tiếng Anh trước khi đưa cho bộ dịch."""
    for rx, en in _GLOSSARY_RE:
        text = rx.sub(en, text)
    return re.sub(r"\s+", " ", text).strip()


def glossary_terms_used(src: str) -> list[str]:
    """Các thuật ngữ tiếng Anh apply_glossary() đã chèn vào `src`, để kiểm/bù lại sau khi dịch (xem repair_glossary)."""
    seen: set[str] = set()
    out = []
    for _, en in GLOSSARY:
        if en in src and en not in seen:
            seen.add(en)
            out.append(en)
    return out


def repair_glossary(out: str, terms: list[str]) -> str:
    """Thêm lại thuật ngữ GLOSSARY nếu bộ dịch làm hỏng nó trong bản dịch (vd model offline: 'toaster' -> 'carster')."""
    missing = [t for t in terms if t.lower() not in out.lower()]
    return f"{out} {' '.join(missing)}".strip() if missing else out


def looks_bad(src: str, out: str) -> bool:
    """Bản dịch không dùng được: rỗng, còn nguyên chữ Việt, lặp vô nghĩa ('yeah, yeah, …'), dài bất thường."""
    out = (out or "").strip()
    if not out:
        return True
    if out.lower() == (src or "").strip().lower() and _VI_CHARS.search(src or ""):
        return True  # không dịch gì
    if len(_VI_CHARS.findall(out)) >= 3:  # còn nhiều chữ có dấu tiếng Việt
        return True
    words = re.findall(r"[a-zA-Z']+", out.lower())
    if len(words) >= 8 and len(set(words)) / len(words) < 0.3:
        return True  # lặp: 'yeah yeah yeah …'
    return len(out) > 4 * max(len(src or ""), 20)


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?;])\s+|\n+", text) if p.strip()]


def _google(text: str) -> str:
    from deep_translator import GoogleTranslator

    out = GoogleTranslator(source="vi", target="en").translate(text)
    if not out:
        raise RuntimeError("Google trả về rỗng")
    return out


def _load_marian():
    global _marian
    if _marian is None:
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = MarianTokenizer.from_pretrained(OFFLINE_MODEL)
        model = MarianMTModel.from_pretrained(OFFLINE_MODEL).to(dev).eval()
        _marian = (tok, model, dev)
        print(f"[translate] đã tải {OFFLINE_MODEL} ({dev})")
    return _marian


def _offline(text: str) -> str:
    import torch

    tok, model, dev = _load_marian()
    sents = split_sentences(text) or [text]  # dịch từng câu cho chính xác
    batch = tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=256, num_beams=4)
    return " ".join(tok.batch_decode(out, skip_special_tokens=True))


def preload_offline():
    try:
        _load_marian()
    except Exception as e:
        print("[translate] không tải được model offline:", e)


def translate(text: str) -> tuple[str, str]:
    """Trả về (câu tiếng Anh, nguồn). nguồn = 'google' | 'offline' | 'lỗi' (khi đó trả câu gốc)."""
    global _google_off_until
    text = (text or "").strip()
    if not text:
        return "", "rỗng"
    if text in _cache:
        return _cache[text]
    src = apply_glossary(text)
    terms = glossary_terms_used(src)
    errors = []
    if BACKEND in ("auto", "google") and time.time() >= _google_off_until:
        try:
            out = repair_glossary(_pool.submit(_google, src).result(timeout=GOOGLE_TIMEOUT), terms)
            if looks_bad(src, out):
                errors.append(f"google: bản dịch hỏng ({out[:60]!r})")  # không tắt Google: chỉ câu này hỏng
            else:
                _cache[text] = (out, "google")
                return _cache[text]
        except Exception as e:
            errors.append(f"google: {type(e).__name__}: {e}")
            _google_off_until = time.time() + 600
    if BACKEND in ("auto", "offline"):
        try:
            out = repair_glossary(_offline(src), terms)
            if looks_bad(src, out):
                errors.append(f"offline: bản dịch hỏng ({out[:60]!r})")
            else:
                _cache[text] = (out, "offline")
                return _cache[text]
        except Exception as e:
            errors.append(f"offline: {type(e).__name__}: {e}")
    print("[translate] lỗi, dùng câu gốc:", " | ".join(errors))
    return text, "lỗi"


def vi2en(text: str) -> str:
    return translate(text)[0]
