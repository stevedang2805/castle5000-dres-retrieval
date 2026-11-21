"""Dịch truy vấn Việt -> Anh.

Thứ tự: Google Translate (deep-translator, có timeout) -> model offline Helsinki-NLP/opus-mt-vi-en.
- Chỉ cache bản dịch THÀNH CÔNG (bản cũ cache cả lỗi -> câu đó không bao giờ dịch lại được).
- Google lỗi thì tạm tắt Google 10 phút, dùng thẳng model offline cho nhanh.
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
OFFLINE_MODEL = "Helsinki-NLP/opus-mt-vi-en"
GOOGLE_TIMEOUT = 4.0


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
    errors = []
    if BACKEND in ("auto", "google") and time.time() >= _google_off_until:
        try:
            res = (_pool.submit(_google, text).result(timeout=GOOGLE_TIMEOUT), "google")
            _cache[text] = res
            return res
        except Exception as e:
            errors.append(f"google: {type(e).__name__}: {e}")
            _google_off_until = time.time() + 600
    if BACKEND in ("auto", "offline"):
        try:
            res = (_offline(text), "offline")
            _cache[text] = res
            return res
        except Exception as e:
            errors.append(f"offline: {type(e).__name__}: {e}")
    print("[translate] lỗi, dùng câu gốc:", " | ".join(errors))
    return text, "lỗi"


def vi2en(text: str) -> str:
    return translate(text)[0]
