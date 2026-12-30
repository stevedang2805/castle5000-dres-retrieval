"""Chia nhau 1 GPU nhỏ giữa các model nặng TUỲ CHỌN: Qwen embedding (~3,4 GB), reranker (~4,3 GB), VLM hỏi đáp (~7,5 GB).

T4 (15 GB) còn phải chứa 2 model câu SigLIP2 + DFN (~4 GB) nên không giữ nổi cả ba. Model nào sắp nạp mà thiếu chỗ thì các
model nặng khác bị xoá khỏi GPU, lần dùng sau tự nạp lại từ ổ đĩa (~10-40 giây). GPU lớn (L4, A100) đủ chỗ thì không ai phải nhường.
KHÔNG đẩy tạm model về RAM: máy Colab chỉ có ~12 GB RAM, đầy RAM là treo cả máy (đã gặp 28/12).
"""
from __future__ import annotations

import gc
import threading

LOCK = threading.RLock()  # nạp / bỏ model và chạy model nặng: lần lượt từng việc
_LOADED: list = []


def free_gb() -> float:
    """VRAM còn trống (tính cả phần PyTorch đang giữ mà chưa dùng). Không có GPU -> vô hạn, tức là không phải nhường ai."""
    import torch

    if not torch.cuda.is_available():
        return float("inf")
    free, _ = torch.cuda.mem_get_info()
    return (free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30


def trim_ram():
    """Trả cho hệ điều hành phần RAM Python/PyTorch đã giải phóng mà glibc còn giữ (vd bản checkpoint fp32 lúc nạp CLIP lên
    GPU). Không gọi thì máy Colab 12,7 GB đầy RAM khi nạp thêm reranker dù model cũ đã nằm hết trên GPU. Chỉ có tác dụng trên Linux."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _empty():
    trim_ram()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def make_room(me, need_gb: float) -> list:
    """Gọi khi đang giữ LOCK, ngay trước khi nạp `me`: bỏ lần lượt các model nặng khác cho tới khi còn đủ `need_gb`."""
    out = []
    trim_ram()
    for m in [x for x in _LOADED if x is not me]:
        if free_gb() >= need_gb:
            break
        with m.busy:  # đợi lượt chạy dở của model đó xong
            m.unload()
        _LOADED.remove(m)
        _empty()
        out.append(m)
        print(f"[gpu] nhường chỗ: bỏ {m.name} khỏi GPU, còn trống {free_gb():.1f} GB")
    return out


def loaded(me):
    """Ghi nhận `me` đang nằm trên GPU. Mỗi model cần có: name, busy (khoá khi chạy), unload()."""
    if me not in _LOADED:
        _LOADED.append(me)
