"""Câu ngắn có nên giảm hoặc tắt điểm ô ảnh không? Không cần GPU, ~20 giây.

    python bench/cau_ngan.py

Ở mốc gợi ý đầu của đề thi, ô ảnh làm MRR mức ảnh giảm 0,255 -> 0,234. Ngày 03/12 chưa kiểm được luật "câu ngắn thì tắt ô ảnh"
vì bộ tune không có câu ngắn; bộ dev (135 câu) có 31 câu dưới 12 từ. Chọn trên dev + tune, mỗi cảnh một phiếu; chỉ đổi nếu khoảng 90%
của mức chênh nằm trên 0 ở cả dev lẫn đề thi. Kết quả 31/12: không hơn rõ -> giữ ô ảnh 0,5 cho mọi câu (docs/nang_cap_dot4.md mục 9).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT)]

import opt_eval as O  # noqa: E402
import rerank_opt3 as R  # noqa: E402
from src.config import load_config  # noqa: E402

D = ROOT / "bench" / "dot3"
CLIP = ("siglip2", "dfn")


def main():
    b, T = O.Bench(load_config(None)), O.Texts([D / "text_vectors.npz"])
    tr = json.loads((D / "translations.json").read_text(encoding="utf-8"))["opus"]
    so_tu = np.array([len(q["vi"].split()) for q in b.q])
    tile = 0.5 * sum(b.comp(k, [T.query(k, "en" if k == "dfn" else "both", q["vi"], tr.get(q["vi"], "")) for q in b.q], tiles=True) for k in CLIP)
    dong = lambda r: " | ".join(f"{s} {np.mean(1 / r[b.set == s]):.3f}" for s in O.SETS)  # noqa: E731
    print("số câu dưới 8 / 10 / 12 / 16 từ:", {s: [int(((so_tu < n) & (b.set == s)).sum()) for n in (8, 10, 12, 16)] for s in O.SETS})
    for ten, models in (("2 mô hình (mặc định)", CLIP), ("+ Qwen embedding, chưa xếp lại", CLIP + ("qwen3vl",))):
        S = R.base_scores(b, T, tr, models)[0]
        for muc, hang in (("sự kiện", b.ev_ranks), ("ảnh", b.ranks)):
            goc, kem = hang(S), {g: hang(S - (1 - g) * tile) for g in (0.0, 0.5)}
            new = {f"dưới {n} từ, ô ảnh {0.5 * g:g}": np.where(so_tu < n, kem[g], goc) for n in (8, 10, 12, 16) for g in kem}
            print(f"\n== {ten}, MRR mức {muc}\n{'ô ảnh 0.5 cho mọi câu':<28}{dong(goc)}")
            for k, r in new.items():
                print(f"{k:<28}{dong(r)}")
            O.pick(b, goc, new, "ô ảnh 0.5 cho mọi câu")


if __name__ == "__main__":
    main()
