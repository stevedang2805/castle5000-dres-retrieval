"""Xếp lại 40 sự kiện thay vì 20 có lợi không? Tách riêng hai yếu tố: số ứng viên K và cạnh ảnh (640 so với 896 px).

Đọc bench/dot3/ (không cần GPU, ~10 giây). Trộn = điểm 896 px nếu ứng viên đã có, còn lại lấy điểm 640 px.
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

D, BETAS = ROOT / "bench/dot3", (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


def main():
    b = O.Bench()
    js = lambda f: json.loads((D / f).read_text(encoding="utf-8"))  # noqa: E731
    S = R.base_scores(b, O.Texts([D / "text_vectors.npz"]), js("translations.json")["opus"])[0]
    a, c = ([{b.pos[s]: v for s, v in sc[q["id"] + "|vi"].items()} for q in b.q]
            for sc in (js("rerank_scores_2b_vi.json"), js("rerank_scores_2b_vi_640.json")))
    x = np.array([(p[r], q[r]) for p, q in zip(a, c) for r in p.keys() & q.keys()])
    print(f"{len(x)} cặp chấm ở cả 2 cỡ ảnh: tương quan {np.corrcoef(x.T)[0, 1]:.3f}, lệch tuyệt đối trung bình {np.abs(x[:, 1] - x[:, 0]).mean():.3f}")
    lst = [R.listing(b, S, j, "ev") for j in range(len(b.q))]
    f = lambda L, K, be: np.array([R.hit(b, R.rerank(lst[j], S[:, j], L[j], K, be), q["targets"], "ev") for j, q in enumerate(b.q)])  # noqa: E731
    ref = f(a, 20, 0.6)
    print(f"MRR sự kiện dev / tune / đề thi, theo β = {BETAS}")
    for nm, L, Ks in (("896 px", a, (10, 20)), ("640 px", c, (20, 30, 40)), ("trộn", [{**q, **p} for p, q in zip(a, c)], (30, 40))):
        new = {}
        for K in Ks:
            assert all(set(l[:K]) <= y.keys() for l, y in zip(lst, L)), f"{nm} top-{K}: thiếu điểm"
            new.update({f"{nm} top-{K} β={be}": f(L, K, be) for be in BETAS})
            print(f"  {nm:<7} top-{K} | " + " | ".join("/".join(f"{np.mean(1 / new[f'{nm} top-{K} β={be}'][b.set == s]):.3f}" for s in O.SETS) for be in BETAS))
        if nm != "896 px":
            O.pick(b, ref, new, "cấu hình đang dùng (896 px, top-20, β = 0,6)")


if __name__ == "__main__":
    main()
