"""Đợt đo cuối 30/12: so từng nguồn điểm xếp lại mới với cấu hình D (reranker 2B, ảnh 896 px), mức sự kiện, chỉ cần CPU.
Luật chốt trước khi có điểm (docs/nang_cap_dot4.md mục 8): top-20, β = 0,6, không dò lại; chỉ đổi nếu khoảng 90% > 0 ở cả dev lẫn đề thi.

    python bench/dot_cuoi.py                (đọc điểm đã lưu ở bench/dot4/; thêm --anh1280 / --r8b / --vlm <file...> để dùng điểm khác)
Mỗi file: {"<câu>|vi": {"<ảnh>": điểm}}. Nguồn nào chưa chấm đủ một bộ câu thì bỏ qua bộ đó.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT)]

import opt_eval as O  # noqa: E402
import rerank_opt3 as R  # noqa: E402

K, BETA = 20, 0.6


def doc(files) -> dict:
    d: dict = {}
    for f in files:
        d.update(json.loads(Path(f).read_text(encoding="utf-8")))
    return d


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def xep(b, S, lst, nguon: list[dict], theo_logit: bool) -> np.ndarray:
    """Hạng sự kiện đúng sau khi xếp lại 20 sự kiện đầu bằng trung bình z của các nguồn điểm. Câu thiếu điểm -> nan."""
    out = []
    for j, q in enumerate(b.q):
        top, d = lst[j][:K], [n.get(q["id"] + "|vi", {}) for n in nguon]
        if any(b.stem[r] not in x for x in d for r in top):
            out.append(np.nan)
            continue
        p = [np.array([x[b.stem[r]] for r in top]) for x in d]
        f = z(sum(z(logit(x) if theo_logit else x) for x in p))
        g = (1 - BETA) * z(np.array([S[r, j] for r in top])) + BETA * f
        out.append(R.hit(b, [top[i] for i in np.argsort(-g, kind="stable")] + lst[j][K:], q["targets"], "ev"))
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anh1280", nargs="*", default=[ROOT / "bench/dot4/rerank_scores_2b_1280_vi.json"])
    ap.add_argument("--r8b", nargs="*", default=[ROOT / "bench/dot4/rerank_scores_8b_fp16_vi.json"])
    ap.add_argument("--vlm", nargs="*", default=[ROOT / "bench/dot4/vlm_qwen35_9b_co_khong_vi.json"])
    a = ap.parse_args()
    js = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))  # noqa: E731
    b = O.Bench()
    S = R.base_scores(b, O.Texts([ROOT / "bench/dot3/text_vectors.npz"]), js("bench/dot3/translations.json")["opus"])[0]
    lst = [R.listing(b, S, j, "ev") for j in range(len(b.q))]
    r2b, r8n = js("bench/dot3/rerank_scores_2b_vi.json"), js("bench/dot4/rerank_scores_8b_vi.json")
    A, B, V = doc(a.anh1280), doc(a.r8b), doc(a.vlm)
    goc = xep(b, S, lst, [r2b], False)
    thu = [("a. 2B 1280 px, xác suất  (CHÍNH)", [A], False), ("   2B 1280 px, logit", [A], True), ("   2B 896 + 1280, logit", [r2b, A], True),
           ("b. 8B không nén, logit    (CHÍNH)", [B], True), ("   8B không nén, xác suất", [B], False), ("   8B nén 4-bit, logit (đã đo)", [r8n], True),
           ("   2B 896 + 8B không nén, logit", [r2b, B], True), ("   2B 1280 + 8B không nén, logit", [A, B], True),
           ("c. 2B 896 + Qwen3.5-9B    (CHÍNH)", [r2b, V], True), ("   chỉ Qwen3.5-9B, logit", [V], True),
           ("   2B 1280 + Qwen3.5-9B, logit", [A, V], True)]

    def dong(ten, r):
        du = [s for s in O.SETS if not np.isnan(r[b.set == s]).any()]
        if not du:
            return
        s1 = " | ".join(f"{np.mean(1 / r[b.set == s]):.3f}" if s in du else "  –  " for s in O.SETS)
        s2 = "  ".join(f"{s} {d[0]:+.3f} [{d[1]:+.3f}; {d[2]:+.3f}]" for s in du if s != "tune" for d in [O.boot(b, goc, r, (s,))]) if r is not goc else ""
        print(f"{ten:<36} {s1}   {s2}", flush=True)
        if "CHÍNH" in ten and {"dev", "test"} <= set(du):
            hon = all(O.boot(b, goc, r, (s,))[1] > 0 for s in ("dev", "test"))
            print(f"{'':<36} -> {'HƠN RÕ trên cả dev lẫn đề thi: nên đổi' if hon else 'chưa hơn rõ trên cả hai bộ: giữ cấu hình D'}")

    print("MRR mức sự kiện: " + " | ".join(O.SETS) + "   (chênh so với D và khoảng 90%)")
    dong("D: 2B 896 px, xác suất (đang dùng)", goc)
    for ten, ng, lo in thu:
        if all(ng):
            dong(ten, xep(b, S, lst, ng, lo))


if __name__ == "__main__":
    main()
