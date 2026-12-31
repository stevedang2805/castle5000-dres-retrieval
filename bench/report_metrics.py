"""Các độ đo của môn học (Buổi 6 — IR Evaluation) cho Bảng 9 của báo cáo: P@10, MAP, nDCG@10, RBP, cùng R@k, MRR và độ trễ.

Chạy trên máy, không cần GPU (vector câu lấy từ text_cache_v2.npz):

    python bench/report_metrics.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz

Năm cấu hình: hệ thống lúc thi, thêm riêng từng cải tiến, cấu hình chốt. Điểm từng câu tính bằng đúng hàm của bench/ablation.py.

- R@k, MRR: như benchmark.py (mức ẢNH, đúng luật DRES: chỉ frame BTC liệt kê mới đúng). R@k ở đây là Hit@k của bài giảng.
- P@10: số ảnh đúng trong 10 kết quả đầu, chia cho 10. Nhiều câu chỉ có 1-2 ảnh đáp án nên P@10 không thể cao.
- MAP: trung bình của AP = (1/R)·Σ P@k·rel(k) trên cả 5.000 ảnh, R = số ảnh đáp án của câu.
- RBP (rank-biased precision, Moffat & Zobel 2008), p = 0.5 / 0.8: (1-p)·Σ p^(k-1)·rel_k trên top-300 — mô hình người
  dùng xem tiếp ảnh kế với xác suất p (p 0.5 ≈ chỉ nhìn vài ảnh đầu, 0.8 ≈ lướt ~5 ảnh). Tính MỌI ảnh đúng, không chỉ ảnh đầu.
- nDCG@10 (nhị phân): thưởng việc có NHIỀU ảnh đúng ở đầu (hữu ích khi đáp án là cả 1 đoạn frame).
- Độ trễ: thời gian CHẤM ĐIỂM + XẾP HẠNG 1 truy vấn trên CPU máy này (điểm chữ đã có sẵn trong cache), tức phần
  sau khi đã mã hoá câu. Thời gian mã hoá câu trên GPU T4 lấy từ cột 'ms/truy vấn' của benchmark Colab.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from ablation import components, score  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402

CONFIGS = {
    "Hệ thống lúc thi": dict(tile=0.0, hour=0.0, count=0.0, person=0.0),
    "Chỉ thêm số người": dict(tile=0.0, hour=0.0, count=1.0, person=0.0),
    "Chỉ thêm đọc giờ trong câu": dict(tile=0.0, hour=2.0, count=0.0, person=0.0),
    "Chỉ thêm ô ảnh": dict(tile=0.5, hour=0.0, count=0.0, person=0.0),
    "Cấu hình chốt (kết hợp cả ba)": dict(tile=0.5, hour=2.0, count=1.0, person=0.0),
}


def rbp(rels: list[int], p: float) -> float:
    return float((1 - p) * sum(r * p ** i for i, r in enumerate(rels)))


def average_precision(rels: list[int], n_rel: int) -> float:
    pos = [i + 1 for i, r in enumerate(rels) if r]  # hạng của các ảnh đúng; ảnh đúng không tìm thấy được tính 0
    return float(sum((j + 1) / p for j, p in enumerate(pos)) / n_rel) if n_rel else 0.0


def ndcg(rels: list[int], n_rel: int, k: int = 10) -> float:
    dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(n_rel, k)))
    return float(dcg / ideal) if ideal else 0.0


def measure(eng, comps, v, pcounts, stems, repeat=3):
    ranks, rows, lat = [], [], []
    for c in comps:
        best = None
        for _ in range(repeat):  # lấy lần nhanh nhất trong vài lần (bớt nhiễu của máy)
            t0 = time.perf_counter()
            s, mask = score(eng, c, v, pcounts)
            ranked = [r for r, _ in eng.topk(s, 300, mask)]
            dt = (time.perf_counter() - t0) * 1000
            best = dt if best is None else min(best, dt)
        lat.append(best)
        rels = [int(stems[r] in c["targets"]) for r in ranked]
        full = [int(stems[r] in c["targets"]) for r, _ in eng.topk(s, eng.N, mask)]
        ranks.append(next((i + 1 for i, x in enumerate(rels) if x), None))
        rows.append({"rbp.5": rbp(rels, 0.5), "rbp.8": rbp(rels, 0.8), "ndcg10": ndcg(rels, len(c["targets"])),
                     "p10": sum(rels[:10]) / 10, "ap": average_precision(full, len(c["targets"]))})
    return ranks, pd.DataFrame(rows), np.array(lat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", default="bench/colab_20261203_v2/text_cache_v2.npz")
    ap.add_argument("--out", default="bench/report_metrics.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, str(ROOT / args.text_cache) if not Path(args.text_cache).is_absolute() else args.text_cache)
    pcounts = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    out = []
    for setname, path in (("bộ chỉnh (24 câu tự gán)", "bench/kis_all.jsonl"), ("đề thi (16 câu × 6 mốc)", "bench/kis_official.jsonl")):
        qs = [json.loads(l) for l in open(ROOT / path, encoding="utf-8") if l.strip()]
        comps = components(eng, None, pcounts, qs, tr)
        print(f"\n=== {setname}: {len(qs)} truy vấn ===")
        for name, v in CONFIGS.items():
            ranks, m, lat = measure(eng, comps, v, pcounts, stems)
            sm = summarize(ranks)
            rec = {"bộ": setname, "cấu hình": name, "R@1": sm["R@1"], "R@5": sm["R@5"], "R@10": sm["R@10"],
                   "R@30": sm["R@30"], "MRR": sm["MRR"], "P@10": m["p10"].mean(), "MAP": m["ap"].mean(), "RBP p=.5": m["rbp.5"].mean(), "RBP p=.8": m["rbp.8"].mean(),
                   "nDCG@10": m["ndcg10"].mean(), "ms p50": float(np.percentile(lat, 50)),
                   "ms p95": float(np.percentile(lat, 95)), "ms max": float(lat.max())}
            out.append(rec)
            print(f"  {name:<30} R@1 {rec['R@1']:.2f} R@5 {rec['R@5']:.2f} R@10 {rec['R@10']:.2f} R@30 {rec['R@30']:.2f} "
                  f"MRR {rec['MRR']:.3f} | P@10 {rec['P@10']:.3f} MAP {rec['MAP']:.3f} | RBP.5 {rec['RBP p=.5']:.3f} RBP.8 {rec['RBP p=.8']:.3f} nDCG@10 {rec['nDCG@10']:.3f} | "
                  f"chấm+xếp hạng p50 {rec['ms p50']:.1f} ms, p95 {rec['ms p95']:.1f} ms")
    pd.DataFrame(out).to_csv(ROOT / args.out, index=False)
    print(f"\nKết quả: {args.out}")


if __name__ == "__main__":
    main()
