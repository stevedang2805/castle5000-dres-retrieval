"""Benchmark truy vấn KIS trên bộ test có đáp án (mặc định bench/kis_batch3.jsonl).

    python benchmark.py                                  # dùng config.yaml
    python benchmark.py --config config.colab.yaml --bench bench/kis_batch3.jsonl

Đo từng biến thể, mỗi lần CHỈ đổi 1 yếu tố so với cấu hình gốc (config.yaml):
  model đơn lẻ / trọng số / zsum vs rrf / câu VI vs EN dịch tự động vs EN dịch tay /
  tách câu / query_mode avg vs multi.
Chỉ số: R@1/5/10/20/30 và MRR ở mức ẢNH (không gom) và mức SỰ KIỆN (gom ảnh gần nhau, đúng luật KIS:
nộp ảnh nào trong sự kiện cũng đúng), thời gian chấm điểm mỗi truy vấn.
Tìm kiếm bị giới hạn trong batch của câu hỏi (ảnh ở batch khác chưa được kiểm tra đáp án).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import translate as tr
from src.config import load_config
from src.search import SearchEngine

KS = (1, 5, 10, 20, 30)


def first_hit_rank(ranked_rows, targets: set, stems) -> int | None:
    for i, r in enumerate(ranked_rows):
        if stems[r] in targets:
            return i + 1
    return None


def summarize(ranks: list) -> dict:
    out = {f"R@{k}": np.mean([r is not None and r <= k for r in ranks]) for k in KS}
    out["MRR"] = np.mean([1.0 / r if r else 0.0 for r in ranks])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench/kis_batch3.jsonl")
    ap.add_argument("--gap", type=int, default=30, help="cửa sổ gom sự kiện (frame index)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr.BACKEND = cfg.get("translate_backend", "auto")
    eng = SearchEngine(cfg)
    stems = eng.meta.stem.to_numpy()
    qs = [json.loads(l) for l in open(args.bench, encoding="utf-8") if l.strip()]
    keys = [m["key"] for m in eng.models]
    have = set(stems)
    for q in qs:
        missing = [t for t in q["targets"] if t not in have]
        if missing:
            raise SystemExit(f"Câu {q['id']}: đáp án {missing} không có trong index — kiểm tra data_root/batch")

    # --- dịch tự động 1 lần cho mọi câu (đo riêng thời gian dịch)
    auto_en, t_tr, src_count = {}, [], {}
    if cfg.get("translate"):
        for q in qs:
            t0 = time.time()
            en, src = tr.translate(q["vi"])
            t_tr.append(time.time() - t0)
            auto_en[q["id"]] = en if src != "lỗi" else ""
            src_count[src] = src_count.get(src, 0) + 1
        print(f"[dịch] nguồn: {src_count}, trung bình {np.mean(t_tr) * 1000:.0f} ms/câu")

    base = dict(lang="en_auto" if auto_en and any(auto_en.values()) else "en_manual",
                weights=None, fusion=None, split=True, query_mode=None)
    variants = [("GỐC (config)", {})]
    for k in keys:
        variants.append((f"chỉ {k}", {"weights": {kk: (1.0 if kk == k else 0.0) for kk in keys}}))
    if len(keys) > 1:
        for k in keys:
            variants.append((f"{k} x1.5", {"weights": {k: 1.5}}))
        variants.append(("rrf", {"fusion": "rrf"}))
    variants += [("chỉ câu VI", {"lang": "vi"}), ("VI + EN dịch tay", {"lang": "en_manual"}),
                 ("không tách câu", {"split": False}), ("query_mode multi", {"query_mode": "multi"})]
    if auto_en and base["lang"] != "en_auto":
        variants.append(("VI + EN dịch tự động", {"lang": "en_auto"}))

    rows = []
    for name, change in variants:
        v = {**base, **change}
        img_r, evp_r, ev_r, lat = [], [], [], []
        for q in qs:
            en = {"vi": "", "en_manual": q["en"], "en_auto": auto_en.get(q["id"], "")}[v["lang"]]
            mask = eng.mask("", q.get("batch", ""))
            t0 = time.time()
            s = eng.text_scores(q["vi"], en, v["split"], v["fusion"], v["weights"], v["query_mode"])
            lat.append(time.time() - t0)
            tg = set(q["targets"])
            ranked = [r for r, _ in eng.topk(s, 300, mask)]
            img_r.append(first_hit_rank(ranked, tg, stems))
            near = lambda r: _event_has_target(eng, r, tg, args.gap)
            evp_r.append(next((i + 1 for i, r in enumerate(ranked) if near(r)), None))
            ev = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=args.gap)]
            ev_rank = next((i + 1 for i, r in enumerate(ev) if near(r)), None)
            ev_r.append(ev_rank)
        row = {"biến thể": name, **{f"ảnh {k}": v_ for k, v_ in summarize(img_r).items()},
               **{f"sk-không-gom {k}": v_ for k, v_ in summarize(evp_r).items()},
               **{f"sự kiện {k}": v_ for k, v_ in summarize(ev_r).items()},
               "ms/truy vấn": np.mean(lat) * 1000}
        row["hạng ảnh từng câu"] = " ".join(str(r) if r else "-" for r in img_r)
        rows.append(row)
        print(f"{name:<22} ẢNH R@1 {row['ảnh R@1']:.2f} R@5 {row['ảnh R@5']:.2f} R@10 {row['ảnh R@10']:.2f} "
              f"R@30 {row['ảnh R@30']:.2f} MRR {row['ảnh MRR']:.3f} | SỰ KIỆN không gom/gom: R@5 "
              f"{row['sk-không-gom R@5']:.2f}/{row['sự kiện R@5']:.2f} R@10 {row['sk-không-gom R@10']:.2f}/"
              f"{row['sự kiện R@10']:.2f} MRR {row['sk-không-gom MRR']:.3f}/{row['sự kiện MRR']:.3f} | "
              f"{row['ms/truy vấn']:.0f} ms | hạng: {row['hạng ảnh từng câu']}")
    df = pd.DataFrame(rows)
    out = Path(args.out or f"bench/results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(out, index=False)
    print(f"\n{len(qs)} câu hỏi, model: {keys}. Kết quả: {out}")


def _event_has_target(eng, rep_row, targets, gap) -> bool:
    """Sự kiện của ảnh đại diện = các ảnh cùng video, |frame - frame_đại_diện| <= gap.
    Trúng nếu sự kiện đó chứa 1 đáp án (người dùng nhìn thấy nó ở dải frame lân cận khi click)."""
    v, f = eng.video[rep_row], eng.frame[rep_row]
    for t in targets:
        tv, tf = t.rsplit("_", 1)
        if tv == v and abs(int(tf) - f) <= gap:
            return True
    return False


if __name__ == "__main__":
    main()
