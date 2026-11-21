"""Đánh giá GẦN ĐÚNG (proxy) chất lượng gom người khi KHÔNG có nhãn danh tính.

    python bench/people_proxy.py --config config.colab.yaml

Hai lỗi cần đo:
  - GỘP NHẦM 2 người: tỉ lệ cặp người CÙNG KHUNG HÌNH bị xếp chung nhóm (chắc chắn sai).
  - TÁCH NHẦM 1 người: dùng cặp "giữ lại để kiểm tra" = cùng giờ/video, cách nhau 13–40 frame, khung chồng nhau
    IoU >= 0.6 (gần như chắc chắn cùng 1 người đứng yên). Cặp này KHÔNG được dùng để nối vệt (vệt chỉ nối <= 12 frame).
    Tỉ lệ cặp bị xếp vào 2 nhóm khác nhau = tách nhầm.
Giới hạn: cặp kiểm tra thiên về người đứng yên (dễ hơn thực tế); không thay được nhãn người thật.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.search import SearchEngine  # noqa: E402


def heldout_pairs(P, ids, lo=13, hi=40, min_iou=0.6):
    p = P.p.iloc[ids]
    vid = P.engine.video[p.row.to_numpy()]
    frm = P.engine.frame[p.row.to_numpy()]
    box = p[["x1", "y1", "x2", "y2"]].to_numpy()
    pairs = []
    order = np.lexsort((frm, vid))
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            if vid[b] != vid[a] or frm[b] - frm[a] > hi:
                break
            if frm[b] - frm[a] < lo:
                continue
            x1, y1 = max(box[a, 0], box[b, 0]), max(box[a, 1], box[b, 1])
            x2, y2 = min(box[a, 2], box[b, 2]), min(box[a, 3], box[b, 3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
            if inter / (ar(box[a]) + ar(box[b]) - inter + 1e-6) >= min_iou:
                pairs.append((a, b))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    eng = SearchEngine(cfg, load_text_models=False)
    P = PeopleIndex(cfg, eng)
    configs = [("cũ: toàn thân", dict(feature="body", use_tracklets=False, split=False)),
               ("+ vùng đầu", dict(feature="body+head", use_tracklets=False, split=False)),
               ("+ vệt", dict(feature="body+head", use_tracklets=True, split=False)),
               ("+ vệt + tách vi phạm", dict(feature="body+head", use_tracklets=True, split=True))]
    pairs = None
    print(f"{len(P.p)} người; head emb: {'có' if P.H is not None else 'KHÔNG'}")
    for name, kw in configs:
        if kw["feature"] == "body+head" and P.H is None:
            continue
        P._link_cache = {}
        t0 = time.time()
        groups, t, conflict = P.cluster(0.0, 1, None, **kw)
        dt = time.time() - t0
        ids, lab = P.last_labels
        if pairs is None:
            pairs = heldout_pairs(P, ids)
        split_err = np.mean([lab[a] != lab[b] for a, b in pairs]) if pairs else float("nan")
        sizes = np.array([g["size"] for g in groups])
        print(f"{name:<22} ngưỡng {t:.3f} | gộp nhầm {conflict:6.2%} | tách nhầm {split_err:6.2%} "
              f"({len(pairs)} cặp) | nhóm: {len(groups)} (≥5 ảnh: {(sizes >= 5).sum()}, ≥20: {(sizes >= 20).sum()}) "
              f"| {dt:.1f}s")


if __name__ == "__main__":
    main()
