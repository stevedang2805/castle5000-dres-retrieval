"""Đo YOLO đếm NGƯỜI so với số đếm bằng mắt (bench/count_gt.jsonl, 22 ảnh trên cả 3 batch; 16 ảnh chọn ngẫu nhiên
2 ảnh/giờ ở các giờ 11-20, 6 ảnh lấy từ bộ QA). Chạy YOLO trực tiếp trên ảnh, không cần index.

    python bench/count_bench.py --config config.colab.yaml [--imgsz 960 1280] [--det yolo11m.pt]

Kết quả 30/11 (CPU, yolo11m): imgsz 960 conf 0.4 + bỏ người cao < 60px (cấu hình cũ) đúng 0.73, toàn đếm THIẾU
(mất người ngồi sofa phòng khách); conf 0.3 không lọc chiều cao: đúng 0.91 (20/22), sai số TB 0.09, 0 ảnh đếm dư
(2 ảnh sai là người bị che gần hết).
imgsz 1280 không hơn; chia ảnh 4 ô rồi gộp: đếm dư nặng (đúng 0.36-0.55).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--gt", default="bench/count_gt.jsonl")
    ap.add_argument("--det", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[960])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    import torch

    cfg = load_config(a.config)
    meta = pd.read_csv(Path(cfg["index_dir"]) / "meta.csv", dtype={"stem": str}) \
        if (Path(cfg["index_dir"]) / "meta.csv").exists() else None
    gt = [json.loads(l) for l in open(a.gt, encoding="utf-8") if l.strip()]
    root = Path(cfg["data_root"])

    def path(stem):
        if meta is not None:
            return str(root / meta.relpath[meta.stem == stem].iat[0])
        return str(next(root.glob(f"Batch*/{stem}.jpg")))

    m, dev = YOLO(a.det), 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for sz in a.imgsz:
        raw = {}
        for g in gt:
            r = m.predict(path(g["stem"]), imgsz=sz, conf=0.25, classes=[0], device=dev, verbose=False)[0]
            b = r.boxes
            raw[g["stem"]] = np.c_[b.conf.cpu().numpy(), (b.xyxy[:, 3] - b.xyxy[:, 1]).cpu().numpy()]
        for conf in (0.25, 0.3, 0.4, 0.5):
            for minh in (0, 60):
                pred = {s: int(((d[:, 0] >= conf) & (d[:, 1] >= minh)).sum()) for s, d in raw.items()}
                err = np.array([pred[g["stem"]] - g["people"] for g in gt])
                rows.append({"imgsz": sz, "conf": conf, "min_height": minh, "đúng": float(np.mean(err == 0)),
                             "sai số TB": float(np.abs(err).mean()), "đếm thiếu": int((err < 0).sum()),
                             "đếm dư": int((err > 0).sum()),
                             "chi tiết (máy/mắt)": " ".join(f"{g['stem']}:{pred[g['stem']]}/{g['people']}" for g in gt)})
    df = pd.DataFrame(rows)
    print(df.drop(columns="chi tiết (máy/mắt)").to_string(index=False))
    best = df.sort_values(["đúng", "sai số TB"], ascending=[False, True]).iloc[0]
    print(f"\nTốt nhất: imgsz {best.imgsz} conf {best.conf} min_height {best.min_height} -> {best['chi tiết (máy/mắt)']}")
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
