"""Gắn nhãn ĐỒ VẬT từ vựng mở cho 5.000 ảnh bằng YOLOE prompt-free (Wang et al., "YOLOE: Real-Time Seeing
Anything", arXiv 2503.07465; bản Ultralytics, ~4.585 tên lớp) — bổ sung cho YOLO11m chỉ biết 80 lớp COCO.
Vật quyết định của đề thi thường nằm NGOÀI COCO (dứa, ấm trà, thớt, chảo, khăn, tạp dề...).

    python bench/yoloe_tags.py --data-root E:/HK5/IR/doan/data --weights E:/AIC/models/yoloe/yoloe-11l-seg-pf.pt
    -> index/people/yoloe_objects.csv (row, name, conf, x1, y1, x2, y2) — cùng định dạng objects.csv của YOLO
Chạy lại sẽ làm tiếp phần còn thiếu (lưu từng 250 ảnh). --limit N: chỉ đo tốc độ / xem nhãn trên N ảnh đầu.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

COLS = ["row", "name", "conf", "x1", "y1", "x2", "y2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--index-dir", default="index")
    ap.add_argument("--weights", default="yoloe-11l-seg-pf.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1, help="ngưỡng thấp để giữ nhãn; lọc lại khi chấm điểm")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--part", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU cho torch (0 = mặc định)")
    a = ap.parse_args()
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)

    from ultralytics import YOLOE

    model = YOLOE(a.weights)
    names = model.names
    meta = pd.read_csv(Path(a.index_dir) / "meta.csv")
    parts = Path(a.index_dir) / "people" / "yoloe_parts"
    parts.mkdir(parents=True, exist_ok=True)
    n = min(a.limit, len(meta)) if a.limit else len(meta)
    print(f"[yoloe] {len(names)} tên lớp, {n} ảnh", flush=True)
    t0, done = time.time(), 0
    for start in range(0, n, a.part):
        f = parts / f"part_{start // a.part:04d}.csv"
        if f.exists() and not a.limit:
            continue
        rows = []
        idx = list(range(start, min(start + a.part, n)))
        for b in range(0, len(idx), a.batch):
            chunk = idx[b:b + a.batch]
            res = model.predict([str(Path(a.data_root) / meta.relpath[r]) for r in chunk], imgsz=a.imgsz, conf=a.conf,
                                device=a.device, verbose=False)
            for r, rs in zip(chunk, res):
                bx = rs.boxes
                for (x1, y1, x2, y2), c, k in zip(bx.xyxy.tolist(), bx.conf.tolist(), bx.cls.tolist()):
                    rows.append((r, names[int(k)], round(float(c), 4), round(x1), round(y1), round(x2), round(y2)))
        done += len(idx)
        el = time.time() - t0
        df = pd.DataFrame(rows, columns=COLS)
        if a.limit:
            print(f"[yoloe] {el / done:.2f} s/ảnh; nhãn hay gặp:", df.name.value_counts().head(40).to_dict())
            return
        df.to_csv(f, index=False)
        print(f"[yoloe] {start + len(idx)}/{n} ảnh — {el / done:.2f} s/ảnh, còn ~{el / done * (n - start - len(idx)) / 60:.0f} phút",
              flush=True)
    allp = sorted(parts.glob("part_*.csv"))
    out = Path(a.index_dir) / "people" / "yoloe_objects.csv"
    pd.concat([pd.read_csv(p) for p in allp]).to_csv(out, index=False)
    print(f"[yoloe] xong -> {out}")


if __name__ == "__main__":
    main()
