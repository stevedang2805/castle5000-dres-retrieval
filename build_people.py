"""Phát hiện NGƯỜI trong mọi ảnh -> embedding toàn thân + embedding vùng đầu của từng người.

Dùng cho tab "👥 Người" trong app (chung cho mọi câu hỏi về người):
  - tìm theo mô tả 1 người ("man in a blue sweater") thay vì cả khung hình,
  - chấm điểm thuộc tính bất kỳ lúc truy vấn (đeo kính / đeo camera trên đầu / mặc tạp dề...),
  - đếm số người khác nhau xuất hiện trong toàn bộ dữ liệu (gom nhóm theo ngoại hình).

    python build_people.py                  # dùng config.yaml, YOLO11m, model đầu tiên trong config
    python build_people.py --model dfn --conf 0.4

Kết quả: index/people/people.csv + emb_<model>.npy (toàn thân) + emb_head_<model>.npy (vùng đầu)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import load_config
from src.encoders import OpenCLIPEncoder

def head_box(x1, y1, x2, y2):
    """Vùng đầu ~ phần trên của khung người (camera nhìn chéo từ trên xuống)."""
    w, h = x2 - x1, y2 - y1
    side = max(w * 0.7, h * 0.3)
    cx = (x1 + x2) / 2
    return cx - side / 2, y1 - 0.05 * h, cx + side / 2, y1 + side


def crop(im: Image.Image, box, pad=0.06):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, y1, x2, y2 = x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h
    W, H = im.size
    return im.crop((max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--det", default="yolo11m.pt", help="model YOLO (tự tải từ GitHub ultralytics)")
    ap.add_argument("--model", default=None, help="model key dùng để embedding (mặc định: model đầu tiên)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-height", type=int, default=60, help="bỏ người quá nhỏ (pixel)")
    ap.add_argument("--obj-conf", type=float, default=0.3, help="ngưỡng tin cậy cho vật thể (không phải người)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config(args.config)
    index_dir = Path(cfg["index_dir"])
    meta = pd.read_csv(index_dir / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    mcfg = next((m for m in cfg["models"] if m["key"] == args.model), cfg["models"][0])
    out_dir = index_dir / "people"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 1) phát hiện người
    from ultralytics import YOLO

    det = YOLO(args.det)
    dev = 0 if torch.cuda.is_available() else "cpu"
    paths = [str(Path(cfg["data_root"]) / p) for p in meta.relpath]
    rows, objs, t0 = [], [], time.time()
    for i in range(0, len(paths), 32):
        # 1 lượt YOLO cho cả người lẫn 79 loại vật khác (cùng chi phí) -> objects.csv để đếm có bằng chứng
        res = det.predict(paths[i:i + 32], conf=min(args.conf, args.obj_conf), imgsz=args.imgsz,
                          device=dev, verbose=False)
        for j, r in enumerate(res):
            xyxy, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), c, k in zip(xyxy, cf, cl):
                if int(k) == 0:
                    if c >= args.conf and y2 - y1 >= args.min_height:
                        rows.append((i + j, float(x1), float(y1), float(x2), float(y2), float(c)))
                elif c >= args.obj_conf:
                    objs.append((i + j, r.names[int(k)], float(c), float(x1), float(y1), float(x2), float(y2)))
        if (i // 32) % 20 == 0:
            print(f"[detect] {min(i + 32, len(paths))}/{len(paths)} ảnh, {len(rows)} người "
                  f"({time.time() - t0:.0f}s)")
    people = pd.DataFrame(rows, columns=["row", "x1", "y1", "x2", "y2", "conf"])
    objects = pd.DataFrame(objs, columns=["row", "name", "conf", "x1", "y1", "x2", "y2"])
    objects.to_csv(out_dir / "objects.csv", index=False)
    print(f"[detect] xong: {len(people)} người, {len(objects)} vật thể ({objects.name.nunique()} loại) "
          f"trong {len(paths)} ảnh")
    del det

    # ------------------------------------------- 2) embedding toàn thân + vùng đầu
    enc = OpenCLIPEncoder(mcfg["arch"], mcfg["pretrained"], cfg["device"])
    body_emb, head_emb = [], []
    cur_row, im = -1, None
    batch_body, batch_head = [], []

    def flush():
        if not batch_body:
            return
        xb = torch.stack(batch_body)
        xh = torch.stack(batch_head)
        body_emb.append(enc.encode_image_tensor(xb).astype(np.float16))
        head_emb.append(enc.encode_image_tensor(xh).astype(np.float16))
        batch_body.clear()
        batch_head.clear()

    t0 = time.time()
    for k, p in enumerate(people.itertuples(index=False)):
        if p.row != cur_row:
            if im is not None:
                im.close()
            im = Image.open(paths[p.row]).convert("RGB")
            cur_row = p.row
        box = (p.x1, p.y1, p.x2, p.y2)
        batch_body.append(enc.preprocess(crop(im, box)))
        batch_head.append(enc.preprocess(crop(im, head_box(*box), pad=0)))
        if len(batch_body) >= args.batch_size:
            flush()
        if k % 2000 == 0:
            print(f"[embed] {k}/{len(people)} ({time.time() - t0:.0f}s)")
    flush()
    emb = np.concatenate(body_emb) if body_emb else np.zeros((0, 1), np.float16)
    np.save(out_dir / f"emb_{mcfg['key']}.npy", emb)
    np.save(out_dir / f"emb_head_{mcfg['key']}.npy",
            np.concatenate(head_emb) if head_emb else np.zeros((0, 1), np.float16))
    people["model"] = mcfg["key"]
    people.to_csv(out_dir / "people.csv", index=False)
    print(f"Xong: {len(people)} người -> {out_dir}")


if __name__ == "__main__":
    main()
