"""Phát hiện NGƯỜI trong mọi ảnh -> embedding toàn thân + embedding vùng đầu của từng người.

Dùng cho tab "👥 Người" trong app (chung cho mọi câu hỏi về người):
  - tìm theo mô tả 1 người ("man in a blue sweater") thay vì cả khung hình,
  - chấm điểm thuộc tính bất kỳ lúc truy vấn (đeo kính / đeo camera trên đầu / mặc tạp dề...),
  - đếm số người khác nhau xuất hiện trong toàn bộ dữ liệu (gom nhóm theo ngoại hình).

    python build_people.py                  # dùng config.yaml, YOLO11m, model đầu tiên trong config
    python build_people.py --skip-embed     # CHỈ phát hiện (nhanh hơn nhiều): đủ cho đếm / 📈 / hỏi từng người,
                                            # tab 👥 Người (tìm/gom người) thì cần chạy lại không có cờ này
    python build_people.py --model dfn --conf 0.4

Chạy lại được giữa chừng: phần phát hiện lưu tiến độ mỗi 512 ảnh (Colab ngắt thì chạy lại là chạy tiếp);
đã phát hiện xong thì lần sau bỏ qua, chỉ làm embedding.
Kết quả: index/people/people.csv + objects.csv + emb_<model>.npy (toàn thân) + emb_head_<model>.npy (vùng đầu)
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
from src.objects import DET, detect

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


class _Crops(torch.utils.data.Dataset):
    """Mỗi phần tử = 1 người -> (ảnh toàn thân, ảnh vùng đầu) đã preprocess; đọc ảnh song song bằng DataLoader."""

    def __init__(self, people, paths, preprocess):
        self.p = people[["row", "x1", "y1", "x2", "y2"]].to_numpy()
        self.paths, self.pre = paths, preprocess

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        r, x1, y1, x2, y2 = self.p[i]
        with Image.open(self.paths[int(r)]) as im:
            im = im.convert("RGB")
            box = (x1, y1, x2, y2)
            return self.pre(crop(im, box)), self.pre(crop(im, head_box(*box), pad=0))


def run_detect(args, paths, out_dir):
    """Phát hiện người + vật, lưu tiến độ mỗi 512 ảnh vào *_partial.csv để chạy tiếp được."""
    from ultralytics import YOLO

    pp, po, prog = out_dir / "people_partial.csv", out_dir / "objects_partial.csv", out_dir / "detect_progress.txt"
    start = int(prog.read_text()) if prog.exists() and pp.exists() and po.exists() else 0
    if start == 0:
        for f in (pp, po):
            f.unlink(missing_ok=True)
    elif start:
        print(f"[detect] chạy tiếp từ ảnh {start}/{len(paths)}")
    det = YOLO(args.det)
    t0 = time.time()
    ch = args.chunk
    for s in range(start, len(paths), ch):
        ppl, objs = detect(det, paths[s:s + ch], args.conf, args.obj_conf, args.min_height, args.imgsz)
        pd.DataFrame([(s + i, *b) for i, *b in ppl], columns=["row", "x1", "y1", "x2", "y2", "conf"]).to_csv(
            pp, mode="a", header=not pp.exists(), index=False)
        pd.DataFrame([(s + i, *b) for i, *b in objs], columns=["row", "name", "conf", "x1", "y1", "x2", "y2"]).to_csv(
            po, mode="a", header=not po.exists(), index=False)
        prog.write_text(str(min(s + ch, len(paths))))
        done = min(s + ch, len(paths)) - start
        print(f"[detect] {min(s + ch, len(paths))}/{len(paths)} ảnh ({time.time() - t0:.0f}s, "
              f"~{(len(paths) - start - done) * (time.time() - t0) / max(done, 1) / 60:.0f} phút nữa)")
    people = pd.read_csv(pp) if pp.exists() else pd.DataFrame(columns=["row", "x1", "y1", "x2", "y2", "conf"])
    objects = pd.read_csv(po) if po.exists() else pd.DataFrame(columns=["row", "name", "conf", "x1", "y1", "x2", "y2"])
    return people.sort_values("row", kind="stable").reset_index(drop=True), \
        objects.sort_values("row", kind="stable").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--det", default=DET["model"], help="model YOLO (tự tải từ GitHub ultralytics)")
    ap.add_argument("--model", default=None, help="model key dùng để embedding (mặc định: model đầu tiên)")
    ap.add_argument("--conf", type=float, default=DET["conf"])
    ap.add_argument("--min-height", type=int, default=DET["min_height"], help="bỏ người quá nhỏ (pixel)")
    ap.add_argument("--obj-conf", type=float, default=DET["obj_conf"], help="ngưỡng cho vật thể (không phải người)")
    ap.add_argument("--imgsz", type=int, default=DET["imgsz"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2, help="số luồng đọc/cắt ảnh khi embedding")
    ap.add_argument("--skip-embed", action="store_true", help="chỉ phát hiện người/vật (đủ cho đếm & tab QA)")
    ap.add_argument("--chunk", type=int, default=512, help="lưu tiến độ phát hiện sau mỗi N ảnh")
    ap.add_argument("--redo-detect", action="store_true", help="phát hiện lại dù đã có people.csv/objects.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    index_dir = Path(cfg["index_dir"])
    meta = pd.read_csv(index_dir / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    mcfg = next((m for m in cfg["models"] if m["key"] == args.model), cfg["models"][0])
    out_dir = index_dir / "people"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(Path(cfg["data_root"]) / p) for p in meta.relpath]

    # ---------------------------------------------------------- 1) phát hiện người + vật
    pcsv, ocsv, done_f = out_dir / "people.csv", out_dir / "objects.csv", out_dir / "detect_done.txt"
    # bản cũ (trước 29/11) không có detect_done.txt nhưng chỉ ghi people.csv khi đã xong hết -> coi là xong
    already = pcsv.exists() and ocsv.exists() and (not done_f.exists() or done_f.read_text().strip() == str(len(paths)))
    if already and not args.redo_detect:
        people = pd.read_csv(pcsv)
        print(f"[detect] đã có {len(people)} người -> bỏ qua phát hiện (--redo-detect để làm lại, vd khi thêm batch)")
    else:
        people, objects = run_detect(args, paths, out_dir)
        objects.to_csv(ocsv, index=False)
        people.assign(model="").to_csv(pcsv, index=False)  # lưu NGAY: đếm / tab QA dùng được dù embedding chưa xong
        for f in out_dir.glob("emb_*.npy"):  # embedding cũ không còn khớp danh sách người mới
            f.unlink()
        (out_dir / "detect_done.txt").write_text(str(len(paths)))
        for f in ("people_partial.csv", "objects_partial.csv", "detect_progress.txt"):
            (out_dir / f).unlink(missing_ok=True)
        print(f"[detect] xong: {len(people)} người, {len(objects)} vật thể ({objects.name.nunique()} loại) "
              f"trong {len(paths)} ảnh")
    if args.skip_embed:
        print("Bỏ qua embedding (--skip-embed): tab QA đếm được; tab 👥 Người cần chạy lại không có cờ này.")
        return
    key = mcfg["key"]
    eb, eh = out_dir / f"emb_{key}.npy", out_dir / f"emb_head_{key}.npy"
    if eb.exists() and eh.exists() and len(np.load(eb, mmap_mode="r")) == len(people) \
            and str(people.get("model", pd.Series([""])).iat[0] if len(people) else "") == key:
        print(f"[embed] đã có embedding '{key}' cho {len(people)} người -> không cần làm gì")
        return
    people = people[["row", "x1", "y1", "x2", "y2", "conf"]]

    # ------------------------------------------- 2) embedding toàn thân + vùng đầu
    enc = OpenCLIPEncoder(mcfg["arch"], mcfg["pretrained"], cfg["device"])
    dl = torch.utils.data.DataLoader(_Crops(people, paths, enc.preprocess), batch_size=args.batch_size,
                                     num_workers=args.workers, pin_memory=torch.cuda.is_available())
    body_emb, head_emb, t0, n = [], [], time.time(), 0
    for xb, xh in dl:
        body_emb.append(enc.encode_image_tensor(xb).astype(np.float16))
        head_emb.append(enc.encode_image_tensor(xh).astype(np.float16))
        n += len(xb)
        if len(body_emb) % 30 == 1:
            el = time.time() - t0
            print(f"[embed] {n}/{len(people)} người ({el:.0f}s, ~{(len(people) - n) * el / n / 60:.0f} phút nữa)")
    emb = np.concatenate(body_emb) if body_emb else np.zeros((0, 1), np.float16)
    np.save(out_dir / f"emb_{mcfg['key']}.npy", emb)
    np.save(out_dir / f"emb_head_{mcfg['key']}.npy",
            np.concatenate(head_emb) if head_emb else np.zeros((0, 1), np.float16))
    people.assign(model=mcfg["key"]).to_csv(pcsv, index=False)
    print(f"Xong: {len(people)} người -> {out_dir}")


if __name__ == "__main__":
    main()
