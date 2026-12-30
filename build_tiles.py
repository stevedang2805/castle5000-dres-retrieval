"""Chỉ mục THEO Ô ẢNH — để tìm được đồ vật nhỏ (chai nước cam, ấm trà, đĩa cheese...).

Vì sao: SigLIP2 / DFN ép nguyên ảnh 1280x720 xuống 384x384 (resize 'squash') -> chai nước cam ~70 px trong ảnh
gốc chỉ còn ~20x37 px, model gần như không thấy. Lúc thi: gõ "chai nước cam" / "orange juice bottle" thì ảnh đúng
không vào top-30; gõ cả cảnh thì lên hạng 1-5 (bench/dres_export.py log).

Cách làm: cắt mỗi ảnh thành 4 x 2 = 8 ô vuông 448x448 chồng nhau (~170 px), mã hoá từng ô -> vật 70 px còn ~60 px.
Khi tìm: điểm ô = ô khớp nhất của mỗi ảnh; điểm ảnh = điểm toàn cảnh + search.tile_weight x điểm ô
(src/search.py). Đo bằng benchmark.py (biến thể '+ ô ảnh').

    python build_tiles.py --config config.colab.yaml --batch-size 32 --workers 4          # mọi model
    python build_tiles.py --config config.colab.yaml --models siglip2                      # chỉ 1 model

Lưu ở index_dir/tiles/<model>/part_*.npy (mỗi ảnh 8 dòng liên tiếp), chạy lại được khi Colab ngắt.
T4: ~40k ô / model — SigLIP2 ~8-10 phút, DFN ViT-H ~15 phút.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import load_config
from src.encoders import OpenCLIPEncoder

COLS, ROWS, TILE = 4, 2, 448


def tile_boxes(w: int, h: int, cols: int = COLS, rows: int = ROWS, size: int = TILE) -> list[tuple[int, int, int, int]]:
    """Các ô vuông size x size phủ kín ảnh, chồng nhau đều (ảnh nhỏ hơn ô thì lấy cả ảnh)."""
    sw, sh = min(size, w), min(size, h)
    xs = [round(i * (w - sw) / max(cols - 1, 1)) for i in range(cols)]
    ys = [round(j * (h - sh) / max(rows - 1, 1)) for j in range(rows)]
    return [(x, y, x + sw, y + sh) for y in ys for x in xs]


class TileDS(Dataset):
    def __init__(self, root, relpaths, preprocess):
        self.root, self.relpaths, self.preprocess = Path(root), list(relpaths), preprocess

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(self.root / self.relpaths[i]) as im:
            im = im.convert("RGB")
            return torch.stack([self.preprocess(im.crop(b)) for b in tile_boxes(*im.size)])


def rows_done(d: Path) -> int:
    return sum(np.load(p, mmap_mode="r").shape[0] for p in sorted(d.glob("part_*.npy")))


def run_model(cfg, mcfg, meta, batch_size, workers, part_size):
    key = mcfg["key"]
    d = Path(cfg["index_dir"]) / "tiles" / key
    d.mkdir(parents=True, exist_ok=True)
    T = COLS * ROWS
    done = rows_done(d) // T
    if done >= len(meta):
        print(f"[tiles/{key}] đã đủ {done} ảnh, bỏ qua")
        return
    print(f"[tiles/{key}] cần mã hoá {len(meta) - done} ảnh x {T} ô (đã có {done}) ...")
    enc = OpenCLIPEncoder(mcfg["arch"], mcfg["pretrained"], cfg["device"])
    relpaths = meta.relpath.tolist()
    t0, start, arr = time.time(), done, None
    while start < len(meta):
        end = min(start + part_size, len(meta))
        dl = DataLoader(TileDS(cfg["data_root"], relpaths[start:end], enc.preprocess), batch_size=batch_size,
                        num_workers=workers, pin_memory=enc.device == "cuda")
        feats = [enc.encode_image_tensor(x.flatten(0, 1)) for x in dl]  # (B*T, D), thứ tự: ảnh -> ô
        arr = np.concatenate(feats).astype(np.float16)
        np.save(d / f"part_{start:08d}.npy", arr)
        print(f"[tiles/{key}] {end}/{len(meta)} ảnh ({(end - done) / max(time.time() - t0, 1e-6):.1f} ảnh/s)")
        start = end
    dim = int(arr.shape[1]) if arr is not None else None
    (d / "info.json").write_text(json.dumps({"arch": mcfg["arch"], "pretrained": mcfg["pretrained"], "dim": dim,
                                             "tiles": T, "cols": COLS, "rows": ROWS, "size": TILE}, indent=2))
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", help="chỉ chạy các model key này")
    ap.add_argument("--batch-size", type=int, default=16, help="số ẢNH mỗi lô (x8 ô)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--part-size", type=int, default=1024, help="số ảnh mỗi file part (để chạy tiếp)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    meta_path = Path(cfg["index_dir"]) / "meta.csv"
    if not meta_path.exists():
        raise SystemExit("Chưa có meta.csv — chạy build_index.py trước (ô ảnh phải cùng thứ tự với index chính)")
    meta = pd.read_csv(meta_path, dtype={"video": str, "batch": str, "stem": str})
    for mcfg in cfg["models"]:
        if args.models and mcfg["key"] not in args.models:
            continue
        if mcfg.get("pretrained") == "hf":  # Qwen3-VL-Embedding chỉ dùng cả ảnh, không có chỉ mục ô
            print(f"[{mcfg['key']}] không dùng ô ảnh -> bỏ qua")
            continue
        run_model(cfg, mcfg, meta, args.batch_size, args.workers, args.part_size)
    print("Xong. Ô ảnh ở:", Path(cfg["index_dir"]) / "tiles")


if __name__ == "__main__":
    main()
