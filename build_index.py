"""Tạo chỉ mục embedding cho toàn bộ ảnh trong data_root.

- Có thể chạy lại nhiều lần: chỉ mã hoá ảnh MỚI (ví dụ thêm Batch1, Batch2 sau).
- Lưu theo từng phần (part_xxxxx.npy) nên Colab bị ngắt vẫn chạy tiếp được.

Ví dụ:
    python build_index.py                       # dùng config.yaml
    python build_index.py --config config.yaml --batch-size 64 --workers 4
    python build_index.py --models siglip2      # chỉ chạy 1 model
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
from src.data import scan_images
from src.encoders import OpenCLIPEncoder


class ImgDS(Dataset):
    def __init__(self, root, relpaths, preprocess):
        self.root, self.relpaths, self.preprocess = Path(root), list(relpaths), preprocess

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(self.root / self.relpaths[i]) as im:
            return self.preprocess(im.convert("RGB"))


def update_meta(cfg) -> pd.DataFrame:
    index_dir = Path(cfg["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "meta.csv"
    found = scan_images(cfg["data_root"])
    if meta_path.exists():
        old = pd.read_csv(meta_path, dtype={"video": str, "batch": str, "stem": str})
        new = found[~found.relpath.isin(set(old.relpath))]
        meta = pd.concat([old, new], ignore_index=True)  # giữ nguyên thứ tự cũ, nối ảnh mới vào cuối
        print(f"[meta] {len(old)} ảnh đã có, thêm {len(new)} ảnh mới")
    else:
        meta = found
        print(f"[meta] tìm thấy {len(meta)} ảnh trong {cfg['data_root']}")
    if len(meta) == 0:
        raise SystemExit("Không tìm thấy ảnh nào. Kiểm tra data_root trong config.yaml")
    meta.to_csv(meta_path, index=False)
    return meta


def rows_done(model_dir: Path) -> int:
    return sum(np.load(p, mmap_mode="r").shape[0] for p in sorted(model_dir.glob("part_*.npy")))


def run_model(cfg, mcfg, meta, batch_size, workers, part_size):
    key = mcfg["key"]
    model_dir = Path(cfg["index_dir"]) / "emb" / key
    model_dir.mkdir(parents=True, exist_ok=True)
    done = rows_done(model_dir)
    todo = len(meta) - done
    if todo <= 0:
        print(f"[{key}] đã đủ {done} embedding, bỏ qua")
        return
    print(f"[{key}] cần mã hoá {todo} ảnh (đã có {done}) ...")
    enc = OpenCLIPEncoder(mcfg["arch"], mcfg["pretrained"], cfg["device"])
    print(f"[{key}] device = {enc.device}")
    relpaths = meta.relpath.tolist()
    t0 = time.time()
    start = done
    while start < len(meta):
        end = min(start + part_size, len(meta))
        ds = ImgDS(cfg["data_root"], relpaths[start:end], enc.preprocess)
        dl = DataLoader(ds, batch_size=batch_size, num_workers=workers,
                        pin_memory=enc.device == "cuda")
        feats = [enc.encode_image_tensor(x) for x in dl]
        arr = np.concatenate(feats).astype(np.float16)
        np.save(model_dir / f"part_{start:08d}.npy", arr)
        el = time.time() - t0
        print(f"[{key}] {end}/{len(meta)} ảnh  ({(end - done) / max(el, 1e-6):.1f} ảnh/s)")
        start = end
    info = {"arch": mcfg["arch"], "pretrained": mcfg["pretrained"], "dim": int(arr.shape[1])}
    (model_dir / "info.json").write_text(json.dumps(info, indent=2))
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", help="chỉ chạy các model key này")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--part-size", type=int, default=2048, help="số ảnh mỗi file part (để resume)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    meta = update_meta(cfg)
    for mcfg in cfg["models"]:
        if args.models and mcfg["key"] not in args.models:
            continue
        if mcfg.get("pretrained") == "hf":  # Qwen3-VL-Embedding không phải model open_clip
            print(f"[{mcfg['key']}] chỉ mục của model này dựng bằng bench/qwen_embed.py -> bỏ qua ở đây")
            continue
        run_model(cfg, mcfg, meta, args.batch_size, args.workers, args.part_size)
    print("Xong. Chỉ mục ở:", cfg["index_dir"])


if __name__ == "__main__":
    main()
