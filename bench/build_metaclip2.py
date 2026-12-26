"""Chỉ mục MetaCLIP 2 worldwide (Meta CLIP 2, NeurIPS'25, arXiv 2507.22062) — CLIP học trực tiếp trên alt-text 300+ ngôn
ngữ, nên câu TIẾNG VIỆT đưa thẳng vào được (không qua dịch). Bản ViT-B/16 nhỏ chạy CPU vài phút; bản H/14 (khuyến nghị
trong docs/nghien_cuu_toi_uu.md) cần GPU.

    python bench/build_metaclip2.py --data-root E:/HK5/IR/doan/data            # ảnh -> index/emb/metaclip2b16
    python bench/build_metaclip2.py --texts-only                                # câu bộ đo -> bench/upgrade_v2/...npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/metaclip-2-worldwide-b16")
    ap.add_argument("--key", default="metaclip2b16")
    ap.add_argument("--index-dir", default="index")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--texts-only", action="store_true")
    ap.add_argument("--bench", nargs="+", default=["bench/kis_all.jsonl", "bench/kis_official.jsonl"])
    ap.add_argument("--text-cache", default="bench/colab_20261203_v2/text_cache_v2.npz")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    ap.add_argument("--out-dir", default="bench/upgrade_v2", help="nơi ghi vector câu")
    a = ap.parse_args()
    td = {"float32": torch.float32, "float16": torch.float16}[a.dtype]
    model = AutoModel.from_pretrained(a.model, dtype=td).to(a.device).eval()
    proc = AutoProcessor.from_pretrained(a.model)

    # câu của bộ đo: tiếng Việt gốc + bản dịch (để so 2 cách)
    from benchmark import _read_translations

    tr = _read_translations(Path(a.text_cache))
    texts = []
    for p in a.bench:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                q = json.loads(l)
                for t in (q["vi"], q.get("en", ""), tr.get(q["vi"], "")):
                    if t and t not in texts:
                        texts.append(t)
    with torch.no_grad():
        V = []
        for i in range(0, len(texts), 32):
            inp = proc(text=texts[i:i + 32], padding=True, truncation=True, return_tensors="pt").to(a.device)
            f = model.get_text_features(**inp)
            f = getattr(f, "pooler_output", f)
            V.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    out = Path(a.out_dir) / f"{a.key}_text_cache.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, texts=np.array(texts, dtype=object), vecs=np.concatenate(V).astype(np.float32))
    print(f"[metaclip2] {len(texts)} câu -> {out}")
    if a.texts_only:
        return

    meta = pd.read_csv(Path(a.index_dir) / "meta.csv")
    d = Path(a.index_dir) / "emb" / a.key
    d.mkdir(parents=True, exist_ok=True)
    t0, E = time.time(), []
    with torch.no_grad():
        for i in range(0, len(meta), a.batch):
            ims = [Image.open(Path(a.data_root) / r).convert("RGB") for r in meta.relpath[i:i + a.batch]]
            inp = proc(images=ims, return_tensors="pt").to(a.device)
            inp["pixel_values"] = inp["pixel_values"].to(td)
            f = model.get_image_features(**inp)
            f = getattr(f, "pooler_output", f)
            E.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
            if (i // a.batch) % 20 == 0:
                print(f"[metaclip2] {i + len(ims)}/{len(meta)} ảnh — {(time.time() - t0) / (i + len(ims)):.3f} s/ảnh", flush=True)
    E = np.concatenate(E).astype(np.float16)
    for k in range(0, len(E), 1250):  # mỗi phần < 10 MB (đọc được từ Drive)
        np.save(d / f"part_{k // 1250:04d}.npy", E[k:k + 1250])
    (d / "info.json").write_text(json.dumps({"arch": a.model, "pretrained": "hf"}), encoding="utf-8")
    print(f"[metaclip2] xong -> {d}")


if __name__ == "__main__":
    main()
