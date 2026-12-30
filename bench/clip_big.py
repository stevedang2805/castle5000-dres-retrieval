"""Đo các CLIP cỡ TỶ tham số (open_clip) trên Castle5000: dùng riêng, thay SigLIP2/DFN, hay thêm vào bộ đang có.

  pe_g       PE-Core-bigG-14-448          2,4 tỷ tham số, chỉ tiếng Anh   (Perception Encoder, arXiv 2504.13181)
  mc2_g      ViT-bigG-14-worldwide-378    3,6 tỷ tham số, 300+ ngôn ngữ   (MetaCLIP 2, arXiv 2507.22062)
  siglip2_g  ViT-gopt-16-SigLIP2-384      1,9 tỷ tham số, đa ngôn ngữ     (SigLIP 2, arXiv 2502.14786)

    python bench/clip_big.py --data-root /content/data --texts .../text_variants_texts.json --trans .../text_variants.json \
        --comp .../comp4 --out .../clip_big            # cần GPU; mỗi model 5-15 phút trên T4

Vector ảnh lưu đúng định dạng index/emb/<key> (chép sang là app dùng được), vector câu -> <out>/<key>_texts.npz.
Bỏ --data-root thì chỉ chấm điểm các model đã mã hoá xong (kể cả tổ hợp nhiều model), không cần GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
MODELS = {"pe_g": ("PE-Core-bigG-14-448", "meta", "en"), "mc2_g": ("ViT-bigG-14-worldwide-378", "metaclip2_worldwide", "both"),
          "siglip2_g": ("ViT-gopt-16-SigLIP2-384", "webli", "both")}
PART = 1250


class Files:
    """Ảnh theo thứ tự meta.csv, đọc + tiền xử lý ở tiến trình phụ."""

    def __init__(self, paths, prep):
        self.p, self.prep = paths, prep

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.p[i]) as im:
            return self.prep(im.convert("RGB"))


def encode(key, meta, texts, a):
    """-> thư mục <out>/<key> (vector ảnh từng phần) + <out>/<key>_texts.npz; đã có phần nào thì bỏ qua phần đó."""
    import open_clip
    import torch
    import torch.nn.functional as F

    arch, pre, _ = MODELS[key]
    d = Path(a.out) / key
    d.mkdir(parents=True, exist_ok=True)
    npz = Path(a.out) / f"{key}_texts.npz"
    todo = [k for k in range((len(meta) + PART - 1) // PART) if not (d / f"part_{k:04d}.npy").exists()]
    if not todo and npz.exists():
        return
    t0 = time.time()
    with torch.device(a.device):  # tạo model thẳng trên GPU: máy Colab chỉ có ~12 GB RAM
        model, _, prep = open_clip.create_model_and_transforms(arch, pretrained=pre, precision="fp16" if a.device == "cuda" else "fp32", device=a.device)
    model.eval()
    dt = next(model.parameters()).dtype
    print(f"[{key}] {arch}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f} tỷ tham số, {dt}, nạp {time.time() - t0:.0f} s", flush=True)
    amp = lambda: torch.autocast(a.device, dtype=torch.float16, enabled=a.device == "cuda")  # noqa: E731
    with torch.no_grad():
        if not npz.exists():
            tok, V = open_clip.get_tokenizer(arch), []
            for i in range(0, len(texts), 64):
                with amp():
                    f = model.encode_text(tok(texts[i:i + 64]).to(a.device))
                V.append(F.normalize(f.float(), dim=-1).cpu().numpy())
            V = np.concatenate(V)
            assert np.isfinite(V).all(), f"{key}: vector câu bị NaN"
            np.savez_compressed(npz, **{f"{key}__texts": np.array(texts), f"{key}__vecs": V.astype(np.float16)})
        for k in todo:
            t1, E = time.time(), []
            paths = [Path(a.data_root) / r for r in meta.relpath[k * PART:(k + 1) * PART]]
            for x in torch.utils.data.DataLoader(Files(paths, prep), batch_size=a.batch, num_workers=a.workers, pin_memory=a.device == "cuda"):
                with amp():
                    f = model.encode_image(x.to(a.device, dtype=dt, non_blocking=True))
                E.append(F.normalize(f.float(), dim=-1).cpu().numpy())
            E = np.concatenate(E)
            assert np.isfinite(E).all(), f"{key}: vector ảnh bị NaN"
            np.save(d / f"part_{k:04d}.npy", E.astype(np.float16))
            print(f"[{key}] phần {k}: {len(E)} ảnh, {(time.time() - t1) / len(E):.3f} s/ảnh", flush=True)
    (d / "info.json").write_text(json.dumps({"arch": arch, "pretrained": pre}), encoding="utf-8")
    del model
    gc.collect()
    if a.device == "cuda":
        torch.cuda.empty_cache()


def score(keys, a):
    from opt_eval import Bench, Texts, pick, show
    from src.config import load_config

    b = Bench(load_config(a.config))
    trans = json.loads(Path(a.trans).read_text(encoding="utf-8"))
    P = b.priors()
    for tr in a.translator.split(","):
        c = {k: np.load(Path(a.comp) / f"{k}__{tr}.npy").astype(np.float32) for k in ("siglip2", "dfn", "qwen3vl", "t_siglip2", "t_dfn")}
        tile = 0.5 * (c["t_siglip2"] + c["t_dfn"]) + P
        base = c["siglip2"] + c["dfn"] + c["qwen3vl"] + tile
        print(f"=== bản dịch {tr}")
        for k in ("siglip2", "dfn", "qwen3vl"):
            show(b, f"riêng {k}", c[k])
        old, new, ev = b.ev_ranks(base), {}, {}
        show(b, "bộ 2 model hiện tại", base - c["qwen3vl"], ev=True)
        show(b, "bộ 3 model hiện tại", base, ev=old)

        def try_(name, X):
            ev[name] = b.ev_ranks(X)
            show(b, name, X, ev=ev[name])

        for k in keys:
            files = sorted((Path(a.out) / k).glob("part_*.npy"))
            if not files:
                continue
            E = np.concatenate([np.load(p) for p in files]).astype(np.float32)
            if len(E) != b.N:
                print(f"[{k}] mới có {len(E)}/{b.N} ảnh, bỏ qua")
                continue
            b.emb[k], T = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8), Texts([Path(a.out) / f"{k}_texts.npz"])
            S = new[k] = b.comp(k, [T.query(k, MODELS[k][2], q["vi"], trans[tr].get(q["vi"], "")) for q in b.q])
            np.save(Path(a.out) / f"{k}__{tr}.npy", S.astype(np.float16))
            show(b, f"riêng {k}", S)
            try_(f"2 model + {k} (thay qwen3vl)", base - c["qwen3vl"] + S)
            try_(f"3 model + {k}", base + S)
            try_(f"3 model, {k} thay siglip2", base + S - c["siglip2"])
            try_(f"3 model, {k} thay dfn", base + S - c["dfn"])
        if len(new) > 1:
            try_("3 model + tất cả CLIP lớn", base + sum(new.values()))
            try_("CLIP lớn + qwen3vl, bỏ hẳn siglip2 + dfn", sum(new.values()) + c["qwen3vl"] + P)  # bỏ luôn ô ảnh của 2 model đó
            try_("chỉ CLIP lớn", sum(new.values()) + P)
        if ev:
            pick(b, old, ev, "bộ 3 model hiện tại (mức sự kiện, chưa tính reranker)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default="")
    ap.add_argument("--texts", default="", help="JSON danh sách câu (text_variants.py ghi ra)")
    ap.add_argument("--trans", required=True)
    ap.add_argument("--comp", required=True, help="thư mục điểm thành phần do opt_eval.py --save-comp ghi")
    ap.add_argument("--translator", default="opus,qwen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="chỉ mã hoá n ảnh đầu (chạy thử)")
    a = ap.parse_args()
    keys = a.models.split(",")
    if a.data_root:
        import pandas as pd

        from src.config import load_config

        meta = pd.read_csv(Path(load_config(a.config)["index_dir"]) / "meta.csv")
        meta = meta[:a.limit] if a.limit else meta
        texts = json.loads(Path(a.texts).read_text(encoding="utf-8"))
        for k in keys:
            try:
                encode(k, meta, texts, a)
            except Exception as e:  # 1 model hỏng (hết VRAM/RAM, tải lỗi) không làm mất các model còn lại
                print(f"[{k}] LỖI: {type(e).__name__}: {str(e)[:300]}", flush=True)
    score(keys, a)


if __name__ == "__main__":
    main()
