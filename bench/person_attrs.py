"""Gắn nhãn THUỘC TÍNH cho từng người đã cắt (index/people): giới tính + màu/hoạ tiết áo, zero-shot bằng SigLIP2.

Không cần GPU, không cần ảnh gốc: dùng lại embedding toàn thân / vùng đầu đã có (index/people/emb_*.npy),
chỉ mã hoá vài chục câu mẫu (prompt ensembling như CLIP, Radford et al. 2021). Chạy ~1–2 phút trên CPU:

    python bench/person_attrs.py            # -> index/people/attrs_siglip2.npz

Kết quả dùng cho bộ chấm "theo luật" (bench/upgrade_v2.py, src/rules.py): câu nói "1 nữ và 4 nam",
"người đàn ông mặc áo xanh", "áo sơ mi kẻ ô"... -> so với nhãn của những người có trong ảnh.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.encoders import OpenCLIPEncoder  # noqa: E402

GENDER = {
    "man": ["a photo of a man", "a man", "a male person", "a photo of a guy"],
    "woman": ["a photo of a woman", "a woman", "a female person", "a photo of a girl"],
}
# màu áo (phần thân trên) — tiếng Việt "xanh" gộp nhiều lớp (xem src/rules.py)
COLORS = ["white", "black", "gray", "blue", "navy blue", "light blue", "green", "dark green", "red", "pink",
          "yellow", "orange", "brown", "purple", "beige"]
COLOR_T = ["a person wearing a {} shirt", "a person in a {} top", "someone wearing {} clothes"]
PATTERNS = ["plaid", "checkered", "striped", "plain"]
PATTERN_T = ["a person wearing a {} shirt", "a person in a {} top"]


def _class_vecs(enc, groups: dict[str, list[str]]) -> tuple[list[str], np.ndarray]:
    names, vecs = [], []
    for name, prompts in groups.items():
        v = enc.encode_text(prompts).mean(0)
        names.append(name)
        vecs.append(v / (np.linalg.norm(v) + 1e-8))
    return names, np.stack(vecs).astype(np.float32)


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", default=None, help="đường dẫn file trọng số SigLIP2 đã tải (mặc định: theo config)")
    args = ap.parse_args()
    cfg = load_config(None)
    d = Path(cfg["index_dir"]) / "people"
    m = dict(next(m for m in cfg["models"] if m["key"] == "siglip2"))
    if args.pretrained:
        m["pretrained"] = args.pretrained
    X = np.load(d / "emb_siglip2.npy").astype(np.float32)
    H = np.load(d / "emb_head_siglip2.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-8
    enc = OpenCLIPEncoder(m["arch"], m["pretrained"], "cpu", text_only=True)
    scale = float(enc.model.logit_scale.exp().item())
    print(f"[attrs] {len(X)} người, logit scale {scale:.1f}")

    gn, gv = _class_vecs(enc, GENDER)
    # giới tính: trung bình logit của toàn thân và vùng đầu (mặt/tóc thường rõ hơn ở vùng đầu)
    lg = scale * (0.5 * (X @ gv.T) + 0.5 * (H @ gv.T))
    p_woman = _softmax(lg)[:, gn.index("woman")]

    cn, cv = _class_vecs(enc, {c: [t.format(c) for t in COLOR_T] for c in COLORS})
    p_color = _softmax(scale * (X @ cv.T))
    pn, pv = _class_vecs(enc, {p: [t.format(p) for t in PATTERN_T] for p in PATTERNS})
    p_pattern = _softmax(scale * (X @ pv.T))

    out = d / "attrs_siglip2.npz"
    np.savez_compressed(out, p_woman=p_woman.astype(np.float32), p_color=p_color.astype(np.float32),
                        colors=np.array(cn), p_pattern=p_pattern.astype(np.float32), patterns=np.array(pn))
    print(f"[attrs] -> {out}")
    print(f"  tỉ lệ người được đoán là nữ (p>0.5): {np.mean(p_woman > 0.5):.1%}")
    top = np.bincount(p_color.argmax(1), minlength=len(cn))
    print("  màu áo hay gặp nhất:", ", ".join(f"{c} {n}" for c, n in sorted(zip(cn, top), key=lambda t: -t[1])[:8]))
    tp = np.bincount(p_pattern.argmax(1), minlength=len(pn))
    print("  hoạ tiết:", ", ".join(f"{p} {n}" for p, n in zip(pn, tp)))


if __name__ == "__main__":
    main()
