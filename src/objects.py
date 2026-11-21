"""Đếm người + vật thể (YOLO, 80 lớp COCO) trên 1 ảnh, có khung làm bằng chứng.

Dữ liệu do build_people.py tạo: index/people/people.csv (người) + index/people/objects.csv (vật khác).
Dùng cho câu QA kiểu "có bao nhiêu người / cốc / ghế trong cảnh …": tìm đúng ảnh trước, rồi đếm có bằng chứng.
Máy có thể sót vật bị che / nhầm vật nhỏ -> luôn nhìn lại ảnh có khung trước khi nộp.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

COLORS = [(255, 59, 48), (0, 122, 255), (52, 199, 89), (255, 149, 0), (175, 82, 222), (255, 204, 0),
          (90, 200, 250), (255, 45, 85)]


class ObjectIndex:
    def __init__(self, cfg: dict, engine):
        d = Path(cfg["index_dir"]) / "people"
        self.engine = engine
        frames = []
        if (d / "people.csv").exists():
            p = pd.read_csv(d / "people.csv")
            frames.append(p.assign(name="person")[["row", "name", "conf", "x1", "y1", "x2", "y2"]])
        if (d / "objects.csv").exists():
            frames.append(pd.read_csv(d / "objects.csv")[["row", "name", "conf", "x1", "y1", "x2", "y2"]])
        self.has_objects = (d / "objects.csv").exists()
        self.det = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["row", "name", "conf", "x1", "y1", "x2", "y2"])
        self.by_row = {r: g for r, g in self.det.groupby("row")}
        self.out_dir = Path(cfg["index_dir"]) / "object_boxes"

    def annotate(self, row: int, min_conf: float = 0.35, only: str = "") -> tuple[str, dict]:
        g = self.by_row.get(row)
        if g is None:
            g = self.det.iloc[0:0]
        g = g[g.conf >= min_conf]
        if only.strip():
            keep = {w.strip().lower() for w in only.split(",") if w.strip()}
            g = g[g.name.str.lower().isin(keep)]
        counts = g.name.value_counts().to_dict()
        names = sorted(counts, key=lambda n: -counts[n])
        color = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / f"{row}_{int(min_conf * 100)}_{abs(hash(only)) % 10**6}.jpg"
        with Image.open(self.engine.path(row)) as im:
            im = im.convert("RGB")
            d = ImageDraw.Draw(im)
            w = max(3, im.width // 320)
            try:
                font = ImageFont.load_default(size=max(14, im.width // 60))
            except TypeError:  # Pillow cũ
                font = ImageFont.load_default()
            for k, r in enumerate(g.itertuples(), 1):
                c = color[r.name]
                d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=c, width=w)
                label = f"{k}. {r.name} {r.conf:.2f}"
                x0, y0, x1, y1 = d.textbbox((r.x1, r.y1), label, font=font)
                d.rectangle([x0, y0, x1 + 6, y1 + 4], fill=c)
                d.text((r.x1 + 3, r.y1 + 2), label, fill=(255, 255, 255), font=font)
            im.save(out, quality=88)
        return str(out), counts
