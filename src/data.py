"""Quét thư mục ảnh và parse tên file dạng <video>_<frame>.jpg"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
NAME_RE = re.compile(r"^(?P<video>.+)_(?P<frame>\d+)$")


def parse_name(stem: str) -> tuple[str, int]:
    """'19_1394' -> ('19', 1394). Tên không đúng mẫu -> (stem, -1)."""
    m = NAME_RE.match(stem)
    if not m:
        return stem, -1
    return m.group("video"), int(m.group("frame"))


def scan_images(data_root: str | Path) -> pd.DataFrame:
    """Trả về DataFrame: relpath, batch, video, frame, stem (sắp xếp ổn định)."""
    root = Path(data_root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        if any(part.startswith((".", "__MACOSX")) for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root).as_posix()
        batch = p.relative_to(root).parts[0] if len(p.relative_to(root).parts) > 1 else ""
        video, frame = parse_name(p.stem)
        rows.append({"relpath": rel, "batch": batch, "video": video, "frame": frame, "stem": p.stem})
    return pd.DataFrame(rows, columns=["relpath", "batch", "video", "frame", "stem"])
