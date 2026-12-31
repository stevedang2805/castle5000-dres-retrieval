from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Windows: khi ghi kết quả ra file hoặc pipe, Python dùng bảng mã cp1252 nên in tiếng Việt bị UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure") and (_s.encoding or "").lower() not in ("utf-8", "utf8"):
        _s.reconfigure(encoding="utf-8")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # đường dẫn tương đối tính từ thư mục chứa config
    base = path.resolve().parent
    for k in ("data_root", "index_dir"):
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else (base / p).resolve())
    cfg.setdefault("device", "auto")
    cfg.setdefault("translate", True)
    cfg.setdefault("dres", {})
    cfg.setdefault("submission", {})
    return cfg
