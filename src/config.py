from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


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
