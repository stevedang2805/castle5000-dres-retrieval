"""Gom kết quả 8B các máy trả về (bench/chay_8b.py) rồi đo ngay trên máy này, chỉ cần CPU.

    python bench/gop_8b.py <thư mục hoặc file> […] [--khong-do]

Nhận: file zip của notebook, rerank_scores_*8B*.json, part_*.npy, cau_8b*.npz; notebook .ipynb đã chạy hoặc .txt chép từ màn hình cũng được
(đọc các dòng #DIEM). Cùng 1 câu do 2 máy chấm thì báo mức lệch. Ghi ra bench/dot4/ và index/emb/qwen3vl8b/.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):  # Windows: in tiếng Việt ra file/pipe không bị UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RA, EMB = ROOT / "bench/dot4", ROOT / "index/emb/qwen3vl8b"
SETS = {"test": "bench/kis_official.jsonl", "tune": "bench/kis_all.jsonl", "dev": "bench/kis_dev45.jsonl"}


def files(p: Path):
    """(tên file, nội dung) của mọi file trong thư mục / zip / file lẻ."""
    for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                yield from ((Path(n).name, z.read(n)) for n in z.namelist() if not n.endswith("/"))
        elif f.is_file():
            yield f.name, f.read_bytes()


def tu_man_hinh(t: str) -> dict:
    """Điểm in trong output: '#DIEM <câu>|vi 08_1002=0.12,… #' (dòng dài có thể bị ngắt khi chép)."""
    out = {}
    for k, v in re.findall(r"#DIEM\s+(\S+\|\w+)\s+([^#]+?)\s*#", t):
        out[k] = {a: float(b) for a, b in (x.split("=") for x in re.sub(r"\s+", "", v).split(",") if "=" in x)}
    return out


def doc(ten: str, b: bytes) -> tuple[str, object]:
    if re.fullmatch(r"rerank_scores_.*8B.*\.json", ten):
        return "rerank", json.loads(b)
    if ten.endswith(".ipynb"):
        o = [x for c in json.loads(b)["cells"] for x in c.get("outputs", [])]
        return "rerank", tu_man_hinh("".join("".join(x.get("text", [])) for x in o))
    if ten.endswith(".txt"):
        return "rerank", tu_man_hinh(b.decode("utf-8", "replace"))
    if re.fullmatch(r"part_\d{4}\.npy", ten):
        return "part", np.load(io.BytesIO(b))
    if re.fullmatch(r"cau_8b.*\.npz", ten):
        return "cau", b
    return "", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vao", nargs="+")
    ap.add_argument("--khong-do", action="store_true", help="chỉ gom, không đo")
    a = ap.parse_args()
    RA.mkdir(parents=True, exist_ok=True)
    dst = RA / "rerank_scores_8b_vi.json"
    sc = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    n_anh = sum(1 for _ in open(ROOT / "index/meta.csv", encoding="utf-8")) - 1
    lech, co_emb = [], False
    for p in a.vao:
        for ten, b in files(Path(p)):
            loai, x = doc(ten, b)
            if loai == "rerank":
                for k, v in x.items():
                    chung = [abs(v[s] - sc[k][s]) for s in v if s in sc.get(k, {})]
                    lech += [max(chung)] if chung else []
                    sc[k] = {**v, **sc.get(k, {})}
            elif loai == "part":
                i = int(ten[5:9])
                can = min(n_anh, (i + 1) * 512) - i * 512
                if x.shape != (can, 4096) or not np.isfinite(x).all():
                    print(f"BỎ QUA {ten}: cỡ {x.shape}, cần ({can}, 4096)")
                    continue
                EMB.mkdir(parents=True, exist_ok=True)
                np.save(EMB / ten, x)
                co_emb = True
            elif loai == "cau":
                (RA / "cau_8b.npz").write_bytes(b)
                co_emb = True
    if sc:
        dst.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
    dem = {}
    for s, f in SETS.items():
        ids = [json.loads(l)["id"] + "|vi" for l in open(ROOT / f, encoding="utf-8") if l.strip()]
        dem[s] = (sum(i in sc for i in ids), len(ids))
    print("Reranker 8B: " + ", ".join(f"{s} {x}/{n} câu" for s, (x, n) in dem.items())
          + (f" | {len(lech)} câu 2 máy cùng chấm, lệch nhiều nhất {max(lech):.3f}" if lech else ""))
    n_part = (n_anh + 511) // 512
    thieu = [i for i in range(n_part) if not (EMB / f"part_{i:04d}.npy").exists()]
    cau = (RA / "cau_8b.npz").exists()
    print(f"Qwen 8B: {n_part - len(thieu)}/{n_part} phần ảnh" + (f", thiếu {thieu}" if thieu else "") + f", vector câu: {'có' if cau else 'chưa'}")
    if a.khong_do:
        return
    chung = ["--texts", "bench/dot3/text_vectors.npz", "--trans", "bench/dot3/translations.json"]
    if any(x == n for x, n in dem.values()):
        print("\n##### RERANKER 8B so với cấu hình đang dùng (reranker 2B)", flush=True)
        subprocess.run([sys.executable, "bench/rerank_opt3.py", "eval", *chung, "--scores", str(dst), "--partial", "--ref",
                        "bench/dot3/rerank_scores_2b_vi.json"], cwd=ROOT)
    if co_emb and not thieu and cau:
        (EMB / "info.json").write_text(json.dumps({"arch": "Qwen/Qwen3-VL-Embedding-8B", "pretrained": "hf", "max_side": 960, "n": n_anh}))
        print("\n##### QWEN 8B thay / thêm vào bản 2B", flush=True)
        subprocess.run([sys.executable, "bench/opt_eval.py", "--texts", "bench/dot3/text_vectors.npz", str(RA / "cau_8b.npz"),
                        *chung[2:]], cwd=ROOT)


if __name__ == "__main__":
    main()
