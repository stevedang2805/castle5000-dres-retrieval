"""Đo hướng 3 (LLM viết lại câu truy vấn, bench/llm_rewrite.py) trên máy, không GPU, ~1 phút:

    python bench/llm_rewrite_eval.py --llm-cache bench/colab_20261204/text_cache_llm.npz

So 3 cách đưa phần TIẾNG ANH vào model (câu tiếng Việt gốc cho SigLIP2, giờ, số người giữ nguyên ở cả 3):
  dịch máy     : như app hiện tại (bản dịch trong --mt-cache, text_cache_v2)
  LLM viết lại : thay bản dịch bằng câu Qwen viết lại
  gộp cả hai   : trung bình điểm của 2 cách trên (gộp 2 truy vấn ở mức điểm, không cần mã hoá thêm)
Cùng cấu hình chốt (config.yaml: ô ảnh 0.5, giờ +2, số người +1, người 0). Báo cả bộ chỉnh (24 câu) và đề thi thật
(16 câu × 6 mốc gợi ý), kèm số câu tốt lên / xấu đi và kiểm định dấu (sign test) để khỏi đọc nhầm dao động ngẫu nhiên.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from ablation import components, evaluate, row  # noqa: E402
from benchmark import load_text_cache  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402

MT_CACHE = "bench/colab_20261203_v2/text_cache_v2.npz"


def sign_test(a, b):
    """a, b: hạng (None = ngoài top-300) của 2 cách trên cùng câu -> (tốt lên, xấu đi, p hai phía)."""
    rr = lambda r: 1.0 / r if r else 0.0  # noqa: E731
    up = sum(rr(y) > rr(x) for x, y in zip(a, b))
    down = sum(rr(y) < rr(x) for x, y in zip(a, b))
    n = up + down
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(up, down) + 1)) / 2 ** n) if n else 1.0
    return up, down, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mt-cache", default=MT_CACHE)
    ap.add_argument("--llm-cache", required=True)
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--out", default=None, help="CSV hạng từng câu (mặc định cạnh --llm-cache)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    s = cfg.get("search", {})
    v = {"tile": float(s.get("tile_weight", 0) or 0), "hour": float(s.get("hour_hint", 0) or 0),
         "count": float(s.get("count_prior", 0) or 0), "person": 0.0}
    eng = SearchEngine(cfg, load_text_models=False)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    load = lambda p: [json.loads(l) for l in open(ROOT / p, encoding="utf-8") if l.strip()]  # noqa: E731
    sets = {"CHỈNH (24 câu tự gán)": load(args.tune), "ĐỀ THI THẬT (16 câu × 6 mốc)": load(args.test)}

    comps = {}
    for name, cache in (("dịch máy", args.mt_cache), ("LLM viết lại", args.llm_cache)):
        trans = load_text_cache(eng, ROOT / cache if not Path(cache).is_absolute() else cache)
        missing = sum(1 for qs in sets.values() for q in qs if q["vi"] not in trans)
        print(f"[{name}] {len(trans)} câu trong cache, thiếu {missing} câu (thiếu -> dùng câu tiếng Anh tay nếu có)")
        comps[name] = {k: components(eng, None, pc, qs, trans) for k, qs in sets.items()}
    comps["gộp cả hai"] = {k: [{**a, "base": (a["base"] + b["base"]) / 2, "tile": (a["tile"] + b["tile"]) / 2}
                               for a, b in zip(comps["dịch máy"][k], comps["LLM viết lại"][k])] for k in sets}

    print(f"\nCấu hình: ô ảnh x{v['tile']}, giờ +{v['hour']}, số người +{v['count']}, người x0\n")
    per_q, rows = {}, []
    for k, qs in sets.items():
        print(f"=== {k} ===")
        ranks = {}
        for name in comps:
            img, ev = evaluate(eng, comps[name][k], v, pc, stems, events=True)
            ranks[name] = img
            r = row(name, img, ev, [q["id"] for q in qs])
            rows.append({"bộ": k, **r})
            hs = "  ".join(f"{c[4:]} {r[c]:.2f}" for c in r if c.startswith("MRR h"))
            print(f"  {name:<14} MRR {r['ảnh MRR']:.3f}  R@1 {r['ảnh R@1']:.2f}  R@10 {r['ảnh R@10']:.2f}  "
                  f"R@30 {r['ảnh R@30']:.2f}  sự kiện R@10 {r.get('sự kiện R@10', float('nan')):.2f}"
                  + (f"   | theo mốc: {hs}" if hs else ""))
        for name in ("LLM viết lại", "gộp cả hai"):
            up, down, p = sign_test(ranks["dịch máy"], ranks[name])
            print(f"  {name} so với dịch máy: tốt lên {up}, xấu đi {down}, bằng {len(qs) - up - down} (sign test p={p:.2f})")
        per_q[k] = pd.DataFrame({"id": [q["id"] for q in qs], **{f"hạng {n}": r for n, r in ranks.items()}})
        print()

    out = Path(args.out) if args.out else Path(args.llm_cache).with_name("llm_rewrite_eval.csv")
    pd.concat([d.assign(bộ=k) for k, d in per_q.items()]).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out.with_name(out.stem + "_tomtat.csv"), index=False)
    print(f"Hạng từng câu: {out}  |  tóm tắt: {out.with_name(out.stem + '_tomtat.csv')}")


if __name__ == "__main__":
    main()
