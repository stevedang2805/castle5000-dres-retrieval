"""Tab QA nên tìm ảnh bằng câu chữ nào và bằng model nào? Đo trên 30 câu có cảnh cụ thể của bench/qa_all.jsonl, chỉ cần CPU.

    python bench/qa_text_eval.py            # vector câu + bản dịch đã lưu ở bench/dot4 (dịch opus-mt như app trên Colab)

Câu chữ: EN viết tay (trần trên dịch) | mô tả viết tay | tách cũ (cắt từ chữ để hỏi tới hết câu) | tách mới (src/qa.scene_query:
chỉ bỏ từ để hỏi) | nguyên câu hỏi. Model: 2 CLIP (tab QA đang dùng) hoặc thêm Qwen3-VL-Embedding-2B.
Hạng tính ở mức sự kiện (±30 frame), mỗi câu chỉ tìm trong batch của nó, ngoài top-100 tính 0 — giống hệt bench/qa_bench.py phần A.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.opt_eval import Bench, Texts  # noqa: E402
from src import qa  # noqa: E402

KIND = {"scene_en": "EN viết tay", "scene": "mô tả viết tay", "tach": "tách cũ", "moi": "tách mới", "cau": "nguyên câu hỏi"}


def boot(d, n=10000, seed=0):
    """Chênh MRR trung bình và khoảng 90% khi rút lại theo câu."""
    i = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[i].mean(1)
    return float(d.mean()), float(np.quantile(m, .05)), float(np.quantile(m, .95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "bench" / "dot4"))
    ap.add_argument("--chi-tiet", action="store_true", help="in hạng từng câu")
    a = ap.parse_args()
    C = json.loads((Path(a.data) / "qa_cau.json").read_text(encoding="utf-8"))
    T = Texts([Path(a.data) / "qa_vectors.npz"])
    items = [json.loads(l) for l in open(ROOT / "bench" / "qa_all.jsonl", encoding="utf-8") if l.strip()]
    items = [it for it in items if it.get("scene")]
    lech = [it["id"] for it in items if qa.scene_query(it["question"]) != C["cau"][it["id"]]["moi"]]
    if lech:
        print("[!] src/qa.scene_query đã đổi sau khi mã hoá câu, số của 'tách mới' là của bản cũ:", " ".join(lech))
    with tempfile.TemporaryDirectory() as d:
        sets = {}
        for k in KIND:
            sets[k] = Path(d) / f"{k}.jsonl"
            sets[k].write_text("\n".join(json.dumps({"id": it["id"], "vi": it["question"], "targets": it["evidence"],
                                                     "batch": it.get("batch", "Batch3")}) for it in items), encoding="utf-8")
        b = Bench(sets=sets)
    vi = [("" if q["set"] == "scene_en" else C["cau"][q["id"]][q["set"]]) for q in b.q]
    en = [(C["cau"][q["id"]]["scene_en"] if q["set"] == "scene_en" else C["dich"].get(v, "")) for q, v in zip(b.q, vi)]
    comp = {}
    for k, lang in (("siglip2", "both"), ("dfn", "en"), ("qwen3vl", "both")):
        Q = [T.query(k, lang, v, e) for v, e in zip(vi, en)]
        thieu = [b.q[i]["id"] for i, x in enumerate(Q) if x is None]
        if thieu:
            raise SystemExit(f"thiếu vector {k} cho {thieu}")
        comp[k] = b.comp(k, Q)
        if k != "qwen3vl":
            comp["t_" + k] = b.comp(k, Q, tiles=True)
    two = comp["siglip2"] + comp["dfn"] + 0.5 * (comp["t_siglip2"] + comp["t_dfn"])
    R = {"2 CLIP": b.ev_ranks(two), "2 CLIP + Qwen 2B": b.ev_ranks(two + comp["qwen3vl"])}
    rr = {}
    for m, r in R.items():
        r = np.where(r <= 100, r, 10 ** 9)
        for k, name in KIND.items():
            x = r[b.set == k]
            rr[m, k] = 1 / x
            print(f"{m:<17} {name:<15} " + " ".join(f"R@{t} {np.mean(x <= t):.2f}" for t in (1, 5, 10, 20)) + f" MRR {np.mean(1 / x):.3f}"
                  + (" | " + " ".join(f"{q['id']}:{v if v < 10 ** 9 else '-'}" for q, v in zip([q for q in b.q if q['set'] == k], x))
                     if a.chi_tiet else ""), flush=True)
    print("\nChênh MRR (khoảng 90%, rút lại theo câu)")
    for ten, p, q in (("tách mới − tách cũ, 2 CLIP", ("2 CLIP", "tach"), ("2 CLIP", "moi")),
                      ("tách mới − tách cũ, thêm Qwen", ("2 CLIP + Qwen 2B", "tach"), ("2 CLIP + Qwen 2B", "moi")),
                      ("thêm Qwen, tách cũ", ("2 CLIP", "tach"), ("2 CLIP + Qwen 2B", "tach")),
                      ("thêm Qwen, tách mới", ("2 CLIP", "moi"), ("2 CLIP + Qwen 2B", "moi")),
                      ("thêm Qwen, nguyên câu hỏi", ("2 CLIP", "cau"), ("2 CLIP + Qwen 2B", "cau")),
                      ("cả hai thay đổi", ("2 CLIP", "tach"), ("2 CLIP + Qwen 2B", "moi"))):
        m, lo, hi = boot(rr[q] - rr[p])
        print(f"{ten:<32} {m:+.3f} ({lo:+.3f} … {hi:+.3f}) | tốt lên {int((rr[q] > rr[p]).sum())}, kém đi {int((rr[q] < rr[p]).sum())} / {len(items)}")


if __name__ == "__main__":
    main()
