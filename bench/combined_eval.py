"""Đo GỘP trên cùng một chỉ mục: 2 model vs 3 model (thêm Qwen3-VL-Embedding-2B) x cửa sổ đếm người cũ / mới, rồi
xuất ứng viên cho Qwen3-VL-Reranker xếp lại (bench/rerank_qwen3vl.py --dir <out-dir>).

Vì sao cần: số Qwen (0,348 -> 0,386) đo trên chỉ mục Colab, số reranker (0,350 -> 0,371) và cửa sổ đếm (0,353 -> 0,360)
đo trên máy cá nhân — không cộng dồn được.

Cần index/emb/qwen3vl (bench/qwen_embed.py, GPU). Vector câu lấy từ bench/text_cache_qwen.npz nên bước này không nạp
model nào:

    python bench/combined_eval.py --config config.verify.yaml --out-dir bench/combined

Quy tắc như cũ: trọng số chọn trên bộ chỉnh (24 câu), số báo là của đề thi (96 truy vấn). Bộ chỉnh không có câu nói số
người nên KHÔNG chọn được cửa sổ đếm — cả hai cửa sổ đều được in.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import load_text_cache, summarize  # noqa: E402
from qwen_embed import KEY, MODEL_ID  # noqa: E402
from qwen_test import components  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, add_count_prior, load_person_counts  # noqa: E402

CURRENT = {"q": 1.0, "tile": 0.5, "hour": 2.0, "count": 1.0}   # trọng số đang dùng (+ Qwen x1 như nhóm chọn)
GRID = {"q": (0.5, 1.0, 1.5), "tile": (0.25, 0.5, 1.0), "hour": (1.0, 2.0), "count": (0.0, 1.0)}
OLD_WIN, NEW_WIN = (3, 1), (1, 0)


def score(eng, c, v, win, pcounts):
    w = {"siglip2": 1.0, "dfn": 1.0, KEY: v["q"]}
    s = eng.fuse({"siglip2": c["siglip2"], "dfn": c["dfn"], KEY: c["qwen"]["both"]}, "zsum", weights=w)
    tiles = {k: t for k, t in c["tiles"].items() if w.get(k, 0)} if c["tiles"] else {}
    if v["tile"] and tiles:
        s = s + v["tile"] * eng.fuse(tiles, "zsum", weights=w)
    s, mask = eng.apply_hours(s, c["mask"], c["hours"], v["hour"])
    if v["count"]:
        s = add_count_prior(s, pcounts, c["n_say"], v["count"], lo=win[0], hi=win[1])
    return s, mask


def ranks(eng, comps, v, win, pcounts, stems):
    out = []
    for c in comps:
        s, mask = score(eng, c, v, win, pcounts)
        top = [r for r, _ in eng.topk(s, 300, mask)]
        out.append(next((i + 1 for i, r in enumerate(top) if stems[r] in c["targets"]), None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", default="bench/text_cache_qwen.npz")
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--out-dir", default="bench/combined")
    ap.add_argument("--k", type=int, default=30, help="số ứng viên đưa cho reranker")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if not any(m["key"] == KEY for m in cfg["models"]):
        cfg["models"].append({"key": KEY, "arch": MODEL_ID, "pretrained": "hf", "weight": 1.0, "query_lang": "both"})
    eng = SearchEngine(cfg, load_text_models=False)
    if not any(m["key"] == KEY for m in eng.models):
        sys.exit(f"chưa có chỉ mục ảnh Qwen ở {cfg['index_dir']}/emb/{KEY} — chạy bench/qwen_embed.py trước (GPU)")
    tr = load_text_cache(eng, a.text_cache)
    pcounts = load_person_counts(cfg["index_dir"], eng.N)
    if pcounts is None:
        sys.exit("thiếu index/people/people.csv — không đo được ưu tiên số người")
    stems, rel = eng.meta.stem.to_numpy(), eng.meta.relpath.to_numpy()

    def load(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    tune_q, test_q = load(a.tune), load(a.test)
    tune_c, _ = components(eng, tune_q, tr, False)
    test_c, _ = components(eng, test_q, tr, False)
    lines = []

    def say(s):
        print(s)
        lines.append(s)

    def report(name, v, win):
        t = summarize(ranks(eng, tune_c, v, win, pcounts, stems))
        m = summarize(ranks(eng, test_c, v, win, pcounts, stems))
        say(f"{name:<34} CHỈNH MRR {t['MRR']:.3f} | KIỂM MRR {m['MRR']:.3f}  R@1 {m['R@1']:.3f}  R@5 {m['R@5']:.3f}  "
            f"R@10 {m['R@10']:.3f}  R@30 {m['R@30']:.3f}   " + " ".join(f"{k}={x}" for k, x in v.items()))

    two = dict(CURRENT, q=0.0)
    report("2 model, cửa sổ đếm cũ [3,1]", two, OLD_WIN)
    report("2 model, cửa sổ đếm mới [1,0]", two, NEW_WIN)
    report("3 model, cửa sổ đếm cũ [3,1]", CURRENT, OLD_WIN)
    report("3 model, cửa sổ đếm mới [1,0]", CURRENT, NEW_WIN)

    # chọn lại trọng số cho 3 model trên bộ chỉnh; hoà điểm -> giữ bộ đang dùng
    def tune_mrr(v):
        return round(summarize(ranks(eng, tune_c, v, NEW_WIN, pcounts, stems))["MRR"], 6)

    grid = [dict(zip(GRID, x)) for x in itertools.product(*GRID.values())]
    best = max([CURRENT] + grid, key=tune_mrr)   # max giữ phần tử đầu khi bằng nhau
    report("3 model, trọng số chọn lại", best, NEW_WIN)

    # ứng viên cho reranker: cố định cấu hình "3 model, cửa sổ mới, trọng số đang dùng" (định trước, không nhìn đề thi)
    cands = []
    for split, qs, comps in (("tune", tune_q, tune_c), ("test", test_q, test_c)):
        for q, c in zip(qs, comps):
            s, mask = score(eng, c, CURRENT, NEW_WIN, pcounts)
            cands.append({"split": split, "id": q["id"], "vi": q["vi"], "en": tr.get(q["vi"]) or q.get("en", ""),
                          "targets": q["targets"],
                          "cand": [[int(r), stems[r], rel[r], float(x)] for r, x in eng.topk(s, a.k, mask)]})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rerank_candidates.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
    (out / "combined_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {out / 'combined_results.txt'} và {out / 'rerank_candidates.json'} (top-{a.k})")


if __name__ == "__main__":
    main()
