"""Luật đếm người chặt hơn: câu nói "n người" -> cộng điểm cho ảnh máy đếm trong [n-lo, n+hi] (hiện dùng lo=3, hi=1,
chỉ khi n >= 4). Ca trượt KIS04 ("5 người…") có ảnh gần giống 6 người đứng trên đáp án → thử cửa sổ hẹp hơn / n nhỏ hơn.
Chọn trên bộ chỉnh, báo đề thi:

    python bench/count_window_eval.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation import components, row  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.search import SearchEngine, add_count_prior, load_person_counts  # noqa: E402

CHOSEN = {"tile": 0.5, "hour": 2.0}


def ranks(eng, comps, pc, stems, w, lo, hi, min_n):
    out = []
    for c in comps:
        s = c["base"] + CHOSEN["tile"] * c["tile"]
        s, mask = eng.apply_hours(s, c["mask"], c["hours"], CHOSEN["hour"])
        s = add_count_prior(s, pc, c["n_say"], w, min_n=min_n, lo=lo, hi=hi)
        order = [r for r, _ in eng.topk(s, 300, mask)]
        out.append(next((i + 1 for i, r in enumerate(order) if stems[r] in c["targets"]), None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    a = ap.parse_args()
    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, a.text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731
    tq, sq = load(a.tune), load(a.test)
    tc, sc = components(eng, people, pc, tq, tr), components(eng, people, pc, sq, tr)
    print("câu có số người:", sum(bool(c["n_say"]) for c in tc), "/", len(tc), "câu chỉnh;",
          sum(bool(c["n_say"]) for c in sc), "/", len(sc), "lượt đề thi")
    grid = list(itertools.product((0.5, 1.0, 2.0), ((3, 1), (2, 1), (1, 1), (1, 0), (0, 1), (0, 0)), (2, 3, 4)))
    res = []
    for w, (lo, hi), mn in grid:
        res.append((summarize(ranks(eng, tc, pc, stems, w, lo, hi, mn))["MRR"], w, lo, hi, mn))
    res.sort(key=lambda t: -t[0])
    show = [("đang dùng (w1, [n-3,n+1], n>=4)", 1.0, 3, 1, 4)] + [(f"#{i + 1} w{w} [n-{lo},n+{hi}] n>={mn}", w, lo, hi, mn)
                                                                 for i, (_, w, lo, hi, mn) in enumerate(res[:4])]
    for name, w, lo, hi, mn in show:
        t, s = ranks(eng, tc, pc, stems, w, lo, hi, mn), ranks(eng, sc, pc, stems, w, lo, hi, mn)
        r = row(name, s, [], [c["id"] for c in sc])
        print(f"{name:<36} CHỈNH MRR {summarize(t)['MRR']:.3f} | KIỂM MRR {r['ảnh MRR']:.3f} R@1 {r['ảnh R@1']:.3f} "
              f"R@10 {r['ảnh R@10']:.3f} R@30 {r['ảnh R@30']:.3f} | h1..h6 " + " ".join(f"{r[f'MRR h{h}']:.3f}" for h in range(1, 7)))


if __name__ == "__main__":
    main()
