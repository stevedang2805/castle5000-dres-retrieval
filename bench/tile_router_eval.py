"""Router luật cho trọng số ô ảnh: trần oracle (upgrade_v2.py --oracle-tile) cho thấy núm đáng định tuyến nhất là trọng
số ô ảnh. Ở đây thử router KHÔNG nhìn đáp án: chọn trọng số ô theo nội dung câu, tham số chọn trên bộ chỉnh, báo đề thi.

    R-vật : câu nhắc đồ vật (bảng OBJ_VI_OPEN) -> ô ảnh = a, không -> b   (bộ chỉnh: 12/24 câu có vật)
    R-người: câu tả người (nam/nữ, áo, số người) mà không nhắc vật -> a, còn lại -> b

    python bench/tile_router_eval.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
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
from src.rules import OBJ_VI_OPEN, open_object_groups, parse  # noqa: E402
from src.search import SearchEngine, add_count_prior, load_person_counts  # noqa: E402

GRID = (0.0, 0.25, 0.5, 1.0, 2.0)


def route_obj(q):
    return bool(open_object_groups(q["vi"], OBJ_VI_OPEN))


def route_people(q):
    p = parse(q["vi"])
    return bool(p.n_women or p.n_men or p.clothes) and not route_obj(q)


def ranks(eng, comps, qs, pc, stems, route, a, b, lo, hi):
    out = []
    for c, q in zip(comps, qs):
        w = a if route(q) else b
        s = c["base"] + w * c["tile"]
        s, mask = eng.apply_hours(s, c["mask"], c["hours"], 2.0)
        s = add_count_prior(s, pc, c["n_say"], 1.0, lo=lo, hi=hi)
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
    lo, hi = (cfg.get("search", {}).get("count_window") or [3, 1])[:2]
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, a.text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731
    tq, sq = load(a.tune), load(a.test)
    tc, sc = components(eng, people, pc, tq, tr), components(eng, people, pc, sq, tr)
    ids = [c["id"] for c in sc]
    print(f"cửa sổ đếm người [n-{lo}, n+{hi}] (config)")

    def show(name, route, x, y):
        t = summarize(ranks(eng, tc, tq, pc, stems, route, x, y, lo, hi))["MRR"]
        r = row(name, ranks(eng, sc, sq, pc, stems, route, x, y, lo, hi), [], ids)
        print(f"{name:<44} CHỈNH MRR {t:.3f} | KIỂM MRR {r['ảnh MRR']:.3f} R@1 {r['ảnh R@1']:.3f} R@10 {r['ảnh R@10']:.3f} "
              f"R@30 {r['ảnh R@30']:.3f} | h1..h6 " + " ".join(f"{r[f'MRR h{h}']:.3f}" for h in range(1, 7)))

    show("không router (ô 0.5 cho mọi câu)", route_obj, 0.5, 0.5)
    for rname, route in (("R-vật", route_obj), ("R-người", route_people)):
        print(f"{rname}: bộ chỉnh {sum(map(route, tq))}/{len(tq)} câu, đề thi {sum(map(route, sq))}/{len(sq)} lượt rơi vào nhánh a")
        res = sorted(((summarize(ranks(eng, tc, tq, pc, stems, route, x, y, lo, hi))["MRR"], -abs(x - 0.5) - abs(y - 0.5), x, y)
                      for x, y in itertools.product(GRID, GRID)), reverse=True)
        for _, _, x, y in res[:3]:
            show(f"{rname}: a={x} (nhánh a) / b={y}", route, x, y)


if __name__ == "__main__":
    main()
