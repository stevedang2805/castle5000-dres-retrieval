"""Thử mọi cách KẾT HỢP các tính năng (ô ảnh × giờ × số người × người khớp mô tả) — chọn trên bộ chỉnh tham số,
kiểm lại trên đề thi thật. Chạy trên máy cá nhân trong ~1 phút nhờ text_cache.npz (không cần model chữ, không GPU):

    python bench/ablation.py --text-cache bench/colab_20261203/text_cache.npz

Cách làm: tính 1 lần cho mỗi câu các thành phần điểm (điểm chữ đã gộp model, điểm ô ảnh, điểm người, giờ, số người),
rồi mỗi cấu hình chỉ là phép cộng vector -> thử được hàng trăm cấu hình.
Chọn cấu hình bằng MRR mức ẢNH trên --tune (mặc định bench/kis_all.jsonl, 24 câu) rồi báo số của chính cấu hình đó
trên --test (mặc định bench/kis_official.jsonl, 16 câu × 6 mốc gợi ý) — KHÔNG chọn thẳng trên đề thi.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import _event_has_target, load_text_cache, summarize  # noqa: E402
from src import translate as tr  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, _zscore, add_count_prior, load_person_counts  # noqa: E402
from src.timehint import mentioned_count, parse_hours  # noqa: E402

GRID = {"tile": (0.0, 0.25, 0.5, 0.75, 1.0, 1.5), "hour": (0.0, 1.0, 2.0), "count": (0.0, 1.0),
        "person": (0.0, 0.25, 0.5, 1.0)}


def components(eng, people, pcounts, qs, translations):
    """Mỗi câu -> các thành phần điểm (mảng N) + mask batch + đáp án."""
    out = []
    for q in qs:
        en = translations.get(q["vi"]) or q.get("en", "")  # bản dịch tự động như app thật; không có mới dùng dịch tay
        base = eng.text_scores(q["vi"], en, tile_weight=0)
        tile = eng.fuse(eng.tile_scores(q["vi"], en)) if eng.has_tiles else np.zeros(eng.N, np.float32)
        pers = _zscore(people.frame_scores(q["vi"], en, eng.N)) if people is not None else np.zeros(eng.N, np.float32)
        out.append({"id": q["id"], "base": base, "tile": tile, "person": pers,
                    "hours": parse_hours(q["vi"])[0], "n_say": mentioned_count(q["vi"]),
                    "mask": eng.mask("", q.get("batch", "")), "targets": set(q["targets"])})
    return out


def score(eng, c, v, pcounts):
    s = c["base"] + v["tile"] * c["tile"] + v["person"] * c["person"]
    s, mask = eng.apply_hours(s, c["mask"], c["hours"], v["hour"])
    if v["count"]:
        s = add_count_prior(s, pcounts, c["n_say"], v["count"])
    return s, mask


def evaluate(eng, comps, v, pcounts, stems, gap=30, events=False):
    img, ev = [], []
    for c in comps:
        s, mask = score(eng, c, v, pcounts)
        ranked = [r for r, _ in eng.topk(s, 300, mask)]
        img.append(next((i + 1 for i, r in enumerate(ranked) if stems[r] in c["targets"]), None))
        if events:
            evs = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=gap)]
            ev.append(next((i + 1 for i, r in enumerate(evs) if _event_has_target(eng, r, c["targets"], gap)), None))
    return img, ev


def row(name, img, ev, ids):
    out = {"cấu hình": name, **{f"ảnh {k}": v for k, v in summarize(img).items()}}
    if ev:
        out.update({f"sự kiện {k}": v for k, v in summarize(ev).items() if k in ("R@10", "MRR")})
    lv = [i.rsplit("_", 1)[-1] for i in ids]
    if all(x[:1] == "h" and x[1:].isdigit() for x in lv):
        for h in sorted(set(lv), key=lambda x: int(x[1:])):
            rr = [r for r, x in zip(img, lv) if x == h]
            out[f"MRR {h}"] = float(np.mean([1.0 / r if r else 0.0 for r in rr]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", default=None, help="text_cache.npz từ Colab (không có -> nạp model chữ)")
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--out", default="bench/ablation_results.csv")
    ap.add_argument("--top", type=int, default=10, help="in bao nhiêu cấu hình tốt nhất (theo bộ chỉnh)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    eng = SearchEngine(cfg, load_text_models=not args.text_cache)
    translations = load_text_cache(eng, args.text_cache) if args.text_cache else {}
    if not args.text_cache and cfg.get("translate"):
        tr.BACKEND = cfg.get("translate_backend", "auto")
        tr.OFFLINE_MODEL = cfg.get("translate_offline_model") or tr.OFFLINE_MODEL
    people = None
    if (Path(cfg["index_dir"]) / "people" / "people.csv").exists():
        from src.people import PeopleIndex

        people = PeopleIndex(cfg, eng)
    pcounts = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()

    def load(p):
        qs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if not args.text_cache:
            for q in qs:
                if not q.get("en") and q["vi"] not in translations:
                    en, src = tr.translate(q["vi"])
                    translations[q["vi"]] = en if src != "lỗi" else ""
        return qs

    tune_q, test_q = load(args.tune), load(args.test)
    tune_c = components(eng, people, pcounts, tune_q, translations)
    test_c = components(eng, people, pcounts, test_q, translations)
    print(f"[ablation] {len(tune_q)} câu chỉnh, {len(test_q)} câu kiểm, ô ảnh: {eng.has_tiles}, người: {people is not None}")

    keys = list(GRID)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    scored = []
    for v in configs:
        img, _ = evaluate(eng, tune_c, v, pcounts, stems)
        scored.append((summarize(img)["MRR"], summarize(img)["R@10"], v))
    scored.sort(key=lambda t: (-t[0], -t[1]))

    def name(v):
        parts = [f"ô ảnh x{v['tile']}" if v["tile"] else "", f"giờ +{v['hour']}" if v["hour"] else "",
                 f"số người +{v['count']}" if v["count"] else "", f"người x{v['person']}" if v["person"] else ""]
        return " + ".join(p for p in parts if p) or "GỐC (không tính năng nào)"

    base = {"tile": 0.0, "hour": 0.0, "count": 0.0, "person": 0.0}
    singles = [("GỐC (không tính năng nào)", base)]
    for k in keys:
        best_k = max((t for t in scored if all(t[2][kk] == 0 for kk in keys if kk != k) and t[2][k]),
                     key=lambda t: (t[0], t[1]), default=None)
        if best_k:
            singles.append((f"chỉ {name(best_k[2])}", best_k[2]))
    picks = singles + [(f"#{i + 1} " + name(v), v) for i, (_, _, v) in enumerate(scored[:args.top])]

    rows = []
    for nm, v in picks:
        ti, te = evaluate(eng, tune_c, v, pcounts, stems, events=True)
        si, se = evaluate(eng, test_c, v, pcounts, stems, events=True)
        rt = row(nm, ti, te, [c["id"] for c in tune_c])
        rs = row(nm, si, se, [c["id"] for c in test_c])
        rows.append({"cấu hình": nm, **{f"CHỈNH {k}": x for k, x in rt.items() if k != "cấu hình"},
                     **{f"KIỂM {k}": x for k, x in rs.items() if k != "cấu hình"}, **{f"w_{k}": v[k] for k in keys}})
        print(f"{nm:<48} CHỈNH MRR {rt['ảnh MRR']:.3f} R@10 {rt['ảnh R@10']:.2f} | KIỂM (đề thi) MRR {rs['ảnh MRR']:.3f} "
              f"R@1 {rs['ảnh R@1']:.2f} R@10 {rs['ảnh R@10']:.2f} R@30 {rs['ảnh R@30']:.2f} sự kiện R@10 "
              f"{rs.get('sự kiện R@10', float('nan')):.2f}")
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\n{len(configs)} cấu hình đã thử. Kết quả: {args.out}")


if __name__ == "__main__":
    main()
