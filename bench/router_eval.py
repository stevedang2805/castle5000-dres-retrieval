"""Đo bộ điều phối mức 0 (src/router.py) trên đề thi thật + bộ chỉnh. Chạy trên máy, không GPU (text_cache + index/):

    python bench/router_eval.py                      # ~1 phút (chỉ chấm vài câu có cụm 'ảnh đầu/cuối')
    python bench/router_eval.py --dump-events bench/router_events.jsonl   # chỉ ghi các sự kiện đã tách (để mã hoá trên Colab)

A) Phát hiện: nhãn tay (đọc từng câu) so với router, ở mốc gợi ý cuối (h6) và mốc đầu tiên router thấy cụm.
B) Hành động 'ảnh đầu/cuối' (KIS08/13/15, đáp án chỉ 1 ảnh): giả lập người chọn ảnh đúng sự kiện (sự kiện đầu bảng có chứa đáp án)
   rồi bấm '↤ Đầu / Cuối đoạn khớp ↦' — như jump_extent ở app. Báo ảnh đáp án có đúng không, trước/sau khi nhảy.
C) Phủ định: số người máy đếm ở ảnh đáp án (gợi ý ô '👤 Số người' = 1-2 có giữ đáp án không).
D) Đo CHUỖI cần vector của từng sự kiện — chưa có trong text_cache, nên --dump-events ghi ra file để chạy benchmark.py --save-text-cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from src import router  # noqa: E402

TEXT_CACHE = "bench/colab_20261203/text_cache.npz"
BASE = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.25}  # cấu hình chốt (config.yaml)

# Nhãn tay đọc từ câu đầy đủ (h6) của 16 câu thi — KHÔNG lấy từ router. Phủ định: chỉ hình ảnh ("1 mình"), không tính
# 'khi không có gì để chiếu' (KIS11).
LABELS = {
    "chain": {"KIS01", "KIS03", "KIS05", "KIS16"},
    "position": {"KIS08": "last", "KIS13": "last", "KIS15": "first"},
    "negation": {"KIS03"},
}


def load(p):
    return [json.loads(line) for line in open(ROOT / p, encoding="utf-8") if line.strip()]


def qid(q):
    return q["id"].rsplit("_h", 1)[0]


def part_a(official):
    print("\n=== A) Phát hiện (nhãn tay vs router, câu đầy đủ h6) ===")
    full = {qid(q): q for q in official if q["id"].endswith("_h6")}
    pred = {k: router.plan(q["vi"]) for k, q in full.items()}
    tab = {"chain": {k for k, p in pred.items() if p.is_chain},
           "position": {k: p.position for k, p in pred.items() if p.position},
           "negation": {k for k, p in pred.items() if p.negation}}
    for name in ("chain", "position", "negation"):
        gold, got = LABELS[name], tab[name]
        gset, pset = set(gold), set(got)
        tp = len(gset & pset)
        ok_val = all(gold[k] == got[k] for k in gset & pset) if isinstance(gold, dict) else True
        print(f"  {name:<9} nhãn tay {sorted(gset)} | router {sorted(pset)} | đúng {tp}/{len(gset)}, thừa {len(pset - gset)}"
              f"{'' if ok_val else '  ⚠️ sai chiều đầu/cuối'}")
    print("  (16 câu; cỡ mẫu nhỏ — nhãn tay đọc sau khi biết câu, nên đây là KIỂM LUẬT chứ không phải ước lượng độ tổng quát)")

    print("\n  Cụm hiện ra từ mốc gợi ý nào (h1..h6, giây 0/50/…/250):")
    for k in sorted(full):
        first = {}
        for h in range(1, 7):
            q = next((x for x in official if x["id"] == f"{k}_h{h}"), None)
            if not q:
                continue
            p = router.plan(q["vi"])
            for name, hit in (("chain", p.is_chain), ("position", bool(p.position)), ("negation", bool(p.negation))):
                if hit and name not in first:
                    first[name] = f"h{h}"
        if first:
            print(f"    {k}: " + ", ".join(f"{n} từ {h}" for n, h in first.items()))


def part_b(eng, people, pc, tr, official, margins=(0.5, 1.0, 1.5, 2.0)):
    from ablation import components, score
    from benchmark import _event_has_target

    print("\n=== B) Hành động 'ảnh đầu/cuối': chọn ảnh đúng sự kiện rồi nhảy (jump_extent) ===")
    qs = [q for q in official if router.plan(q["vi"]).position]
    comps = components(eng, people, pc, qs, tr)
    stems = eng.meta.stem.to_numpy()
    rows = []
    for q, c in zip(qs, comps):
        pos = router.plan(q["vi"]).position
        s, mask = score(eng, c, BASE, pc)
        evs = eng.topk_events(s, 300, mask, gap=30)
        clicked, ev_rank = None, None
        for i, (r, _, _) in enumerate(evs):
            if _event_has_target(eng, r, c["targets"], 30):
                clicked, ev_rank = r, i + 1
                break
        if clicked is None:
            rows.append((q["id"], pos, None, None, {}))
            continue
        text_sc = c["base"] + BASE["tile"] * c["tile"]  # như app: text_scores(vi, en) với tile_weight của config
        res = {}
        for m in margins:
            a, b = eng.extent(text_sc, clicked, m)
            landed = a if pos == "first" else b
            res[m] = (stems[landed] in c["targets"], int(eng.frame[landed]) - min(int(t.rsplit('_', 1)[1]) for t in c["targets"]))
        rows.append((q["id"], pos, ev_rank, stems[clicked] in c["targets"], res))
    print(f"  {'câu':<10}{'cue':<7}{'hạng sự kiện':<14}{'ảnh chọn đúng?':<16}" + "".join(f"độ rộng {m:<5}" for m in margins))
    for qid_, pos, evr, ok, res in rows:
        cells = "".join(f"{'ĐÚNG' if res[m][0] else 'lệch ' + format(res[m][1], '+d'):<14}" for m in margins) if res else "(không có sự kiện đúng trong top-300)"
        print(f"  {qid_:<10}{pos:<7}{str(evr or '-'):<14}{'có' if ok else ('không' if ok is not None else '-'):<16}{cells}")
    done = [r for r in rows if r[4]]
    for m in margins:
        base = sum(1 for r in done if r[3])
        jump = sum(1 for r in done if r[4][m][0])
        print(f"  độ rộng {m}: ảnh chọn đúng {base}/{len(done)} → sau khi nhảy {jump}/{len(done)} (trên các mốc gợi ý có cụm đó)")


def part_c(eng, people, pc, tr, official, kis_all):
    from ablation import components, score

    print("\n=== C) Phủ định: máy đếm bao nhiêu người ở ảnh đáp án, và lọc '👤 Số người = 1-2' có giúp không? ===")
    stems = eng.meta.stem.to_numpy()
    idx = {s: i for i, s in enumerate(stems)}
    seen = set()
    for q in official + kis_all:
        p = router.plan(q["vi"])
        k = qid(q) if "_h" in q["id"] else q["id"]
        if not p.negation or k in seen:
            continue
        seen.add(k)
        cnt = [int(pc[idx[t]]) for t in q["targets"] if t in idx] if pc is not None else []
        print(f"  {k}: cụm {p.negation} → số người ở {len(cnt)} ảnh đáp án (máy đếm): "
              f"1 người {cnt.count(1)}, 2 người {cnt.count(2)}, khác {len(cnt) - cnt.count(1) - cnt.count(2)}")
    qs = [q for q in official if router.plan(q["vi"]).negation]
    if not qs or pc is None:
        return
    comps = components(eng, people, pc, qs, tr)
    keep = (pc >= 1) & (pc <= 2)
    print("  Hạng ảnh đáp án đầu tiên (ảnh) — chưa lọc → lọc 1–2 người:")
    for q, c in zip(qs, comps):
        s, mask = score(eng, c, BASE, pc)
        m2 = keep if mask is None else (mask & keep)
        out = []
        for m in (mask, m2):
            ranked = [r for r, _ in eng.topk(s, 300, m)]
            out.append(next((i + 1 for i, r in enumerate(ranked) if stems[r] in c["targets"]), None))
        print(f"    {q['id']}: {out[0] or '>300'} → {out[1] or '>300'}")


def dump_events(official, out):
    """Mỗi sự kiện đã tách của câu chuỗi -> 1 dòng truy vấn (đáp án = đáp án BTC của cả câu) để mã hoá trên Colab."""
    n = 0
    with open(ROOT / out, "w", encoding="utf-8") as f:
        for q in official:
            if not q["id"].endswith("_h6"):
                continue
            p = router.plan(q["vi"])
            if not p.is_chain:
                continue
            for i, t in enumerate(p.event_texts()):
                f.write(json.dumps({"id": f"{q['id']}_E{i + 1}", "vi": t, "en": "", "targets": q["targets"],
                                    "batch": q.get("batch", ""), "gap_before": ("" if i == 0 else p.gaps[i - 1])},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"Đã ghi {n} sự kiện -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-events", default=None)
    ap.add_argument("--text-cache", default=TEXT_CACHE)
    args = ap.parse_args()
    official, kis_all = load("bench/kis_official.jsonl"), load("bench/kis_all.jsonl")
    part_a(official)
    # bộ chỉnh: chỉ đếm cụm router bật lên, để xem có báo thừa không
    flags = {k: sum(1 for q in kis_all if getattr(router.plan(q["vi"]), k)) for k in ("events", "position", "negation")}
    print(f"\n  Bộ chỉnh ({len(kis_all)} câu tự gán): chuỗi {flags['events']}, ảnh đầu/cuối {flags['position']}, phủ định {flags['negation']}"
          f" — các câu đó: " + "; ".join(q['id'] for q in kis_all if router.plan(q['vi']).is_chain or router.plan(q['vi']).position or router.plan(q['vi']).negation))
    if args.dump_events:
        dump_events(official, args.dump_events)
        return
    from benchmark import load_text_cache
    from src.config import load_config
    from src.people import PeopleIndex
    from src.search import SearchEngine, load_person_counts

    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, args.text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    part_b(eng, people, pc, tr, official)
    part_c(eng, people, pc, tr, official, kis_all)


if __name__ == "__main__":
    main()
