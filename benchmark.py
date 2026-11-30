"""Benchmark truy vấn KIS trên bộ test có đáp án (mặc định bench/kis_batch3.jsonl).

    python benchmark.py                                  # dùng config.yaml
    python benchmark.py --config config.colab.yaml --bench bench/kis_batch3.jsonl

Đo từng biến thể, mỗi lần CHỈ đổi 1 yếu tố so với cấu hình gốc (config.yaml):
  model đơn lẻ / trọng số / zsum vs rrf / câu VI vs EN dịch tự động vs EN dịch tay /
  tách câu / query_mode avg vs multi.
Chỉ số: R@1/5/10/20/30 và MRR ở mức ẢNH (không gom) và mức SỰ KIỆN (gom ảnh gần nhau, đúng luật KIS:
nộp ảnh nào trong sự kiện cũng đúng), thời gian chấm điểm mỗi truy vấn.
Tìm kiếm bị giới hạn trong batch của câu hỏi (ảnh ở batch khác chưa được kiểm tra đáp án).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import translate as tr
from src.config import load_config
from src.search import SearchEngine, add_person_scores

KS = (1, 5, 10, 20, 30)


def first_hit_rank(ranked_rows, targets: set, stems) -> int | None:
    for i, r in enumerate(ranked_rows):
        if stems[r] in targets:
            return i + 1
    return None


def summarize(ranks: list) -> dict:
    out = {f"R@{k}": np.mean([r is not None and r <= k for r in ranks]) for k in KS}
    out["MRR"] = np.mean([1.0 / r if r else 0.0 for r in ranks])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench/kis_batch3.jsonl")
    ap.add_argument("--gap", type=int, default=30, help="cửa sổ gom sự kiện (frame index)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--snapshot", default=None,
                    help="ghi hạng sự kiện + top-10 của cấu hình GỐC từng câu ra file JSON (để so lần sau)")
    ap.add_argument("--compare", default=None,
                    help="file snapshot cũ: in câu nào tốt lên / tệ đi so với lần đó")
    ap.add_argument("--vlm-rerank", type=int, default=0,
                    help="N > 0: đo thêm 'GỐC + kiểm chứng VLM top-N sự kiện' (cần GPU, chậm)")
    ap.add_argument("--chain", default=None,
                    help="bộ câu chuỗi 'A rồi B' (vd bench/chain_set.jsonl): đo ATLAS so với chỉ tìm sự kiện cuối")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr.BACKEND = cfg.get("translate_backend", "auto")
    eng = SearchEngine(cfg)
    stems = eng.meta.stem.to_numpy()
    qs = [json.loads(l) for l in open(args.bench, encoding="utf-8") if l.strip()]
    keys = [m["key"] for m in eng.models]
    have = set(stems)
    for q in qs:
        missing = [t for t in q["targets"] if t not in have]
        if missing:
            raise SystemExit(f"Câu {q['id']}: đáp án {missing} không có trong index — kiểm tra data_root/batch")

    # --- dịch tự động 1 lần cho mọi câu (đo riêng thời gian dịch)
    auto_en, t_tr, src_count = {}, [], {}
    if cfg.get("translate"):
        for q in qs:
            t0 = time.time()
            en, src = tr.translate(q["vi"])
            t_tr.append(time.time() - t0)
            auto_en[q["id"]] = en if src != "lỗi" else ""
            src_count[src] = src_count.get(src, 0) + 1
        print(f"[dịch] nguồn: {src_count}, trung bình {np.mean(t_tr) * 1000:.0f} ms/câu")

    people = None
    if (Path(cfg["index_dir"]) / "people" / "people.csv").exists():
        try:
            from src.people import PeopleIndex

            people = PeopleIndex(cfg, eng)
        except Exception as e:
            print("[benchmark] không nạp được chỉ mục người -> bỏ biến thể '+ người':", e)
    base = dict(lang="en_auto" if auto_en and any(auto_en.values()) else "en_manual",
                weights=None, fusion=None, split=True, query_mode=None,
                person=float(cfg.get("search", {}).get("person_weight", 0) or 0))
    variants = [("GỐC (config)", {})]
    for k in keys:
        variants.append((f"chỉ {k}", {"weights": {kk: (1.0 if kk == k else 0.0) for kk in keys}}))
    if len(keys) > 1:
        for k in keys:
            variants.append((f"{k} x1.5", {"weights": {k: 1.5}}))
        variants.append(("rrf", {"fusion": "rrf"}))
    variants += [("chỉ câu VI", {"lang": "vi"}), ("VI + EN dịch tay", {"lang": "en_manual"}),
                 ("không tách câu", {"split": False}), ("query_mode multi", {"query_mode": "multi"})]
    if auto_en and base["lang"] != "en_auto":
        variants.append(("VI + EN dịch tự động", {"lang": "en_auto"}))
    if people is not None:  # cộng điểm "người khớp mô tả nhất trong ảnh" (search.person_weight)
        variants += [(f"+ người x{w}", {"person": w}) for w in (0.5, 1.0) if w != base["person"]]

    rows = []
    snap = {}  # cấu hình GỐC: id -> {hạng sự kiện, top-10 sự kiện}
    for name, change in variants:
        v = {**base, **change}
        img_r, evp_r, ev_r, lat = [], [], [], []
        for q in qs:
            en = {"vi": "", "en_manual": q["en"], "en_auto": auto_en.get(q["id"], "")}[v["lang"]]
            mask = eng.mask("", q.get("batch", ""))
            t0 = time.time()
            s = eng.text_scores(q["vi"], en, v["split"], v["fusion"], v["weights"], v["query_mode"])
            if v["person"] and people is not None:
                s = add_person_scores(s, people.frame_scores(q["vi"], en, eng.N), v["person"])
            lat.append(time.time() - t0)
            tg = set(q["targets"])
            ranked = [r for r, _ in eng.topk(s, 300, mask)]
            img_r.append(first_hit_rank(ranked, tg, stems))
            near = lambda r: _event_has_target(eng, r, tg, args.gap)
            evp_r.append(next((i + 1 for i, r in enumerate(ranked) if near(r)), None))
            ev = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=args.gap)]
            ev_rank = next((i + 1 for i, r in enumerate(ev) if near(r)), None)
            ev_r.append(ev_rank)
            if not snap.get(q["id"]) and name.startswith("GỐC"):
                snap[q["id"]] = {"event_rank": ev_rank, "top10": [str(stems[r]) for r in ev[:10]],
                                 "_scores": s, "_mask": mask, "_en": en}
        row = {"biến thể": name, **{f"ảnh {k}": v_ for k, v_ in summarize(img_r).items()},
               **{f"sk-không-gom {k}": v_ for k, v_ in summarize(evp_r).items()},
               **{f"sự kiện {k}": v_ for k, v_ in summarize(ev_r).items()},
               "ms/truy vấn": np.mean(lat) * 1000}
        row["hạng ảnh từng câu"] = " ".join(str(r) if r else "-" for r in img_r)
        rows.append(row)
        print(f"{name:<22} ẢNH R@1 {row['ảnh R@1']:.2f} R@5 {row['ảnh R@5']:.2f} R@10 {row['ảnh R@10']:.2f} "
              f"R@30 {row['ảnh R@30']:.2f} MRR {row['ảnh MRR']:.3f} | SỰ KIỆN không gom/gom: R@5 "
              f"{row['sk-không-gom R@5']:.2f}/{row['sự kiện R@5']:.2f} R@10 {row['sk-không-gom R@10']:.2f}/"
              f"{row['sự kiện R@10']:.2f} MRR {row['sk-không-gom MRR']:.3f}/{row['sự kiện MRR']:.3f} | "
              f"{row['ms/truy vấn']:.0f} ms | hạng: {row['hạng ảnh từng câu']}")
    if args.vlm_rerank > 0:
        rows.append(_vlm_rerank_row(cfg, eng, qs, snap, stems, args.vlm_rerank, args.gap))
    df = pd.DataFrame(rows)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in snap.items()}
    old = json.loads(Path(args.compare).read_text(encoding="utf-8")) if args.compare else None  # đọc trước khi ghi đè
    if args.snapshot:
        Path(args.snapshot).write_text(json.dumps({"bench": args.bench, "time": time.strftime("%Y-%m-%d %H:%M"),
                                                   "queries": clean}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        print(f"[snapshot] đã ghi {args.snapshot}")
    if old is not None:
        _compare(old, clean)
    out = Path(args.out or f"bench/results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(out, index=False)
    print(f"\n{len(qs)} câu hỏi, model: {keys}. Kết quả: {out}")
    if args.chain:
        cdf = _chain_eval(eng, args.chain, args.gap)
        cout = out.with_name(out.stem + "_chain.csv")
        cdf.to_csv(cout, index=False)
        print(f"Kết quả chuỗi: {cout}")


def _chain_eval(eng, path: str, gap: int) -> pd.DataFrame:
    """Câu chuỗi E1 -> E2 -> ...: so ATLAS (2 mức phạt) với cách cũ 'chỉ tìm câu của sự kiện cuối'.
    Hạng chuỗi = vị trí của chuỗi đầu tiên có MỌI sự kiện nằm trong ±gap frame quanh đáp án của nó;
    hạng sự kiện cuối = chuỗi đầu tiên có sự kiện cuối trúng (thường là ảnh đề KIS hỏi)."""
    from src.chain import translate_gap_phrase

    cs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

    def hit(row, targets):
        return _event_has_target(eng, row, set(targets), gap)

    rows = []
    for c in cs:
        mask = eng.mask("", c.get("batch", ""))
        S = [eng.text_scores(e["vi"], e["en"]) for e in c["events"]]
        bounds = [translate_gap_phrase(p) for p in c["phrases"]]
        last = c["events"][-1]["targets"]
        ev = [r for r, _, _ in eng.topk_events(S[-1], 300, mask, gap=gap)]
        rec = {"id": c["id"], "số sự kiện": len(S),
               "chỉ sự kiện cuối: hạng": next((i + 1 for i, r in enumerate(ev) if hit(r, last)), None)}
        for alpha in (0.01, 0.05):
            res = eng.chain(S, bounds, 50, mask, alpha=alpha, beta=alpha, dedup_gap=gap)
            all_ok = next((i + 1 for i, (rs, _) in enumerate(res)
                           if all(hit(r, e["targets"]) for r, e in zip(rs, c["events"]))), None)
            last_ok = next((i + 1 for i, (rs, _) in enumerate(res) if hit(rs[-1], last)), None)
            rec[f"ATLAS α={alpha}: hạng chuỗi"] = all_ok
            rec[f"ATLAS α={alpha}: hạng sự kiện cuối"] = last_ok
        rows.append(rec)
        print("  [chuỗi] " + " | ".join(f"{k}: {v if v is not None else '-'}" for k, v in rec.items()))
    df = pd.DataFrame(rows)
    for col in df.columns[2:]:
        r = df[col].tolist()
        print(f"  {col:<34} R@1 {np.mean([x == 1 for x in r]):.2f}  R@5 "
              f"{np.mean([x is not None and x == x and x <= 5 for x in r]):.2f}  MRR "
              f"{np.mean([1 / x if x is not None and x == x else 0 for x in r]):.3f}")
    return df


def _compare(old: dict, new: dict):
    """So hạng sự kiện của cấu hình GỐC với 1 lần chạy trước: câu nào tốt lên / tệ đi / đổi top-10."""
    print(f"\n=== So với snapshot {old.get('time', '?')} ===")
    better = worse = same = 0
    for qid, n in new.items():
        o = old.get("queries", {}).get(qid)
        if o is None:
            print(f"  + {qid}: câu mới, hạng {n['event_rank'] or '-'}")
            continue
        a, b = o["event_rank"] or 10 ** 6, n["event_rank"] or 10 ** 6
        mark = "↑ tốt lên" if b < a else ("↓ TỆ ĐI" if b > a else "=")
        better, worse, same = better + (b < a), worse + (b > a), same + (b == a)
        moved = "" if o["top10"] == n["top10"] else " (top-10 đổi thứ tự)"
        if b != a or moved:
            print(f"  {mark:<9} {qid}: hạng {o['event_rank'] or '-'} → {n['event_rank'] or '-'}{moved}")
    print(f"  Tổng: {better} câu tốt lên, {worse} câu tệ đi, {same} câu giữ nguyên hạng.")


def _vlm_rerank_row(cfg, eng, qs, snap, stems, n, gap) -> dict:
    """GỐC + kiểm chứng VLM: xếp lại top-N sự kiện theo P(Yes) của VLM rồi đo hạng sự kiện."""
    from src.vlm import VLMAssistant

    vlm = VLMAssistant(cfg.get("vlm", {}) or {})
    ranks, lat = [], []
    for q in qs:
        s, mask = snap[q["id"]]["_scores"], snap[q["id"]]["_mask"]
        ev = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=gap)]
        top = ev[:n]
        t0 = time.time()
        p = vlm.verify(q["vi"], [eng.path(r) for r in top])
        lat.append(time.time() - t0)
        order = sorted(range(len(top)), key=lambda i: (-round(p[i], 2), i))
        ev = [top[i] for i in order] + ev[n:]
        tg = set(q["targets"])
        r = next((i + 1 for i, row in enumerate(ev) if _event_has_target(eng, row, tg, gap)), None)
        ranks.append(r)
        print(f"  [VLM] {q['id']}: hạng sự kiện {snap[q['id']]['event_rank'] or '-'} → {r or '-'} ({lat[-1]:.1f}s)")
    out = {"biến thể": f"GỐC + kiểm chứng VLM top-{n}", **{f"sự kiện {k}": v for k, v in summarize(ranks).items()},
           "ms/truy vấn": np.mean(lat) * 1000, "hạng ảnh từng câu": " ".join(str(r) if r else "-" for r in ranks)}
    print(f"GỐC + VLM top-{n}: SỰ KIỆN R@1 {out['sự kiện R@1']:.2f} R@5 {out['sự kiện R@5']:.2f} "
          f"R@10 {out['sự kiện R@10']:.2f} MRR {out['sự kiện MRR']:.3f} | {np.mean(lat):.1f} s/câu")
    return out


def _event_has_target(eng, rep_row, targets, gap) -> bool:
    """Sự kiện của ảnh đại diện = các ảnh cùng video, |frame - frame_đại_diện| <= gap.
    Trúng nếu sự kiện đó chứa 1 đáp án (người dùng nhìn thấy nó ở dải frame lân cận khi click)."""
    v, f = eng.video[rep_row], eng.frame[rep_row]
    for t in targets:
        tv, tf = t.rsplit("_", 1)
        if tv == v and abs(int(tf) - f) <= gap:
            return True
    return False


if __name__ == "__main__":
    main()
