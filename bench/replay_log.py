"""Chạy lại ĐÚNG các câu đội đã gõ lúc thi (query_log.jsonl) trên hệ thống hiện tại -> ảnh đúng của BTC lên hạng mấy.

    python bench/replay_log.py --config config.colab.yaml --export "Thi Chinh Thuc.json" --log query_log.jsonl

Mỗi lần tìm ở tab KIS trong khung giờ của 1 câu KIS chính thức được chạy lại với từng biến thể
(GỐC = như lúc thi, + ô ảnh, + giờ đọc từ câu, cả hai). Dùng nguyên câu tiếng Anh đã ghi trong log
(không dịch lại) để chỉ đo phần tìm kiếm. Kiểm tra: GỐC phải ra gần giống top-30 đã ghi lúc thi.

Kết quả từng câu: lần tìm SỚM NHẤT có ảnh BTC nhận ở top-K (mặc định 5) — giây thứ mấy — và điểm ước lượng
nếu nộp ngay lúc đó (công thức suy từ bảng điểm: bench/dres_export.py loss). In bảng markdown + ghi CSV.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.dres_export import _near, load, stem  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine  # noqa: E402
from src.timehint import parse_hours  # noqa: E402

KIS_PTS = (1000.0, -1.70)  # điểm ≈ 1000 − 1,70 × giây (R² 0,996 trên bảng điểm 16 đội) — dres_export.py loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--export", required=True, help="file JSON evaluation xuất từ DRES")
    ap.add_argument("--log", required=True, help="query_log.jsonl của app lúc thi")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gap", type=int, default=30, help="cửa sổ gom sự kiện như app (search.event_gap)")
    ap.add_argument("--lag", type=float, default=28.0, help="giây từ lúc tìm tới lúc nộp (trung vị của đội)")
    ap.add_argument("--out", default="bench/replay_results.csv")
    args = ap.parse_args()
    eng = SearchEngine(load_config(args.config))
    df, variants, sanity = replay(eng, args.export, args.log, args.k, args.gap, args.lag)
    df.to_csv(args.out, index=False)
    report(df, variants, sanity, args.k)
    print("\n->", args.out)


def replay(eng, export, log, k=5, gap=30, lag=28.0):
    stems = eng.meta.stem.to_numpy()
    d, tasks, _ = load(export)
    T = {t["id"]: t for t in tasks}
    Q = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]

    def ts(x):
        return dt.datetime.strptime(x["ts"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()

    variants = {"GỐC (lúc thi)": dict(tile=0.0, hour=None)}
    if eng.has_tiles:
        variants["+ ô ảnh"] = dict(tile=1.0, hour=None)
    variants["+ giờ từ câu"] = dict(tile=0.0, hour=1.0)
    if eng.has_tiles:
        variants["+ ô ảnh + giờ"] = dict(tile=1.0, hour=1.0)

    rows, sanity = [], []
    for r in sorted(d["tasks"], key=lambda r: r["started"]):
        t = T[r["templateId"]]
        if t["taskGroup"] != "KIS":
            continue
        s0, e0 = r["started"] / 1000, r["ended"] / 1000
        tg = {stem(x["item"]["name"]) for x in t["targets"] if x.get("item")}
        srch = [x for x in Q if x["kind"] == "search" and x.get("top30") is not None and s0 <= ts(x) <= e0
                and (x.get("vi") or x.get("en"))]
        for name, v in variants.items():
            best_ex, best_ev, first = None, None, None
            for x in srch:
                vi, en = x.get("vi") or "", x.get("en") or ""
                s = eng.text_scores(vi, en, True, tile_weight=v["tile"])
                mask = eng.mask((x.get("filter") or {}).get("videos", ""), (x.get("filter") or {}).get("batches", ""))
                s, mask = eng.apply_hours(s, mask, parse_hours(vi + " " + en)[0], v["hour"])
                if x.get("dedup", True):
                    top = [stems[i] for i, _, _ in eng.topk_events(s, 30, mask, gap=gap)]
                else:
                    top = [stems[i] for i, _ in eng.topk(s, 30, mask)]
                if name.startswith("GỐC"):
                    sanity.append(len(set(top) & set(x["top30"])) / max(len(x["top30"]), 1))
                ex = next((i + 1 for i, st in enumerate(top) if st in tg), None)
                ev = next((i + 1 for i, st in enumerate(top) if _near(st, tg, 40)), None)
                best_ex = ex if ex and (best_ex is None or ex < best_ex) else best_ex
                best_ev = ev if ev and (best_ev is None or ev < best_ev) else best_ev
                if ex and ex <= k and first is None:
                    first = ts(x) - s0
            pts = 0.0
            if first is not None and first + lag <= e0 - s0:
                pts = max(0.0, KIS_PTS[0] + KIS_PTS[1] * (first + lag))
            rows.append({"câu": t["name"], "biến thể": name, "số lần tìm": len(srch),
                         "hạng ảnh đúng tốt nhất": best_ex, "hạng sự kiện tốt nhất": best_ev,
                         f"lần đầu top-{k} (giây)": None if first is None else round(first),
                         "điểm ước lượng": round(pts)})
    return pd.DataFrame(rows), list(variants), sanity


def report(df, variants, sanity, k=5):
    print(f"Kiểm tra GỐC: trùng trung bình {np.mean(sanity):.0%} với top-30 đã ghi lúc thi "
          f"({len(sanity)} lần tìm) — thấp nghĩa là index/config đã khác lúc thi.\n")
    piv = df.pivot(index="câu", columns="biến thể", values="hạng ảnh đúng tốt nhất")
    print("Hạng ẢNH ĐÚNG tốt nhất qua các lần tìm (– = không vào top-30):")
    print(piv[variants].astype("object").fillna("–").to_string())
    tot = df.groupby("biến thể")["điểm ước lượng"].sum()
    hit = df.groupby("biến thể")[f"lần đầu top-{k} (giây)"].apply(lambda c: c.notna().sum())
    print(f"\nTổng {df['câu'].nunique()} câu KIS — số câu có ảnh đúng ở top-{k} kịp giờ / "
          "điểm KIS ước lượng nếu nộp ngay:")
    for name in variants:
        print(f"  {name:<16} {hit[name]:>2} câu   {tot[name]:>6.0f} điểm")


if __name__ == "__main__":
    main()
