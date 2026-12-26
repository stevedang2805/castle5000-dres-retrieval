"""Đo CHUỖI do router (src/router.py) tách ra, trên đề thi thật — chạy trên Colab (cần model chữ, giống benchmark.py).

Với mỗi câu của bench/kis_official.jsonl mà router nhận là chuỗi ('sau đó' / 'trước đó'), so:
  nguyên câu     : tìm 1 lần bằng cả câu (cách lúc thi / cấu hình GỐC)
  E1, E2, ...    : tìm riêng từng sự kiện đã tách
  ATLAS α=0.01/0.05 : tìm chuỗi (eng.chain) rồi lấy chuỗi đầu tiên mà BẤT KỲ sự kiện nào trúng đáp án
Đáp án của BTC chỉ cho 1 ảnh/đoạn trong chuỗi (không nói là sự kiện nào) -> tiêu chí là 'trúng đáp án ở sự kiện bất kỳ'.
Hạng 'ảnh' = đúng frame BTC liệt kê; hạng 'sự kiện' = đáp án nằm trong ±gap frame quanh ảnh đại diện (đúng cách app hiện).
Giống đường chạy của app: text_scores + cộng giờ (search.hour_hint); KHÔNG cộng người / số người (app cũng không cộng
trong tìm chuỗi), nên cột 'nguyên câu' cũng không cộng để so công bằng.

    python bench/router_chain_eval.py --config config.colab.yaml --out router_chain.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import _event_has_target  # noqa: E402
from src import router  # noqa: E402
from src import translate as tr  # noqa: E402
from src.chain import translate_gap_phrase  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine  # noqa: E402
from src.timehint import parse_hours  # noqa: E402

ALPHAS = (0.01, 0.05)


def _en(text: str) -> str:
    en, src = tr.translate(text)
    return en if src != "lỗi" else ""


def _ranks(eng, s, mask, tg, stems, gap):
    """-> (hạng ảnh, hạng sự kiện) của đáp án trong kết quả tìm 1 câu."""
    ranked = [r for r, _ in eng.topk(s, 300, mask)]
    img = next((i + 1 for i, r in enumerate(ranked) if stems[r] in tg), None)
    ev = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=gap)]
    evr = next((i + 1 for i, r in enumerate(ev) if _event_has_target(eng, r, tg, gap)), None)
    return img, evr


def evaluate(eng, cfg, qs, gap=30, translate=_en):
    hv = cfg.get("search", {}).get("hour_hint", 0)
    hmode = "filter" if hv == "filter" else (float(hv or 0) or None)
    stems = eng.meta.stem.to_numpy()
    rows = []
    for q in qs:
        plan = router.plan(q["vi"])
        if not plan.is_chain:
            continue
        tg = set(q["targets"])
        texts = plan.event_texts()
        bounds = [translate_gap_phrase(g) if g else (0.0, 30.0) for g in plan.gaps]
        hrs = parse_hours(q["vi"])[0]
        base_mask = eng.mask("", q.get("batch", ""))

        def one(text):
            s = eng.text_scores(text, translate(text))
            return eng.apply_hours(s, base_mask, hrs, hmode)

        rec = {"id": q["id"], "số sự kiện": len(texts)}
        s, m = one(q["vi"])
        rec["nguyên câu: ảnh"], rec["nguyên câu: sự kiện"] = _ranks(eng, s, m, tg, stems, gap)
        S = []
        for i, t in enumerate(texts):
            s, m = one(t)
            S.append(s)
            rec[f"E{i + 1}: ảnh"], rec[f"E{i + 1}: sự kiện"] = _ranks(eng, s, m, tg, stems, gap)
        for lv in ("ảnh", "sự kiện"):  # tìm riêng từng sự kiện: lấy sự kiện cho hạng tốt nhất (cận trên của 'tìm riêng')
            v = [rec[f"E{i + 1}: {lv}"] for i in range(len(texts)) if rec[f"E{i + 1}: {lv}"] is not None]
            rec[f"tìm riêng, tốt nhất: {lv}"] = min(v) if v else None
        mask = m  # mặt nạ sau khi áp giờ (giống app: lọc giờ -> mask đổi, cộng điểm -> mask giữ nguyên)
        for a in ALPHAS:
            res = eng.chain(S, bounds, 50, mask, alpha=a, beta=a, dedup_gap=gap)
            rec[f"ATLAS {a}: ảnh"] = next((i + 1 for i, (rs, _) in enumerate(res)
                                           if any(stems[r] in tg for r in rs)), None)
            hit_at = [next((j + 1 for j, r in enumerate(rs) if _event_has_target(eng, r, tg, gap)), None)
                      for rs, _ in res]
            rec[f"ATLAS {a}: sự kiện"] = next((i + 1 for i, h in enumerate(hit_at) if h), None)
            rec[f"ATLAS {a}: trúng ở E"] = next((h for h in hit_at if h), None)
        rows.append(rec)
        print("  " + " | ".join(f"{k}: {v if v is not None else '-'}" for k, v in rec.items()), flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame):
    print("\nTóm tắt (R@1 / R@5 / MRR; '-' = ngoài top-300 hoặc không có chuỗi):")
    for c in df.columns[2:]:
        if c.endswith("trúng ở E") or (c[0] == "E" and c[1].isdigit()):  # cột từng sự kiện: chỉ để xem, không cộng gộp
            continue
        r = df[c].tolist()
        ok = lambda x: x is not None and x == x  # noqa: E731
        print(f"  {c:<26} R@1 {np.mean([ok(x) and x == 1 for x in r]):.2f}  "
              f"R@5 {np.mean([ok(x) and x <= 5 for x in r]):.2f}  MRR {np.mean([1 / x if ok(x) else 0 for x in r]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench/kis_official.jsonl")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--out", default="bench/router_chain.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tr.BACKEND = cfg.get("translate_backend", "auto")
    tr.OFFLINE_MODEL = cfg.get("translate_offline_model") or tr.OFFLINE_MODEL
    eng = SearchEngine(cfg, load_text_models=True)
    qs = [json.loads(l) for l in open(ROOT / args.bench, encoding="utf-8") if l.strip()]
    print(f"[router_chain] {sum(1 for q in qs if router.plan(q['vi']).is_chain)}/{len(qs)} câu được router nhận là chuỗi")
    df = evaluate(eng, cfg, qs, args.gap)
    df.to_csv(args.out, index=False)
    summarize(df)
    print(f"\nKết quả: {args.out}")


if __name__ == "__main__":
    main()
