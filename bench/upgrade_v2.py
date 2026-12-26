"""Đo các NÂNG CẤP đợt 2 (12/2026) trên cùng khung ablation: chọn trọng số trên bộ chỉnh (kis_all, 24 câu),
báo số của chính cấu hình đó trên đề thi thật (kis_official, 16 câu × 6 mốc gợi ý). Chạy CPU, vài phút:

    python bench/upgrade_v2.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz

Thành phần mới (đều cộng MỀM vào điểm của cấu hình đang dùng: ô ảnh 0.5 + giờ 2.0 + số người 1.0):
  rule_gender  — câu nói "1 nữ và 4 nam", "người phụ nữ" -> phạt ảnh THIẾU nữ/nam (giới tính zero-shot từng người)
  rule_cloth   — "người đàn ông mặc áo xanh", "sơ mi kẻ ô" -> người khớp màu/hoạ tiết áo (+ giới tính) trong ảnh
  rule_obj     — "tủ lạnh", "máy tính", "bồn rửa" -> ảnh có vật đó (YOLO, trọng số IDF)
  rule_alone   — "1 mình", "không có ai" -> ảnh ≤ 1 người
  rule_oobj    — vật NGOÀI COCO ("quả dứa", "thớt", "ấm trà", "khăn"...) -> độ tin cậy YOLOE prompt-free (bench/yoloe_tags.py)
  q3           — model nhúng đa phương thức 2 tỷ tham số Qwen3-VL-Embedding-2B (nếu đã chạy bench/build_qwen3vl.py)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation import components, row, score  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.rules import OpenObjectScorer, RuleScorer, parse  # noqa: E402
from src.search import SearchEngine, _zscore, load_embeddings, load_person_counts  # noqa: E402

CHOSEN = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}
GRID = {"gender": (0.0, 0.25, 0.5, 1.0), "cloth": (0.0, 0.5, 1.0, 2.0), "obj": (0.0, 0.5, 1.0),
        "alone": (0.0, 0.5, 1.0), "oobj": (0.0, 0.5, 1.0, 2.0), "q3": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)}
RULE_KEYS = ("gender", "cloth", "obj", "alone", "oobj")
NEUTRAL = {"tile": CHOSEN["tile"]}  # giá trị "không đổi gì" của từng núm (mặc định 0)


def q3_scores(index_dir: Path, cache: Path, qs, translations, mode: str, key: str = "qwen3vl2b"):
    """Điểm Qwen3-VL-Embedding cho từng câu (z-score), None nếu chưa có embedding/câu."""
    d = index_dir / "emb" / key
    if not cache.exists() or not any(d.glob("part_*.npy")):
        return None
    E = load_embeddings(d)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    c = np.load(cache, allow_pickle=True)
    vec = dict(zip([str(t) for t in c["texts"]], c["vecs"].astype(np.float32)))
    out = []
    for q in qs:
        en = translations.get(q["vi"]) or q.get("en", "")
        texts = {"vi": [q["vi"]], "en": [en], "both": [q["vi"], en]}[mode]
        v = [vec[t] for t in texts if t and t in vec]
        if not v:
            return None
        v = np.mean(v, 0)
        out.append(_zscore(E @ (v / (np.linalg.norm(v) + 1e-8))))
    return out


def evaluate(eng, comps, v, pcounts, stems, events=False, gap=30):
    img, ev = [], []
    w = {**CHOSEN, "tile": v.get("tile", CHOSEN["tile"])}
    for c in comps:
        s, mask = score(eng, c, w, pcounts)
        for k in RULE_KEYS:
            if v.get(k):
                s = s + v[k] * c["rule"][k]
        if v.get("q3") and c.get("q3") is not None:
            s = s + v["q3"] * c["q3"]
        ranked = [r for r, _ in eng.topk(s, 300, mask)]
        img.append(next((i + 1 for i, r in enumerate(ranked) if stems[r] in c["targets"]), None))
        if events:
            from benchmark import _event_has_target
            evs = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=gap)]
            ev.append(next((i + 1 for i, r in enumerate(evs) if _event_has_target(eng, r, c["targets"], gap)), None))
    return img, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--q3-cache", default="bench/upgrade_v2/qwen3vl_text_cache.npz")
    ap.add_argument("--q3-mode", default="vi", choices=("vi", "en", "both"))
    ap.add_argument("--q3-key", default="qwen3vl2b", help="thư mục embedding ảnh trong index/emb")
    ap.add_argument("--only", default="", help="chỉ thử các thành phần này (vd 'q3' hoặc 'gender,cloth')")
    ap.add_argument("--out", default="bench/upgrade_v2/upgrade_v2_results.csv")
    ap.add_argument("--yoloe-conf", type=float, default=0.15, help="ngưỡng tin cậy nhãn YOLOE")
    ap.add_argument("--oracle-tile", action="store_true", help="thêm núm trọng số ô ảnh (0/0.25/0.5/1) vào lưới")
    ap.add_argument("--calib", action="store_true", help="hiệu chỉnh xác suất màu áo / hoạ tiết theo tần suất lớp")
    ap.add_argument("--oracle", action="store_true",
                    help="trần của bộ định tuyến: với TỪNG câu đề thi lấy cấu hình tốt nhất trong lưới (gian lận có chủ đích)")
    args = ap.parse_args()

    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    translations = load_text_cache(eng, args.text_cache)
    from src.people import PeopleIndex
    people = PeopleIndex(cfg, eng)
    pcounts = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    idx = Path(cfg["index_dir"])
    af = idx / "people" / "attrs_siglip2.npz"
    pp = pd.read_csv(idx / "people" / "people.csv")
    has_attrs = af.exists()
    if has_attrs:
        attrs = dict(np.load(af))
    else:  # chưa chạy bench/person_attrs.py -> nhãn trung tính, chỉ thử được luật vật / "1 mình"
        attrs = {"p_woman": np.full(len(pp), 0.5), "p_color": np.ones((len(pp), 1)), "colors": np.array(["any"]),
                 "p_pattern": np.ones((len(pp), 1)), "patterns": np.array(["any"])}
    rs = RuleScorer(eng.N, pp.row.to_numpy(), attrs, pd.read_csv(idx / "people" / "objects.csv"), pp.conf.to_numpy(),
                    calibrate=args.calib)
    yf = idx / "people" / "yoloe_objects.csv"
    oos = OpenObjectScorer(eng.N, pd.read_csv(yf), min_conf=args.yoloe_conf) if yf.exists() else None

    def load(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    tune_q, test_q = load(args.tune), load(args.test)
    tune_c = components(eng, people, pcounts, tune_q, translations)
    test_c = components(eng, people, pcounts, test_q, translations)
    for qs, cs in ((tune_q, tune_c), (test_q, test_c)):
        for q, c in zip(qs, cs):
            c["rule"] = rs.features(parse(q["vi"]))
            c["rule"]["oobj"] = oos.features(q["vi"]) if oos else np.zeros(eng.N, np.float32)
    q3t = q3_scores(idx, Path(args.q3_cache), tune_q, translations, args.q3_mode, args.q3_key)
    q3s = q3_scores(idx, Path(args.q3_cache), test_q, translations, args.q3_mode, args.q3_key)
    has_q3 = q3t is not None and q3s is not None
    for cs, q3 in ((tune_c, q3t), (test_c, q3s)):
        for i, c in enumerate(cs):
            c["q3"] = q3[i] if q3 is not None else None
    print(f"[upgrade_v2] {len(tune_q)} câu chỉnh, {len(test_q)} câu kiểm | model thêm '{args.q3_key}': {has_q3} | "
          f"nhãn người: {has_attrs} | YOLOE: {oos is not None}")

    grid = dict(GRID)
    if not has_q3:
        grid["q3"] = (0.0,)
    if not has_attrs:
        grid["gender"] = grid["cloth"] = (0.0,)
    if oos is None:
        grid["oobj"] = (0.0,)
    if args.only:
        keep = set(args.only.split(","))
        grid = {k: (vals if k in keep else (0.0,)) for k, vals in grid.items()}
    if args.oracle_tile:
        grid["tile"] = (CHOSEN["tile"], 0.0, 0.25, 1.0)  # phần tử đầu = giá trị đang dùng (cấu hình gốc là configs[0])
    neutral = {k: NEUTRAL.get(k, 0.0) for k in grid}
    keys = list(grid)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
    scored = []
    for v in configs:
        img, _ = evaluate(eng, tune_c, v, pcounts, stems)
        s = summarize(img)
        scored.append((s["MRR"], s["R@10"], v))
    scored.sort(key=lambda t: (-t[0], -t[1]))

    def name(v):
        return " + ".join(f"{k} x{v[k]}" for k in keys if v[k] != neutral[k]) or "CẤU HÌNH ĐANG DÙNG (ô 0.5 + giờ 2 + số người 1)"

    zero = dict(neutral)
    picks = [(name(zero), zero)]
    for k in keys:
        best = max((t for t in scored if all(t[2][kk] == neutral[kk] for kk in keys if kk != k) and t[2][k] != neutral[k]),
                   key=lambda t: (t[0], t[1]), default=None)
        if best:
            picks.append((f"chỉ {name(best[2])}", best[2]))
    picks += [(f"#{i + 1} {name(v)}", v) for i, (_, _, v) in enumerate(scored[:5])]

    rows, per_q = [], {"id": [c["id"] for c in test_c]}
    for nm, v in picks:
        ti, te = evaluate(eng, tune_c, v, pcounts, stems, events=True)
        si, se = evaluate(eng, test_c, v, pcounts, stems, events=True)
        per_q[nm] = si
        rt, rsx = row(nm, ti, te, [c["id"] for c in tune_c]), row(nm, si, se, [c["id"] for c in test_c])
        rows.append({"cấu hình": nm, **{f"CHỈNH {k}": x for k, x in rt.items() if k != "cấu hình"},
                     **{f"KIỂM {k}": x for k, x in rsx.items() if k != "cấu hình"}, **{f"w_{k}": v[k] for k in keys}})
        print(f"{nm[:60]:<60} CHỈNH MRR {rt['ảnh MRR']:.3f} | KIỂM MRR {rsx['ảnh MRR']:.3f} R@1 {rsx['ảnh R@1']:.3f} "
              f"R@5 {rsx['ảnh R@5']:.3f} R@10 {rsx['ảnh R@10']:.3f} R@30 {rsx['ảnh R@30']:.3f} "
              f"sk R@10 {rsx.get('sự kiện R@10', float('nan')):.3f} | h1..h6 "
              + " ".join(f"{rsx.get(f'MRR h{h}', 0):.3f}" for h in range(1, 7)))
    if args.oracle:  # mỗi câu chọn cấu hình tốt nhất -> giới hạn trên của mọi router chọn trọng số theo câu
        per = np.array([[1 / r if r else 0.0 for r in evaluate(eng, test_c, v, pcounts, stems)[0]] for v in configs])
        best, base = per.max(0), per[0]
        print(f"ORACLE router ({len(configs)} cấu hình/câu): KIỂM MRR {best.mean():.3f} vs đang dùng {base.mean():.3f} | "
              f"{int((best > base + 1e-9).sum())}/{len(base)} câu có cấu hình tốt hơn")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    # hạng của đáp án ở TỪNG lượt đề thi (để phân tích câu nào được/mất) — trống = ngoài top-300
    pd.DataFrame(per_q).to_csv(Path(args.out).with_name(Path(args.out).stem + "_ranks.csv"), index=False)
    print(f"\n{len(configs)} cấu hình đã thử. Kết quả: {args.out}")


if __name__ == "__main__":
    main()
