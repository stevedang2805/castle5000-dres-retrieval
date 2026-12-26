"""Đo nhãn VLM (bench/vlm_label.py, cell 7h phần D) trên đề thi — 2 cách dùng nhãn:

  cap   — tìm bằng CHỮ trên mô tả VLM ("Vision-Free Retrieval", arXiv 2509.19203): nhúng mô tả + câu tiếng Việt bằng
          bộ nhúng chữ đa ngôn ngữ (multilingual-e5, có sẵn trên máy) -> z-score, cộng vào điểm đang dùng.
  vrule — luật (src/rules.py) nhưng lấy nhãn từ VLM: đếm nam/nữ, màu áo từng người, đồ vật NGOÀI COCO (dứa, ấm trà, thớt…).

    python bench/labels_eval.py --labels <…>/qwen3vl4b_labels.jsonl --text-cache bench/colab_20261203_v2/text_cache_v2.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation import components, row, score  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.rules import COLOR_VI, main_event, parse  # noqa: E402
from src.search import SearchEngine, _zscore, load_person_counts  # noqa: E402

CHOSEN = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}
# đồ vật tiếng Việt -> từ khoá tiếng Anh tìm trong danh sách "objects" của VLM (ngoài COCO là chính)
OBJ_EN = {"dứa": ["pineapple"], "thơm": ["pineapple"], "ấm trà": ["teapot", "kettle", "tea pot"], "ấm": ["kettle", "teapot"],
          "thớt": ["cutting board", "chopping board"], "chảo": ["pan", "frying pan", "skillet"], "nồi": ["pot"],
          "khăn": ["towel", "cloth", "scarf"], "sọt rác": ["trash", "bin", "garbage"], "thùng rác": ["trash", "bin"],
          "máy nướng bánh mì": ["toaster"], "giấy bạc": ["foil"], "khay": ["tray"], "đĩa": ["plate", "dish"],
          "cheese": ["cheese"], "phô mai": ["cheese"], "camera": ["camera"], "mã qr": ["qr"], "qr": ["qr"],
          "gói trà": ["tea"], "trà": ["tea"], "máy tính": ["laptop", "computer"], "tủ lạnh": ["fridge", "refrigerator"],
          "hộp": ["box", "carton"], "chai": ["bottle"], "ly": ["glass", "cup", "mug"], "cốc": ["cup", "mug"],
          "tạp dề": ["apron"], "cây thông": ["christmas tree", "tree"], "bồn rửa": ["sink"], "ghế sofa": ["sofa", "couch"]}


def _doc(lab: dict) -> str:
    if not lab:
        return ""
    ppl = "; ".join(f"{p.get('gender', '')} in {p.get('top_color', '')} {p.get('pattern', '')} {p.get('top_type', '')} "
                    f"{p.get('action', '')}" for p in lab.get("people", []) if isinstance(p, dict))
    return (f"{lab.get('caption', '')} Location: {lab.get('location', '')}. Activity: {lab.get('activity', '')}. "
            f"People: {ppl}. Objects: {', '.join(map(str, lab.get('objects', [])))}. Text: {lab.get('text_visible', '')}")


def vlm_features(labels: list, q_vi: str) -> dict:
    p = parse(q_vi)
    t = main_event(q_vi.lower())
    n = len(labels)
    f = {"gender": np.zeros(n, np.float32), "cloth": np.zeros(n, np.float32), "obj": np.zeros(n, np.float32)}
    want = [kw for vi, kws in OBJ_EN.items() if re.search(rf"(?<!\w){re.escape(vi)}(?!\w)", t) for kw in kws]
    for i, lab in enumerate(labels):
        if not lab:
            continue
        ppl = [x for x in lab.get("people", []) if isinstance(x, dict)]
        nw = sum(str(x.get("gender", "")).lower() == "woman" for x in ppl)
        nm = sum(str(x.get("gender", "")).lower() == "man" for x in ppl)
        if p.n_women or p.n_men:
            f["gender"][i] = -(max(0, p.n_women - nw) + max(0, p.n_men - nm))
        if p.clothes:
            hit = 0
            for c in p.clothes:
                ok = any((not c["colors"] or any(col.split()[-1] in str(x.get("top_color", "")).lower() for col in c["colors"]))
                         and (not c["pattern"] or any(pt in str(x.get("pattern", "")).lower() for pt in c["pattern"]))
                         and (c["gender"] is None or str(x.get("gender", "")).lower() == c["gender"]) for x in ppl)
                hit += ok
            f["cloth"][i] = hit / len(p.clothes)
        if want:
            objs = " | ".join(map(str, lab.get("objects", []))).lower()
            f["obj"][i] = np.mean([kw in objs for kw in want])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--embedder", default="intfloat/multilingual-e5-small")
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    a = ap.parse_args()
    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, a.text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    labels = [None] * eng.N
    for l in open(a.labels, encoding="utf-8"):
        if l.strip():
            j = json.loads(l)
            labels[j["row"]] = j.get("label")
    print(f"[labels] {sum(x is not None for x in labels)}/{eng.N} ảnh có nhãn JSON hợp lệ")
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(a.embedder, device="cpu")
    D = emb.encode(["passage: " + _doc(x) for x in labels], batch_size=64, normalize_embeddings=True)
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731
    sets = {}
    for name, path in (("tune", a.tune), ("test", a.test)):
        qs = load(path)
        cs = components(eng, people, pc, qs, tr)
        Q = emb.encode(["query: " + main_event(q["vi"]) for q in qs], normalize_embeddings=True)
        for q, c, v in zip(qs, cs, Q):
            c["cap"] = _zscore(D @ v)
            c["vr"] = vlm_features(labels, q["vi"])
        sets[name] = cs
    grid = {"cap": (0, 0.5, 1, 1.5, 2), "gender": (0, 0.25, 0.5), "cloth": (0, 0.5, 1), "obj": (0, 0.5, 1, 2)}

    def ev(cs, v):
        ranks = []
        for c in cs:
            s, mask = score(eng, c, CHOSEN, pc)
            s = s + v["cap"] * c["cap"] + sum(v[k] * c["vr"][k] for k in ("gender", "cloth", "obj"))
            order = [r for r, _ in eng.topk(s, 300, mask)]
            ranks.append(next((i + 1 for i, r in enumerate(order) if stems[r] in c["targets"]), None))
        return ranks

    configs = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    best = max(configs, key=lambda v: (summarize(ev(sets["tune"], v))["MRR"], summarize(ev(sets["tune"], v))["R@10"]))
    zero = {k: 0 for k in grid}
    picks = [("đang dùng", zero)] + [(f"chỉ {k}", max((v for v in configs if all(v[kk] == 0 for kk in grid if kk != k) and v[k]),
                                                    key=lambda v: summarize(ev(sets["tune"], v))["MRR"])) for k in grid]
    picks.append((f"chọn trên bộ chỉnh {best}", best))
    for name, v in picks:
        t, s = ev(sets["tune"], v), ev(sets["test"], v)
        r = row(name, s, [], [c["id"] for c in sets["test"]])
        print(f"{name[:58]:<58} CHỈNH MRR {summarize(t)['MRR']:.3f} | KIỂM MRR {r['ảnh MRR']:.3f} R@1 {r['ảnh R@1']:.3f} "
              f"R@10 {r['ảnh R@10']:.3f} R@30 {r['ảnh R@30']:.3f} | h1..h6 " + " ".join(f"{r[f'MRR h{h}']:.3f}" for h in range(1, 7)))


if __name__ == "__main__":
    main()
