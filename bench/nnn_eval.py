"""Thử chuẩn hoá "hubness" kiểu NNN (Nearest Neighbor Normalization, Chowdhury et al., EMNLP'24) — không huấn luyện.

Vấn đề: trong không gian CLIP có những ảnh "trung tâm" (hub) gần với RẤT NHIỀU câu, nên câu nào cũng thấy chúng ở đầu
bảng. NNN trừ cho mỗi ảnh 1 lượng "độ phổ biến": điểm'(q, i) = điểm(q, i) − α · trung bình top-k điểm(r, i) với r là các
câu tham chiếu (ngân hàng câu). Ngân hàng = câu của bộ CHỈNH (đề thi thật không được dùng; khi đo trên bộ chỉnh thì bỏ
chính câu đang đo ra — leave-one-out). Chọn (α, k) trên bộ chỉnh, báo số trên đề thi.

    python bench/nnn_eval.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation import components, evaluate, row  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402

CHOSEN = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}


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
    tune_q, test_q = load(a.tune), load(a.test)

    def qtexts(m, q):
        return eng._texts(m, q["vi"], tr.get(q["vi"]) or q.get("en", ""), True)

    # điểm câu tham chiếu (ngân hàng = câu bộ chỉnh) với mọi ảnh, theo từng model
    bank = {}
    for m in eng.models:
        T, owner = [], []
        for q in tune_q:
            for t in qtexts(m, q):
                T.append(t)
                owner.append(q["id"])
        V = eng._encode(m, T)
        bank[m["key"]] = (m["emb"] @ V.T, np.array(owner))  # N x B
    orig = eng.model_scores
    state = {"alpha": 0.0, "k": 8, "skip": None}

    def bias(key):
        S, owner = bank[key]
        if state["skip"] is not None:
            S = S[:, owner != state["skip"]]
        k = min(state["k"], S.shape[1])
        return np.sort(S, axis=1)[:, -k:].mean(1)

    def patched(vi, en, split=True, query_mode=None):
        out = orig(vi, en, split, query_mode)
        if state["alpha"]:
            out = {k: s - state["alpha"] * bias(k) for k, s in out.items()}
        return out

    eng.model_scores = patched
    results = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        for k in ((8,) if alpha == 0 else (4, 8, 16, 32)):
            state.update(alpha=alpha, k=k)
            tune_c = []
            for q in tune_q:  # leave-one-out: bỏ câu của chính câu đang đo khỏi ngân hàng
                state["skip"] = q["id"]
                tune_c += components(eng, people, pc, [q], tr)
            state["skip"] = None
            ti, _ = evaluate(eng, tune_c, CHOSEN, pc, stems)
            results.append((summarize(ti)["MRR"], alpha, k, ti))
            print(f"α={alpha:<5} k={k:<3} CHỈNH MRR {summarize(ti)['MRR']:.3f} R@10 {summarize(ti)['R@10']:.2f}")
    best = max(results, key=lambda t: t[0])
    for name, alpha, k in (("không NNN", 0.0, 8), (f"NNN α={best[1]} k={best[2]} (chọn trên bộ chỉnh)", best[1], best[2])):
        state.update(alpha=alpha, k=k, skip=None)
        test_c = components(eng, people, pc, test_q, tr)
        si, se = evaluate(eng, test_c, CHOSEN, pc, stems, events=True)
        r = row(name, si, se, [c["id"] for c in test_c])
        print(f"{name:<44} KIỂM MRR {r['ảnh MRR']:.3f} R@1 {r['ảnh R@1']:.3f} R@5 {r['ảnh R@5']:.3f} "
              f"R@10 {r['ảnh R@10']:.3f} R@30 {r['ảnh R@30']:.3f} sk R@10 {r['sự kiện R@10']:.3f} | h1..h6 "
              + " ".join(f"{r[f'MRR h{h}']:.3f}" for h in range(1, 7)))


if __name__ == "__main__":
    main()
