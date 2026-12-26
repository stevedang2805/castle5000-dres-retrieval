"""Gộp sự kiện THEO NỘI DUNG (Buổi 5 — phân đoạn sự kiện lifelog) so với gộp theo khoảng frame (±gap, đang dùng).

Cảnh (scene) = dãy ảnh liên tiếp trong cùng giờ mà cosine(embedding ảnh k, ảnh k+1) >= ngưỡng; tụt dưới ngưỡng
(hoặc cách nhau > max_jump frame) thì sang cảnh mới. Top-k sự kiện: mỗi cảnh chỉ giữ ảnh điểm cao nhất.
Chạy trên máy, không GPU:

    python bench/scene_eval.py

Tiêu chí trúng CỐ ĐỊNH cho mọi cách gộp (để so công bằng): ảnh đại diện cách 1 đáp án <= 30 frame cùng giờ
(_event_has_target như benchmark.py). Cách gộp chỉ đổi việc ảnh nào được hiện lên top -> đo được 'đa dạng hơn có
đưa ảnh gần đáp án lên sớm hơn không'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

from ablation import components, score  # noqa: E402
from benchmark import _event_has_target, load_text_cache  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402

CHOT = dict(tile=0.5, hour=2.0, count=1.0, person=0.0)
HIT_GAP = 30


def consecutive_cos(eng) -> np.ndarray:
    """cos[i] = trung bình (các model) cosine giữa ảnh i và ảnh KẾ TIẾP trong cùng giờ; ảnh cuối giờ = -1."""
    out = np.full(eng.N, -1.0, dtype=np.float32)
    for vid, ids in eng.by_video.items():
        acc = np.zeros(len(ids) - 1, dtype=np.float32)
        for m in eng.models:
            e = np.asarray(m["emb"][ids], dtype=np.float32)
            e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
            acc += (e[:-1] * e[1:]).sum(1)
        out[ids[:-1]] = acc / len(eng.models)
    return out


def scene_ids(eng, cos: np.ndarray, th: float, max_jump: int = 60) -> np.ndarray:
    sid = np.zeros(eng.N, dtype=np.int64)
    cur = 0
    for vid, ids in eng.by_video.items():
        cur += 1
        fr = eng.frame[ids]
        for j, r in enumerate(ids):
            sid[r] = cur
            if j + 1 < len(ids) and (cos[r] < th or fr[j + 1] - fr[j] > max_jump):
                cur += 1
    return sid


def topk_grouped(eng, s, mask, k, sid=None, gap=None, pool=3000):
    """Gộp theo cảnh (sid), theo khoảng frame (gap), hoặc cả hai (gộp nếu CÙNG cảnh HOẶC cách <= gap)."""
    kept, seen_scene, by_vid = [], set(), {}
    for r, _ in eng.topk(s, pool, mask):
        if sid is not None and sid[r] in seen_scene:
            continue
        v, f = eng.video[r], eng.frame[r]
        if gap is not None and any(abs(f0 - f) <= gap for f0 in by_vid.get(v, [])):
            continue
        kept.append(r)
        if sid is not None:
            seen_scene.add(sid[r])
        by_vid.setdefault(v, []).append(f)
        if len(kept) >= k:
            break
    return kept


def first_hit(eng, reps, targets):
    return next((i + 1 for i, r in enumerate(reps) if _event_has_target(eng, r, targets, HIT_GAP)), None)


def summ(ranks):
    ok = [r for r in ranks if r]
    n = len(ranks)
    return {"R@1": sum(r == 1 for r in ok) / n, "R@5": sum(r <= 5 for r in ok) / n, "R@10": sum(r <= 10 for r in ok) / n,
            "R@30": sum(r <= 30 for r in ok) / n, "MRR": sum(1 / r for r in ok) / n}


def main():
    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, str(ROOT / "bench/colab_20261203_v2/text_cache_v2.npz"))
    pc = load_person_counts(cfg["index_dir"], eng.N)
    cos = consecutive_cos(eng)
    valid = cos[cos > -1]
    print(f"cosine 2 ảnh liên tiếp: p10 {np.percentile(valid, 10):.3f}  p25 {np.percentile(valid, 25):.3f}  "
          f"trung vị {np.median(valid):.3f}  p75 {np.percentile(valid, 75):.3f}")
    gaps = np.concatenate([np.diff(eng.frames_sorted[v]) for v in eng.frames_sorted])
    print(f"khoảng frame giữa 2 ảnh liên tiếp: trung vị {np.median(gaps):.0f}, p90 {np.percentile(gaps, 90):.0f}, max {gaps.max()}")
    # ngưỡng theo phân vị -> số ranh giới cảnh dễ hiểu (vd p25 = cắt ở 25% cặp ít giống nhất)
    variants = {"±30 frame (đang dùng)": dict(gap=30), "không gộp": dict()}
    for q in (10, 25, 50):
        th = float(np.percentile(valid, q))
        sid = scene_ids(eng, cos, th)
        sizes = np.bincount(sid)[np.bincount(sid) > 0]
        print(f"cảnh @p{q} (cos<{th:.3f}): {len(sizes)} cảnh, trung bình {sizes.mean():.1f} ảnh/cảnh, lớn nhất {sizes.max()}")
        variants[f"cảnh nội dung p{q}"] = dict(sid=sid)
        variants[f"cảnh p{q} + ±30"] = dict(sid=sid, gap=30)
    out = []
    for setname, path in (("bộ chỉnh", "bench/kis_all.jsonl"), ("đề thi", "bench/kis_official.jsonl")):
        qs = [json.loads(l) for l in open(ROOT / path, encoding="utf-8") if l.strip()]
        comps = components(eng, None, pc, qs, tr)
        scored = [score(eng, c, CHOT, pc) for c in comps]
        print(f"\n=== {setname} ({len(qs)} truy vấn), cấu hình chốt; trúng = ảnh đại diện cách đáp án <= {HIT_GAP} frame ===")
        for name, kw in variants.items():
            ranks = [first_hit(eng, topk_grouped(eng, s, m, 300, **kw), c["targets"]) for (s, m), c in zip(scored, comps)]
            sm = summ(ranks)
            out.append({"bộ": setname, "cách gộp": name, **sm})
            print(f"  {name:<24} R@1 {sm['R@1']:.2f}  R@5 {sm['R@5']:.2f}  R@10 {sm['R@10']:.2f}  R@30 {sm['R@30']:.2f}  MRR {sm['MRR']:.3f}")
    pd.DataFrame(out).to_csv(ROOT / "bench/colab_20261203_v2/scene_eval.csv", index=False)
    print("\nKết quả: bench/colab_20261203_v2/scene_eval.csv")


if __name__ == "__main__":
    main()
