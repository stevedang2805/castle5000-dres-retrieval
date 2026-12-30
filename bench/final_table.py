"""Bảng số cuối của đợt 3 (docs/nang_cap_dot3.md): 2 model -> + Qwen embedding -> + reranker, đo trên 3 bộ câu. Không cần GPU, ~1 phút.

    python bench/final_table.py                # cần index/ (emb/siglip2, emb/dfn, emb/qwen3vl, tiles/, people/)

Vector câu, bản dịch và điểm reranker đã tính sẵn trên Colab T4, lưu ở bench/dot3/. Bộ dev (135 câu) dùng để CHỌN cấu hình,
tune (24 câu) để đối chiếu, test = đề thi (96 lượt) chỉ để báo cáo. Khoảng [ ] là 90%, rút lại theo CẢNH.
In ra: bảng chính và mức chênh, theo mốc gợi ý, theo từng câu thi, mức nhiễu của bước chọn, mô phỏng 👍 và xếp lại sau 👍.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import opt_eval as O  # noqa: E402
import rerank_opt3 as R  # noqa: E402
from src.config import load_config  # noqa: E402
from src.qwen_vl import blend  # noqa: E402

D = Path(__file__).resolve().parent / "dot3"
DUP = ("testcard", "qr_laptop", "face_closeup")  # 3 câu tune có cùng ảnh đáp án với KIS11, KIS09, KIS06 của đề thi


def line(b, r):
    return " | ".join(f"{s} MRR {np.mean(1 / x):.3f} R@1 {np.mean(x <= 1):.2f} R@5 {np.mean(x <= 5):.2f} R@10 {np.mean(x <= 10):.2f}"
                      for s in O.SETS for x in [r[b.set == s]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--null", type=int, default=100, help="số lần xáo điểm reranker để đo mức nhiễu")
    a = ap.parse_args()
    b, T = O.Bench(load_config(a.config)), O.Texts([D / "text_vectors.npz"])
    tr = json.loads((D / "translations.json").read_text(encoding="utf-8"))["opus"]
    sc = json.loads((D / "rerank_scores_2b_vi.json").read_text(encoding="utf-8"))
    new = [{b.pos[s]: v for s, v in sc[q["id"] + "|vi"].items()} for q in b.q]
    X2 = R.base_scores(b, T, tr, ("siglip2", "dfn"))[0]
    X3 = X2 + b.comp("qwen3vl", [T.query("qwen3vl", "both", q["vi"], tr[q["vi"]]) for q in b.q])
    n = range(len(b.q))

    def ranks(X, K, beta, mode):
        return np.array([R.hit(b, R.ranked(b, X, j, new[j], K, beta, mode), b.q[j]["targets"], mode) for j in n])

    res = {}
    for mode, title in (("ev", "DANH SÁCH SỰ KIỆN (app hiển thị)"), ("img", "DANH SÁCH ẢNH")):
        res[mode] = {"A 2 model (config hiện tại)": ranks(X2, 0, 0, mode), "B + Qwen embedding 2B": ranks(X3, 0, 0, mode),
                     "C + reranker top-10": ranks(X3, 10, .6, mode), "D + reranker top-20": ranks(X3, 20, .6, mode)}
        print(f"\n== {title}")
        for k, r in res[mode].items():
            print(f"{k:<28}{line(b, r)}")
        v = {k[0]: r for k, r in res[mode].items()}
        for x, y in ("AB", "BD", "CD", "AD"):
            print(f"  {y} - {x}: " + " | ".join("%s %+.3f [%+.3f, %+.3f]" % (s, *O.boot(b, v[x], v[y], (s,))[:3]) for s in O.SETS))
    keep = np.array([q["set"] == "tune" and not q["id"].startswith(DUP) for q in b.q])
    print("\ntune bỏ 3 câu trùng đáp án đề thi (sự kiện):", {k[0]: round(float(np.mean(1 / r[keep])), 3) for k, r in res["ev"].items()})

    print("\n== TRỌNG SỐ β CỦA RERANKER (sự kiện, top-20)")
    for be in (0, .2, .4, .5, .6, .7, .8, 1.0):
        r = ranks(X3, 20, be, "ev")
        print(f"β = {be:<4}" + " | ".join(f"{s} {np.mean(1 / r[b.set == s]):.3f}" for s in O.SETS) +
              f" | để chọn: theo cảnh {O.scene_mean(b, 1 / r):.4f}, theo lượt {np.mean(1 / r[b.set != 'test']):.4f}")
    for mode, nm in (("ev", "sự kiện"), ("img", "ảnh")):
        lack = [b.q[j]["id"] for j in n if not set(R.listing(b, X3, j, mode)[:20]) <= new[j].keys()]
        print(f"danh sách {nm}: {len(lack)} câu có ứng viên top-20 chưa được chấm nên giữ thứ tự cũ", lack)

    print("\n== THEO MỐC GỢI Ý (sự kiện, MRR trước -> sau reranker top-20)")
    lv = np.array([q["id"].rsplit("_h", 1)[-1] if "_h" in q["id"] else "" for q in b.q])
    B, C = res["ev"]["B + Qwen embedding 2B"], res["ev"]["D + reranker top-20"]
    for s in ("dev", "test"):
        print(f"{s:<5}", "  ".join(f"h{h} {np.mean(1 / B[m]):.3f}->{np.mean(1 / C[m]):.3f}" for h in sorted(set(lv[b.set == s]))
                                   for m in [(b.set == s) & (lv == h)]))

    print("\n== THEO CÂU THI (hạng của sự kiện đúng ở h1..h6; 999 = ngoài danh sách)")
    A, best = res["ev"]["A 2 model (config hiện tại)"], {}
    for t in sorted({q["id"].split("_h")[0] for q in b.q if q["set"] == "test"}):
        m = [j for j, q in enumerate(b.q) if q["id"].startswith(t + "_h")]
        best[t] = [min(r[m]) for r in (A, C)]
        print(t, " A", " ".join(f"{min(x, 999):>3}" for x in A[m]), "| D", " ".join(f"{min(x, 999):>3}" for x in C[m]))
    for k in (1, 5):
        print(f"số câu có đúng cảnh trong top-{k} ở ít nhất một mốc: A {sum(v[0] <= k for v in best.values())}, D {sum(v[1] <= k for v in best.values())} / {len(best)}")

    print(f"\n== MỨC NHIỄU: xáo điểm reranker trong từng câu rồi chọn lại K x β tốt nhất trên dev + tune, mỗi cảnh 1 phiếu ({a.null} lần)")
    ev = [b.events(b.order(X3[:, j], j, 3000)) for j in n]
    ok = [np.array([b.ev_hit([r], b.q[j]["targets"]) == 1 for r in ev[j][:20]]) for j in n]
    grid, rng = [(K, be) for K in (10, 20) for be in (.2, .4, .6, .8, 1.0)], np.random.default_rng(0)

    def gain(P):
        g = {}
        for K, be in grid:
            out = []
            for j in n:
                p = P[j][:K]
                if np.isnan(p).any() or len(p) < K:
                    out.append(1 / B[j])
                    continue
                o = list(np.argsort(-blend([X3[r, j] for r in ev[j][:K]], p, be), kind="stable")) + list(range(K, len(ok[j])))
                h = ok[j][o]
                out.append(1 / (1 + int(np.argmax(h))) if h.any() else 1 / B[j])
            g[K, be] = np.array(out) - 1 / B
        k = max(grid, key=lambda k: O.scene_mean(b, g[k]))
        return k, [float(g[k][b.set == s].mean()) for s in O.SETS]
    P = [np.array([new[j].get(r, np.nan) for r in ev[j][:20]]) for j in n]
    k, real = gain(P)
    nul = np.array([gain([rng.permutation(p) for p in P])[1] for _ in range(a.null)])
    print(f"thật: chọn top-{k[0]} β={k[1]}", dict(zip(O.SETS, np.round(real, 3).tolist())))
    print("xáo ngẫu nhiên: trung bình", dict(zip(O.SETS, np.round(nul.mean(0), 3).tolist())), "cao nhất", dict(zip(O.SETS, np.round(nul.max(0), 3).tolist())))

    ks = ("siglip2", "dfn", "qwen3vl")
    E = {k: b.load_index(k).astype(np.float32) for k in ks}
    near = lambda r, tg, w=120: any(b.video[r] == b.video[t] and abs(int(b.frame[r]) - int(b.frame[t])) <= w for t in tg)  # noqa: E731
    sim = lambda r: sum(O.z(E[k] @ E[k][r]) for k in ks)  # noqa: E731
    D20 = [R.ranked(b, X3, j, new[j], 20, .6, "ev")[:20] for j in n]
    good = [None if C[j] <= 5 else next((r for r in D20[j] if near(r, b.q[j]["targets"])), None) for j in n]
    bad = [next((r for r in D20[j] if not near(r, b.q[j]["targets"])), None) for j in n]
    print(f"\n== MÔ PHỎNG 1 LẦN 👍 (sự kiện; người bấm ảnh cùng cảnh, cách đáp án ≤ 120 frame, khi đáp án chưa ở top-5): {sum(g is not None for g in good)} câu có bấm")
    print(f"{'chưa bấm (D)':<28}{line(b, C)}")
    for w in (1.5, 3.0):
        for name, pick in (("bấm đúng cảnh", good), ("bấm NHẦM cảnh", bad)):
            r = np.array([C[j] if pick[j] is None else b.ev_hit(b.events(b.order(X3[:, j] + w * sim(pick[j]), j, 3000)), b.q[j]["targets"]) for j in n])
            print(f"{f'👍 x{w}, {name}':<28}{line(b, r)}")

    print("\n== SAU 👍 CÓ NÊN XẾP LẠI TIẾP? (chỉ trong phạm vi ảnh đã có điểm reranker, MRR sự kiện)")
    rr: dict = {}
    for j in n:
        if good[j] is None:
            continue
        s, cov = X3[:, j] + 1.5 * sim(good[j]), np.array(list(new[j]))
        lst = b.events(cov[np.argsort(-s[cov], kind="stable")], 20)
        if b.ev_hit(lst, b.q[j]["targets"]) > 20:
            continue
        for be in (0, .2, .4, .6, .8):
            o = np.argsort(-blend([s[r] for r in lst], [new[j][r] for r in lst], be), kind="stable")
            rr.setdefault(be, []).append((b.q[j]["set"], 1 / b.ev_hit([lst[i] for i in o], b.q[j]["targets"])))
    for be, v in rr.items():
        print(f"β = {be:<4}" + " | ".join(f"{s} {np.mean([x for t, x in v if t == s]):.3f} ({sum(t == s for t, _ in v)} câu)" for s in ("dev", "test")))


if __name__ == "__main__":
    main()
