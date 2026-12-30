"""Reranker trên 3 bộ câu, đo cả danh sách ẢNH và danh sách SỰ KIỆN (app mặc định gom sự kiện, bench/opt_eval.py).

  pool  gom ứng viên = top-K ảnh ∪ top-K sự kiện (ảnh đại diện) của cấu hình 3 model -> rerank_candidates.json
  (chấm) python bench/rerank_qwen3vl.py score --dir DIR --data-root … --dtype float16 --k 999 --lang vi
  eval  trộn điểm (src/qwen_vl.blend): chọn K, β, câu Việt / câu dịch / cả hai trên dev + tune (mỗi cảnh 1 phiếu), báo cáo trên đề thi.
        --ref FILE: so thêm với cấu hình đang dùng (top-20, β = 0,6 của file điểm đó)
        --partial: chỉ so ở đúng cài đặt đang dùng, không dò K / β; đo được cả khi mới chấm đủ một vài bộ câu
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
from src.qwen_vl import blend  # noqa: E402


def base_scores(b, T, trans, models=("siglip2", "dfn", "qwen3vl")):
    en = [trans.get(q["vi"], "") for q in b.q]
    S = b.priors()
    for k in models:
        Q = [T.query(k, "en" if k == "dfn" else "both", q["vi"], e) for q, e in zip(b.q, en)]
        S = S + b.comp(k, Q)
        if k in ("siglip2", "dfn"):
            S = S + 0.5 * b.comp(k, Q, tiles=True)
    return S, en


def saved_scores(b, d, tr, models=("siglip2", "dfn", "qwen3vl")):
    """Như base_scores nhưng đọc điểm thành phần đã lưu (opt_eval.py --save-comp), không cần vector câu."""
    f = lambda k: np.load(Path(d) / f"{k}__{tr}.npy").astype(np.float32)  # noqa: E731
    return b.priors() + sum(f(k) for k in models) + 0.5 * sum(f("t_" + k) for k in models if k in ("siglip2", "dfn"))


def cmd_pool(a):
    from src.config import load_config

    sets = {k: v for k, v in O.SETS.items() if k in a.sets.split(",")}
    b, T = O.Bench(load_config(a.config), sets), O.Texts(a.texts)
    S, en = base_scores(b, T, json.loads(Path(a.trans).read_text(encoding="utf-8"))[a.translator])
    out = []
    for j, q in enumerate(b.q):
        o = b.order(S[:, j], j, 3000)
        rows = sorted(set(b.events(o, a.k)) | (set() if a.events_only else set(o[:a.k])), key=lambda r: -S[r, j])
        out.append({"split": q["set"], "id": q["id"], "vi": q["vi"], "en": en[j], "targets": [b.stem[t] for t in q["targets"]],
                    "cand": [[int(r), b.stem[r], b.meta.relpath[r], float(S[r, j])] for r in rows]})
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "rerank_candidates.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    n = [len(x["cand"]) for x in out]
    print(f"[pool] {len(out)} câu, trung bình {np.mean(n):.1f} ảnh/câu, tổng {sum(n)} cặp")


def listing(b, S, j, mode):
    """Danh sách trước khi xếp lại. mode: 'img' (ảnh) | 'ev' (1 ảnh / sự kiện)."""
    o = b.order(S[:, j], j, 3000)
    return list(o) if mode == "img" else b.events(o)


def rerank(lst, s, new, K, beta, logit=False):
    """Xếp lại K phần tử đầu; s = điểm tìm kiếm, new = {row: điểm reranker}; logit: xem src/qwen_vl.blend."""
    top = [r for r in lst[:K] if r in new]
    if not top or len(top) < min(K, len(lst)):
        return lst  # K = 0, hoặc thiếu điểm của ứng viên -> giữ nguyên, không đo lẫn
    f = blend([s[r] for r in top], [new[r] for r in top], beta, logit)
    return [top[i] for i in np.argsort(-f, kind="stable")] + lst[K:]


def ranked(b, S, j, new, K, beta, mode):
    return rerank(listing(b, S, j, mode), S[:, j], new, K, beta)


def hit(b, lst, targets, mode):
    if mode == "ev":
        return b.ev_hit(lst, targets)
    t = set(targets.tolist())
    return next((i + 1 for i, r in enumerate(lst) if r in t), 10 ** 9)


def partial_report(b, S, sc, ref, K=20, beta=0.6, lang="vi"):
    """So reranker mới với cấu hình đang dùng ở ĐÚNG cài đặt của nó (top-20, β = 0,6), mức sự kiện, trên các bộ đã chấm đủ.
    Không chọn K / β nên không có nhiễu chọn lựa; dòng quét β chỉ để tham khảo. Phép thử CHÍNH trộn theo logit, phép thử phụ trộn
    theo xác suất: chốt ngày 30/12, trước khi có điểm 8B nào, vì bản 8B phải nén 4-bit (docs/nang_cap_dot4.md mục 5)."""
    new = [sc.get(f"{q['id']}|{lang}") for q in b.q]
    have = np.array([x is not None for x in new])
    full = [s for s in O.SETS if have[b.set == s].all()]
    print("[partial] đã chấm: " + " ".join(f"{s} {int(have[b.set == s].sum())}/{int((b.set == s).sum())}" for s in O.SETS)
          + " -> đo trên: " + (", ".join(full) if full else "chưa có bộ nào đủ"))
    if not full or not ref:
        print("[partial] cần ít nhất 1 bộ chấm đủ và --ref (điểm của cấu hình đang dùng)")
        return
    lst = [listing(b, S, j, "ev") for j in range(len(b.q))]

    def hits(L, k, be, logit=False):
        return np.array([hit(b, rerank(lst[j], S[:, j], L[j], k, be, logit), q["targets"], "ev") for j, q in enumerate(b.q)])

    Lnew = [{b.pos[s]: float(v) for s, v in x.items()} if x is not None else {} for x in new]
    Lref = [{b.pos[s]: v for s, v in ref[q["id"] + "|vi"].items()} for q in b.q]
    lack = sum(1 for j in range(len(b.q)) if have[j] and not set(lst[j][:K]) <= Lnew[j].keys())
    if lack:
        print(f"[partial] {lack} câu đã chấm nhưng thiếu ứng viên trong top-{K} -> các câu đó giữ nguyên thứ tự")
    mrr = lambda r, s: float(np.mean(1 / r[b.set == s]))  # noqa: E731
    r0, rref = hits([{}] * len(b.q), 0, 0), hits(Lref, K, beta)
    moi = {"mới, trộn logit (chính)": hits(Lnew, K, beta, True), "mới, trộn xác suất (phụ)": hits(Lnew, K, beta)}
    print(f"\n=== SỰ KIỆN, top-{K} — chỉ các bộ đã chấm đủ ===")
    for ten, r in (("trước rerank", r0), (f"đang dùng (β={beta})", rref), *moi.items()):
        print(f"  {ten:<26}" + " ".join(f"{s} {mrr(r, s):.3f}" for s in full))
    for ten, r in moi.items():
        for s in full:
            d = O.boot(b, rref, r, (s,))
            print(f"  {ten} − đang dùng, trên {s}: {d[0]:+.3f} (90%: {d[1]:+.3f} … {d[2]:+.3f})")
    print("  tham khảo, quét β của bản mới (logit): " + " | ".join(
        f"β={be:.1f} " + " ".join(f"{s} {mrr(hits(Lnew, K, be, True), s):.3f}" for s in full) for be in (0.4, 0.5, 0.7, 0.8, 1.0)))
    if {"dev", "test"} <= set(full):
        O.pick(b, rref, dict([next(iter(moi.items()))]), "cấu hình đang dùng")
    else:
        print("  chưa đủ cả dev lẫn đề thi nên chưa kết luận được")


def cmd_eval(a):
    from src.config import load_config

    b = O.Bench(load_config(a.config))
    S = saved_scores(b, a.comp, a.translator) if a.comp else base_scores(
        b, O.Texts(a.texts), json.loads(Path(a.trans).read_text(encoding="utf-8"))[a.translator])[0]
    sc = json.loads(Path(a.scores).read_text(encoding="utf-8"))
    ref = json.loads(Path(a.ref).read_text(encoding="utf-8")) if a.ref else {}
    if a.partial:
        return partial_report(b, S, sc, ref)
    langs = {"vi": ["vi"], "en": ["en"], "vi+en": ["vi", "en"]}
    news = {}
    for nm, ls in langs.items():
        L = []
        for q in b.q:
            ds = [sc.get(f"{q['id']}|{l}") for l in ls]
            L.append(None if any(d is None for d in ds) else {b.pos[s]: float(np.mean([d[s] for d in ds])) for s in ds[0]})
        if all(x is not None for x in L):
            news[nm] = L
    if not news:
        sys.exit("chưa đủ điểm reranker cho mọi câu -> chạy tiếp bước chấm điểm (rerank_qwen3vl.py score), "
                 "hoặc thêm --partial để đo trên các bộ đã chấm đủ")
    for mode in ("img", "ev"):
        lst = [listing(b, S, j, mode) for j in range(len(b.q))]
        hits = lambda L, K, be: np.array([hit(b, rerank(lst[j], S[:, j], L[j], K, be), q["targets"], mode) for j, q in enumerate(b.q)])  # noqa: E731
        r0 = hits([{}] * len(lst), 0, 0)
        print(f"\n=== {'ẢNH' if mode == 'img' else 'SỰ KIỆN'} — trước rerank: " +
              " ".join(f"{s} {np.mean(1 / r0[b.set == s]):.3f}" for s in O.SETS))
        rows = []
        for nm, L in news.items():
            for K in a.ks:
                if not all(set(x[:K]) <= y.keys() for x, y in zip(lst, L)):
                    print(f"  câu {nm}: bỏ qua top-{K}, có ứng viên chưa được chấm điểm")
                    continue
                for be in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
                    r = hits(L, K, be)
                    m = {s: float(np.mean(1 / r[b.set == s])) for s in O.SETS}
                    rows.append((O.scene_mean(b, 1 / r), nm, K, be, m, r))
        if not rows:
            continue
        rows.sort(key=lambda x: -x[0])
        for x in rows[:6]:
            print(f"  câu {x[1]:<6} top-{x[2]:<3} β={x[3]:.1f}  " + " ".join(f"{s} {x[4][s]:.3f}" for s in O.SETS))
        best = rows[0]
        for s in ("dev", "test"):
            d = O.boot(b, r0, best[5], (s,))
            print(f"  chọn trên dev+tune -> chênh trên {s}: {d[0]:+.3f} (90%: {d[1]:+.3f} … {d[2]:+.3f})")
        if ref:
            old = hits([{b.pos[s]: v for s, v in ref[q["id"] + "|vi"].items()} for q in b.q], 20, 0.6)
            print("  cấu hình đang dùng (top-20, β=0.6): " + " ".join(f"{s} {np.mean(1 / old[b.set == s]):.3f}" for s in O.SETS))
            O.pick(b, old, {f"top-{best[2]} β={best[3]}": best[5]}, "cấu hình đang dùng")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("pool", "eval"):
        p = sub.add_parser(c)
        p.add_argument("--texts", nargs="+", default=[], help="vector câu (text_variants.npz, texts2_qwen3vl.npz)")
        p.add_argument("--trans", default="", help="text_variants.json")
        p.add_argument("--translator", default="opus")
        p.add_argument("--config", default=None)
        if c == "pool":
            p.add_argument("--dir", required=True)
            p.add_argument("--k", type=int, default=20)
            p.add_argument("--sets", default="dev,tune,test")
            p.add_argument("--events-only", action="store_true", help="chỉ gom ảnh đại diện sự kiện (app mặc định hiện sự kiện)")
        else:
            p.add_argument("--scores", required=True)
            p.add_argument("--comp", default="", help="thư mục điểm thành phần đã lưu, thay cho --texts/--trans")
            p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 15, 20], help="các giá trị K cần thử")
            p.add_argument("--ref", default="", help="file điểm reranker của cấu hình đang dùng (bench/dot3/rerank_scores_2b_vi.json)")
            p.add_argument("--partial", action="store_true",
                           help="chỉ so với --ref ở top-20, β = 0,6, trên các bộ đã chấm đủ (không dò K / β)")
    a = ap.parse_args()
    {"pool": cmd_pool, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
