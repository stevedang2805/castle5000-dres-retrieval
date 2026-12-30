"""Bộ đo dùng chung cho đợt tối ưu 3: tính sẵn điểm thành phần của mọi câu rồi thử cấu hình trong vài giây.

3 bộ câu:
  dev   bench/kis_dev45.jsonl     45 cảnh x 3 mức gợi ý (135 câu), ảnh chọn NGẪU NHIÊN theo giờ -> dùng để CHỌN cấu hình
  tune  bench/kis_all.jsonl       24 câu cũ của nhóm (mỗi câu chỉ tìm trong 1 batch) -> kiểm tra thêm khi chọn
  test  bench/kis_official.jsonl  16 đề thi thật x 6 mức gợi ý (96 câu) -> CHỈ để báo cáo
Thước đo: hạng của ảnh đúng (img) và hạng của sự kiện đúng sau khi gom ±30 frame (ev, đúng như app đang hiển thị).

    python bench/opt_eval.py --texts bench/dot3/text_vectors.npz --trans bench/dot3/translations.json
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

from src.config import load_config  # noqa: E402
from src.search import load_embeddings, load_person_counts  # noqa: E402
from src.timehint import mentioned_count, parse_hours  # noqa: E402
from src.translate import split_sentences  # noqa: E402

SETS = {"dev": "bench/kis_dev45.jsonl", "tune": "bench/kis_all.jsonl", "test": "bench/kis_official.jsonl"}
GAP = 30
BASE = {"siglip2": 1.0, "dfn": 1.0, "qwen3vl": 1.0, "tile": 0.5, "hour": 2.0, "count": 1.0}


def z(s, axis=0):
    return (s - s.mean(axis, keepdims=True)) / (s.std(axis, keepdims=True) + 1e-6)


class Texts:
    """Gộp nhiều file vector câu (.npz định dạng text cache): lookup[key][câu] -> vector đã chuẩn hoá."""

    def __init__(self, files):
        self.d: dict[str, dict] = {}
        for f in files:
            a = np.load(f, allow_pickle=False)
            for k in [k[:-7] for k in a.files if k.endswith("__texts")]:
                v = a[f"{k}__vecs"].astype(np.float32)
                v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
                self.d.setdefault(k, {}).update(zip((str(t) for t in a[f"{k}__texts"]), v))

    def query(self, key: str, langs: str, vi: str, en: str):
        """Trung bình (cả câu + từng câu con) như SearchEngine._texts; thiếu vector nào thì báo None."""
        t = ([vi] if langs in ("vi", "both") and vi else []) + ([en] if langs in ("en", "both") and en else [])
        for x in list(t):
            s = split_sentences(x)
            t += s if len(s) > 1 else []
        d = self.d.get(key, {})
        if not t or any(x not in d for x in t):
            return None
        q = np.mean([d[x] for x in t], 0)
        return q / (np.linalg.norm(q) + 1e-8)


class Bench:
    def __init__(self, cfg=None, sets=SETS):
        self.cfg = cfg or load_config(None)
        ix = Path(self.cfg["index_dir"])
        self.meta = pd.read_csv(ix / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
        self.N = len(self.meta)
        self.stem, self.video = self.meta.stem.to_numpy(), self.meta.video.to_numpy()
        self.frame, self.batch = self.meta.frame.to_numpy(), self.meta.batch.to_numpy()
        self.pos = {s: i for i, s in enumerate(self.stem)}
        self.pc = np.asarray(load_person_counts(self.cfg["index_dir"], self.N))
        self.hour = self.meta.video.astype(int).to_numpy()
        self.emb, self.tiles, self.ix = {}, {}, ix
        self.q = []
        for name, p in sets.items():
            for l in open(ROOT / p, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    hrs = parse_hours(r["vi"])[0]
                    self.q.append({"set": name, "id": r["id"], "task": r["id"].rsplit("_h", 1)[0], "vi": r["vi"],
                                   "targets": np.array([self.pos[t] for t in r["targets"]]),
                                   "mask": (self.batch == r["batch"]) if r.get("batch") else None,
                                   "hours": np.isin(self.hour, hrs) if hrs else None, "n": mentioned_count(r["vi"])})
        self.set = np.array([q["set"] for q in self.q])
        self.task = np.array([q["set"] + ":" + q["task"] for q in self.q])

    def load_index(self, key: str, tiles: bool = False):
        if key not in self.emb:
            self.emb[key] = load_embeddings(self.ix / "emb" / key)
        if tiles and key not in self.tiles:
            self.tiles[key] = load_embeddings(self.ix / "tiles" / key)
        return self.emb[key]

    def comp(self, key: str, Q, tiles: bool = False) -> np.ndarray:
        """Q: (số câu) x d -> điểm z-score N x (số câu); tiles=True: cosine của ô khớp nhất trong mỗi ảnh."""
        if tiles:
            self.load_index(key, True)
            T = self.tiles[key]
            S = np.stack([(T @ q).reshape(self.N, -1).max(1) for q in Q], 1)
        else:
            S = self.load_index(key) @ np.asarray(Q).T
        return z(S.astype(np.float32))

    # ---- cộng ưu tiên giờ + số người (giống app)
    def priors(self, hour=2.0, count=1.0, lo=1, hi=0) -> np.ndarray:
        P = np.zeros((self.N, len(self.q)), np.float32)
        for j, q in enumerate(self.q):
            if hour and q["hours"] is not None:
                P[:, j] += hour * q["hours"]
            if count and q["n"] and q["n"] >= 4:
                P[:, j] += count * ((self.pc >= q["n"] - lo) & (self.pc <= q["n"] + hi))
        return P

    # ---- xếp hạng
    def order(self, s, j, k=None):
        m = self.q[j]["mask"]
        s = s if m is None else np.where(m, s, -1e9)
        o = np.argsort(-s, kind="stable")
        return o if k is None else o[:k]

    def events(self, order, k=300, gap=GAP):
        """Gom sự kiện như SearchEngine.topk_events: giữ ảnh điểm cao nhất, bỏ ảnh cùng giờ cách ≤ gap."""
        kept, by = [], {}
        for r in order:
            fs = by.setdefault(self.video[r], [])
            if any(abs(f - self.frame[r]) <= gap for f in fs):
                continue
            fs.append(self.frame[r])
            kept.append(r)
            if len(kept) >= k:
                break
        return kept

    def ranks(self, S) -> np.ndarray:
        """Hạng ảnh đúng đầu tiên của từng câu."""
        out = []
        for j, q in enumerate(self.q):
            s = S[:, j]
            if q["mask"] is not None:
                s = np.where(q["mask"], s, -1e9)
            out.append(1 + int((s > s[q["targets"]].max()).sum()))
        return np.array(out)

    def ev_ranks(self, S, pool=3000) -> np.ndarray:
        out = []
        for j, q in enumerate(self.q):
            ev = self.events(self.order(S[:, j], j, pool))
            out.append(self.ev_hit(ev, q["targets"]))
        return np.array(out)

    def ev_hit(self, ev, targets):
        """Sự kiện đúng = ảnh đại diện cùng giờ, cách 1 ảnh đáp án ≤ GAP frame. Không có trong danh sách -> 10^9."""
        tv, tf = self.video[targets], self.frame[targets]
        for i, r in enumerate(ev):
            if np.any((tv == self.video[r]) & (np.abs(tf - self.frame[r]) <= GAP)):
                return i + 1
        return 10 ** 9


def metrics(r):
    return {"MRR": float(np.mean(1 / r)), **{f"R{k}": float(np.mean(r <= k)) for k in (1, 5, 10, 30, 100)}}


def show(b: Bench, name: str, S, ev=False):
    """In MRR, R@k của bảng điểm S -> hạng ảnh từng câu. ev: True = kèm mức sự kiện, hoặc đưa sẵn b.ev_ranks(S)."""
    r = b.ranks(S)
    parts = []
    for s in ("dev", "tune", "test"):
        m = metrics(r[b.set == s])
        parts.append(f"{s} {m['MRR']:.3f} (R1 {m['R1']:.2f} R10 {m['R10']:.2f} R30 {m['R30']:.2f} R100 {m['R100']:.2f})")
    line = f"{name:<44} " + " | ".join(parts)
    if ev is not False:
        e = b.ev_ranks(S) if ev is True else ev
        line += " | sự kiện " + " ".join(f"{s} {np.mean(1 / e[b.set == s]):.3f}" for s in ("dev", "tune", "test"))
    print(line, flush=True)
    return r


def scene_mean(b, v, sets=("dev", "tune")) -> float:
    """Trung bình của v (1 giá trị / câu), mỗi CẢNH 1 phiếu dù có 1 hay 3 mốc gợi ý. Dùng để CHỌN cấu hình trên dev + tune."""
    m = np.isin(b.set, sets)
    _, i, n = np.unique(b.task[m], return_inverse=True, return_counts=True)
    return float(np.mean(np.bincount(i, np.asarray(v)[m]) / n))


def boot(b: Bench, ra, rb, sets=("dev",), n=4000, seed=0):
    """Chênh MRR (b - a) và khoảng 90% khi rút lại theo CẢNH (các mức gợi ý của 1 cảnh không độc lập)."""
    m = np.isin(b.set, sets)
    d, t = (1 / rb - 1 / ra)[m], b.task[m]
    u = np.unique(t)
    g = np.array([d[t == x].mean() for x in u])
    w = np.array([(t == x).sum() for x in u], float)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(u), (n, len(u)))
    bs = (g[i] * w[i]).sum(1) / w[i].sum(1)
    return float((g * w).sum() / w.sum()), float(np.quantile(bs, .05)), float(np.quantile(bs, .95)), float((bs > 0).mean())


def pick(b: Bench, old, new: dict, keep: str) -> str | None:
    """Chọn cấu hình tốt nhất trên dev + tune trong `new` {tên: hạng từng câu}, rồi kết luận nó có hơn rõ `old` hay không:
    khoảng 90% của mức chênh phải nằm trên 0 ở CẢ dev lẫn đề thi. Trả về tên nếu nên đổi, None nếu nên giữ."""
    n = max(new, key=lambda k: scene_mean(b, 1 / new[k]))
    d = {s: boot(b, old, new[n], (s,)) for s in ("dev", "test")}
    for s, v in d.items():
        print(f"  {n} so với {keep}, trên {s}: {v[0]:+.3f} (90%: {v[1]:+.3f} … {v[2]:+.3f})")
    win = all(v[1] > 0 for v in d.values())
    print("  KẾT LUẬN:", f"{n} hơn rõ trên cả dev lẫn đề thi" if win else f"chưa hơn rõ trên cả dev lẫn đề thi -> giữ {keep}", flush=True)
    return n if win else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--trans", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--save-comp", default="", help="thư mục lưu điểm thành phần (float16) để thử cấu hình ở máy khác")
    a = ap.parse_args()
    b, T = Bench(load_config(a.config)), Texts(a.texts)
    trans = json.loads(Path(a.trans).read_text(encoding="utf-8"))
    P = b.priors()
    for tr in trans:
        en = [trans[tr].get(q["vi"], "") for q in b.q]
        C = {}
        for k, lang in (("siglip2", "both"), ("dfn", "en"), ("qwen3vl", "both"), ("qwen3vl8b", "both")):
            Q = [T.query(k, lang, q["vi"], e) for q, e in zip(b.q, en)]
            if any(x is None for x in Q) or not (b.ix / "emb" / k).exists():
                continue
            C[k] = b.comp(k, Q)
            if k in ("siglip2", "dfn"):
                C["t_" + k] = b.comp(k, Q, tiles=True)
        if a.save_comp:
            Path(a.save_comp).mkdir(parents=True, exist_ok=True)
            for k, v in C.items():
                np.save(Path(a.save_comp) / f"{k}__{tr}.npy", v.astype(np.float16))
        two = C["siglip2"] + C["dfn"] + 0.5 * (C["t_siglip2"] + C["t_dfn"]) + P
        show(b, f"[{tr}] 2 model", two, ev=True)
        S = {k: two + C[k] for k in ("qwen3vl", "qwen3vl8b") if k in C}
        if len(S) == 2:
            S["cả hai bản Qwen"] = S["qwen3vl"] + C["qwen3vl8b"]
        ev = {k: b.ev_ranks(x) for k, x in S.items()}
        for k, x in S.items():
            show(b, f"[{tr}] 2 model + {k}", x, ev=ev[k])
        if len(S) > 1:
            pick(b, ev.pop("qwen3vl"), ev, "bản 2B (mức sự kiện, chưa tính reranker)")


if __name__ == "__main__":
    main()
