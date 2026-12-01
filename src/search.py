"""Bộ máy tìm kiếm: text->image, image->image, truy vấn 2 sự kiện liên tiếp, ảnh lân cận."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .translate import split_sentences


def _zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-6)


def add_person_scores(scores: np.ndarray, person_frame: np.ndarray, weight: float) -> np.ndarray:
    """Điểm ảnh + weight * z-score(điểm người khớp nhất trong ảnh). weight 0 = không đổi gì."""
    if not weight:
        return scores
    return scores + float(weight) * _zscore(np.asarray(person_frame, dtype=np.float32))


def load_embeddings(model_dir: Path) -> np.ndarray:
    parts = sorted(model_dir.glob("part_*.npy"))
    if not parts:
        raise FileNotFoundError(f"Không có embedding trong {model_dir} — chạy build_index.py trước")
    return np.concatenate([np.load(p) for p in parts]).astype(np.float32)


class SearchEngine:
    def __init__(self, cfg: dict, load_text_models: bool = True, encoder_factory=None):
        self.cfg = cfg
        index_dir = Path(cfg["index_dir"])
        self.meta = pd.read_csv(index_dir / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
        self.N = len(self.meta)
        self.models = []
        for m in cfg["models"]:
            d = index_dir / "emb" / m["key"]
            if not d.exists():
                print(f"[search] bỏ qua model '{m['key']}' (chưa có embedding)")
                continue
            emb = load_embeddings(d)
            if emb.shape[0] != self.N:
                print(f"[search] CẢNH BÁO '{m['key']}': {emb.shape[0]} embedding nhưng có {self.N} ảnh "
                      f"-> chạy lại build_index.py. Tạm bỏ qua model này.")
                continue
            info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
            if info and (info.get("arch") != m["arch"] or info.get("pretrained") != m["pretrained"]):
                print(f"[search] CẢNH BÁO '{m['key']}': embedding được tạo bằng {info} khác config!")
            enc = None
            if load_text_models:
                if encoder_factory:
                    enc = encoder_factory(m)
                else:
                    from .encoders import OpenCLIPEncoder

                    enc = OpenCLIPEncoder(m["arch"], m["pretrained"], cfg.get("query_device", "cpu"),
                                          text_only=True)
            self.models.append({**m, "emb": emb, "enc": enc})
            print(f"[search] model '{m['key']}': {emb.shape}")
        if not self.models:
            raise RuntimeError("Không có model nào dùng được")

        # tra cứu theo video để lấy ảnh lân cận / truy vấn thời gian
        self.video = self.meta.video.to_numpy()
        self.frame = self.meta.frame.to_numpy()
        self.by_video, self.frames_sorted = {}, {}
        self.pos_in_video = np.zeros(self.N, dtype=np.int64)
        for vid, g in self.meta.groupby("video", sort=False):
            g = g.sort_values("frame")
            ids = g.index.to_numpy()
            self.by_video[vid] = ids
            self.frames_sorted[vid] = g.frame.to_numpy()
            self.pos_in_video[ids] = np.arange(len(ids))

    # ------------------------------------------------------------------ text
    def _texts(self, m, vi: str, en: str, split: bool) -> list[str]:
        lang = m.get("query_lang", "en")
        texts = []
        if lang in ("vi", "both") and vi:
            texts.append(vi)
        if lang in ("en", "both") and en:
            texts.append(en)
        if split:
            for t in list(texts):
                s = split_sentences(t)
                if len(s) > 1:
                    texts += s
        return texts

    def _encode(self, m, texts: list[str]) -> np.ndarray:
        """Mã hoá có cache (truy vấn lặp lại / benchmark không phải mã hoá lại)."""
        cache = m.setdefault("_tcache", {})
        todo = [t for t in texts if t not in cache]
        if todo:
            for t, v in zip(todo, m["enc"].encode_text(todo)):
                cache[t] = v
        return np.stack([cache[t] for t in texts])

    def model_scores(self, vi: str, en: str, split: bool = True, query_mode: str | None = None) -> dict:
        """Điểm thô của từng model: {key: array N}. query_mode:
        'avg'   = trung bình embedding của cả câu + từng câu con rồi tính cosine (mặc định cũ),
        'multi' = cosine riêng cho từng câu -> z-score -> trung bình (mỗi chi tiết có tiếng nói ngang nhau)."""
        query_mode = query_mode or self.cfg.get("search", {}).get("query_mode", "avg")
        out = {}
        for m in self.models:
            texts = self._texts(m, vi, en, split)
            if not texts:
                continue
            E = self._encode(m, texts)
            if query_mode == "multi" and len(texts) > 1:
                S = m["emb"] @ E.T  # N x T
                out[m["key"]] = ((S - S.mean(0)) / (S.std(0) + 1e-6)).mean(1)
            else:
                q = E.mean(0)
                out[m["key"]] = m["emb"] @ (q / (np.linalg.norm(q) + 1e-8))
        return out

    def fuse(self, per_model: dict, fusion: str | None = None, weights: dict | None = None,
             rrf_k: int = 60) -> np.ndarray:
        """Gộp điểm các model. 'zsum' = tổng z-score có trọng số (mặc định), 'rrf' = reciprocal rank fusion."""
        fusion = fusion or self.cfg.get("search", {}).get("fusion", "zsum")
        w = {m["key"]: float(m.get("weight", 1.0)) for m in self.models}
        w.update(weights or {})
        total = np.zeros(self.N, dtype=np.float32)
        for key, s in per_model.items():
            if w.get(key, 0) == 0:
                continue
            if fusion == "rrf":
                rank = np.empty(self.N, dtype=np.float32)
                rank[np.argsort(-s)] = np.arange(1, self.N + 1)
                total += w[key] / (rrf_k + rank)
            else:
                total += w[key] * _zscore(s)
        return total

    def text_scores(self, vi: str, en: str, split: bool = True, fusion: str | None = None,
                    weights: dict | None = None, query_mode: str | None = None) -> np.ndarray:
        per = self.model_scores(vi, en, split, query_mode)
        if not per:
            if vi and not en:  # không có model nào nhận tiếng Việt -> đành dùng câu gốc cho model EN
                return self.text_scores(vi, vi, split, fusion, weights, query_mode)
            raise ValueError("Truy vấn rỗng")
        return self.fuse(per, fusion, weights)

    # ----------------------------------------------------------------- image
    def image_scores(self, row: int) -> np.ndarray:
        total = np.zeros(self.N, dtype=np.float32)
        for m in self.models:
            total += float(m.get("weight", 1.0)) * _zscore(m["emb"] @ m["emb"][row])
        return total

    # --------------------------------------------------------------- helpers
    def mask(self, videos: str = "", batches: str = "") -> np.ndarray | None:
        mk = None
        if videos.strip():
            vs = {v.strip() for v in videos.replace(";", ",").split(",") if v.strip()}
            mk = self.meta.video.isin(vs).to_numpy()
        if batches.strip():
            bs = {b.strip() for b in batches.replace(";", ",").split(",") if b.strip()}
            mb = self.meta.batch.isin(bs).to_numpy()
            mk = mb if mk is None else (mk & mb)
        return mk

    def topk(self, scores: np.ndarray, k: int, mask=None) -> list[tuple[int, float]]:
        s = scores.copy()
        if mask is not None:
            s[~mask] = -np.inf
        k = min(k, int(np.isfinite(s).sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx]

    def topk_events(self, scores: np.ndarray, k: int, mask=None, gap: int = 30, pool: int = 3000):
        """Top-k SỰ KIỆN: ảnh cùng giờ/video cách nhau <= gap (đơn vị frame index) với 1 ảnh đã chọn
        được gộp vào sự kiện đó, chỉ hiện ảnh điểm cao nhất. Trả về [(row, score, số ảnh gộp)].
        Luật KIS: nộp ảnh nào trong sự kiện cũng đúng -> top-k đa dạng hơn = tìm ra nhanh hơn."""
        kept: list[list] = []
        by_vid: dict[str, list] = {}
        for r, sc in self.topk(scores, pool, mask):
            v, f = self.video[r], self.frame[r]
            hit = next((e for e in by_vid.get(v, []) if abs(e[3] - f) <= gap), None)
            if hit is not None:
                hit[2] += 1
                continue
            e = [r, sc, 1, f]
            kept.append(e)
            by_vid.setdefault(v, []).append(e)
            if len(kept) >= k:
                break
        return [(e[0], e[1], e[2]) for e in kept]

    def chain(self, event_scores: list[np.ndarray], gaps: list[tuple[float, float] | None], k: int,
              mask=None, alpha: float = 0.01, beta: float = 0.01, per_event: int = 150,
              per_video: int = 40, dedup_gap: int | None = None):
        """k sự kiện theo thứ tự thời gian trong cùng giờ/video (ATLAS, src/chain.py).

        Mỗi giờ/video: chỉ xét các frame nằm trong top-`per_event` của ÍT NHẤT 1 sự kiện (trong giờ đó)
        để ma trận DP nhỏ; frame index dùng làm thời gian (≈ giây). gaps[i] = (min, max) frame giữa
        sự kiện i và i+1. dedup_gap: bỏ chuỗi có BẤT KỲ sự kiện nào nằm trong ±dedup_gap frame của
        cùng sự kiện đó ở 1 chuỗi tốt hơn đã giữ -> mỗi chuỗi trên gallery là 1 lần xảy ra khác nhau
        (không lặp lại E1/E2 chỉ đổi E3); phương án khác cho từng sự kiện xem bằng ảnh lân cận.
        Trả về [(tuple các row theo thứ tự sự kiện, điểm chuỗi)] tốt nhất trước."""
        from .chain import atlas_align

        S = np.stack([np.asarray(s, dtype=np.float32) for s in event_scores])  # (E, N)
        allowed = np.ones(self.N, bool) if mask is None else np.asarray(mask, bool)
        cands = []
        for vid, ids in self.by_video.items():
            ids = ids[allowed[ids]]
            if len(ids) < len(S):
                continue
            sub = S[:, ids]
            m = min(per_event, len(ids))
            cols = np.unique(np.argpartition(-sub, m - 1, axis=1)[:, :m])  # vị trí trong ids, tăng dần theo frame
            if len(cols) < len(S):
                continue
            for c, sc in atlas_align(sub[:, cols], self.frame[ids[cols]], gaps, alpha, beta, top_n=per_video):
                cands.append((tuple(int(ids[cols[j]]) for j in c), sc))
        cands.sort(key=lambda t: -t[1])
        out = []
        for rows, sc in cands:
            if dedup_gap is not None and any(
                    self.video[rows[0]] == self.video[kr[0]]
                    and any(abs(int(self.frame[a]) - int(self.frame[b])) <= dedup_gap for a, b in zip(rows, kr))
                    for kr, _ in out):
                continue
            out.append((rows, sc))
            if len(out) >= k:
                break
        return out

    def neighbors(self, row: int, n: int = 10) -> list[int]:
        ids = self.by_video[self.video[row]]
        p = self.pos_in_video[row]
        return ids[max(0, p - n): p + n + 1].tolist()

    def row_info(self, row: int) -> dict:
        return self.meta.iloc[row].to_dict()

    def path(self, row: int) -> str:
        return str(Path(self.cfg["data_root"]) / self.meta.relpath.iat[row])
