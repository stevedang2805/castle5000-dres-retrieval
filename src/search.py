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


def load_person_counts(index_dir, n: int, conf: float = 0.3) -> np.ndarray | None:
    """Số người YOLO đếm được trên mỗi ảnh (mảng n, ngưỡng conf giống app/build_people.py) — None nếu chưa có cell 4b."""
    f = Path(index_dir) / "people" / "people.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f, usecols=["row", "conf"])
    g = p[p.conf >= conf].groupby("row").size()
    out = np.zeros(n, dtype=np.int16)
    out[g.index.to_numpy(dtype=int)] = g.to_numpy()
    return out


def add_count_prior(scores: np.ndarray, counts, n_say, weight: float, min_n: int = 4,
                    lo: int = 3, hi: int = 1) -> np.ndarray:
    """Câu nói 'n người' (n >= min_n) -> cộng `weight` (đơn vị z-score) cho ảnh có máy đếm trong [n-lo, n+hi].
    Máy hay đếm THIẾU 1–3 người (ảnh đông) nên cửa sổ lệch về phía nhỏ. Chỉ dùng cho n lớn: đo trên đề thi thật,
    '1 người'/'2 người' thường là 1 người trong nhiều người nên số đếm không nói lên gì, còn '10 người' chỉ ~5% ảnh khớp."""
    if not weight or counts is None or not n_say or n_say < min_n:
        return scores
    c = np.asarray(counts)
    s = scores.copy()
    s[(c >= n_say - lo) & (c <= n_say + hi)] += float(weight)
    return s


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
            info = json.loads((d / "info.json").read_text(encoding="utf-8")) if (d / "info.json").exists() else {}
            if info and (info.get("arch") != m["arch"] or info.get("pretrained") != m["pretrained"]):
                print(f"[search] CẢNH BÁO '{m['key']}': embedding được tạo bằng {info} khác config!")
            enc = None
            if load_text_models:
                if encoder_factory:
                    enc = encoder_factory(m)
                elif m.get("pretrained") == "hf":  # Qwen3-VL-Embedding (tuỳ chọn, cần GPU) — lỗi thì tìm bằng các model còn lại
                    try:
                        from .qwen_vl import QwenTextEncoder

                        enc = QwenTextEncoder(m["arch"], m.get("quant", ""), vram_gb=m.get("vram_gb", 4.0))
                    except Exception as e:
                        print(f"[search] BỎ QUA model '{m['key']}' ({type(e).__name__}: {e}) -> dùng các model còn lại")
                        continue
                else:
                    from .encoders import OpenCLIPEncoder

                    enc = OpenCLIPEncoder(m["arch"], m["pretrained"], cfg.get("query_device", "cpu"),
                                          text_only=True)
            entry = {**m, "emb": emb, "enc": enc, "tiles": None}
            td = index_dir / "tiles" / m["key"]  # chỉ mục theo ô ảnh (build_tiles.py) — tuỳ chọn
            if td.exists() and any(td.glob("part_*.npy")):
                tinfo = json.loads((td / "info.json").read_text(encoding="utf-8")) if (td / "info.json").exists() else {}
                nt = int(tinfo.get("tiles", 8))
                tl = load_embeddings(td)
                if tl.shape[0] == self.N * nt and tinfo.get("arch", m["arch"]) == m["arch"]:
                    entry["tiles"], entry["n_tiles"] = tl, nt
                    print(f"[search] model '{m['key']}': + {nt} ô/ảnh {tl.shape}")
                else:
                    print(f"[search] bỏ qua ô ảnh '{m['key']}' ({tl.shape[0]} ô, cần {self.N * nt}) — chạy lại build_tiles.py")
            self.models.append(entry)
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

    def model_scores(self, vi: str, en: str, split: bool = True, query_mode: str | None = None, skip=()) -> dict:
        """Điểm thô của từng model: {key: array N}; skip = các key bỏ qua. query_mode:
        'avg'   = trung bình embedding của cả câu + từng câu con rồi tính cosine (mặc định cũ),
        'multi' = cosine riêng cho từng câu -> z-score -> trung bình (mỗi chi tiết có tiếng nói ngang nhau)."""
        query_mode = query_mode or self.cfg.get("search", {}).get("query_mode", "avg")
        out = {}
        for m in self.models:
            texts = [] if m["key"] in skip else self._texts(m, vi, en, split)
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

    @property
    def has_tiles(self) -> bool:
        return any(m.get("tiles") is not None for m in self.models)

    def tile_scores(self, vi: str, en: str, split: bool = True) -> dict:
        """Điểm theo ô ảnh của từng model: {key: array N} = cosine của ô khớp nhất trong mỗi ảnh (build_tiles.py)."""
        out = {}
        for m in self.models:
            if m.get("tiles") is None:
                continue
            texts = self._texts(m, vi, en, split)
            if not texts:
                continue
            q = self._encode(m, texts).mean(0)
            out[m["key"]] = (m["tiles"] @ (q / (np.linalg.norm(q) + 1e-8))).reshape(self.N, m["n_tiles"]).max(1)
        return out

    def text_scores(self, vi: str, en: str, split: bool = True, fusion: str | None = None,
                    weights: dict | None = None, query_mode: str | None = None,
                    tile_weight: float | None = None, skip=()) -> np.ndarray:
        """tile_weight: trọng số điểm ô ảnh (None = search.tile_weight trong config, mặc định 0 = tắt).
        skip: key các model không dùng cho lần này."""
        per = self.model_scores(vi, en, split, query_mode, skip)
        if not per:
            if vi and not en:  # không có model nào nhận tiếng Việt -> đành dùng câu gốc cho model EN
                return self.text_scores(vi, vi, split, fusion, weights, query_mode, tile_weight, skip)
            raise ValueError("Truy vấn rỗng")
        total = self.fuse(per, fusion, weights)
        tw = self.cfg.get("search", {}).get("tile_weight", 0) if tile_weight is None else tile_weight
        if tw and self.has_tiles:
            tiles = self.tile_scores(vi, en, split)
            if tiles:
                total = total + float(tw) * self.fuse(tiles, fusion, weights)
        return total

    # ----------------------------------------------------------------- image
    def image_scores(self, row: int) -> np.ndarray:
        total = np.zeros(self.N, dtype=np.float32)
        for m in self.models:
            total += float(m.get("weight", 1.0)) * _zscore(m["emb"] @ m["emb"][row])
        return total

    def feedback_scores(self, pos, neg=()) -> np.ndarray:
        """Relevance feedback DO NGƯỜI chọn: trung bình image_scores() của các ảnh đã 👍 trừ trung bình của các ảnh
        đã 👎 (mỗi ảnh đã z-score theo từng model nên cộng thẳng vào text_scores() được). Khác PRF tự động (đo thấy
        hại — xem prf_scores) ở chỗ ảnh "đúng" là do NGƯỜI xác nhận, không phải cứ lấy top. Đo trên đề thi thật
        (docs/ket_qua_ablation.md, mô phỏng 1 lần 👍 ảnh cùng cảnh): top-5 36% -> 52%, MRR 0.333 -> 0.409."""
        pos, neg = list(pos or []), list(neg or [])
        if not pos and not neg:
            return np.zeros(self.N, dtype=np.float32)
        p = np.mean([self.image_scores(r) for r in pos], axis=0) if pos else None
        n = np.mean([self.image_scores(r) for r in neg], axis=0) if neg else None
        if p is None:
            return -n
        if n is None:
            return p
        return p - n

    # ---------------------------------------------------------------- refine
    def prf_scores(self, scores: np.ndarray, m: int = 5, mask=None, gap: int = 30,
                   weights: dict | None = None) -> np.ndarray:
        """Pseudo-relevance feedback (Rocchio trong không gian ảnh): lấy `m` SỰ KIỆN đầu bảng (không lấy 5 ảnh gần
        giống nhau của cùng 1 cảnh), trung bình embedding ảnh của chúng rồi chấm lại mọi ảnh theo độ giống tâm đó.
        Không cần người dùng chọn ảnh — bản tự động của relevance feedback (Ma & Ngo, ICMR'25)."""
        top = [r for r, _, _ in self.topk_events(scores, m, mask, gap=gap)]
        if not top:
            return np.zeros(self.N, dtype=np.float32)
        per = {}
        for mod in self.models:
            c = mod["emb"][top].mean(0)
            per[mod["key"]] = mod["emb"] @ (c / (np.linalg.norm(c) + 1e-8))
        return self.fuse(per, "zsum", weights)

    def temporal_smooth(self, scores: np.ndarray, window: int = 2, gamma: float = 0.5) -> np.ndarray:
        """Làm mượt điểm theo thời gian: ảnh liền kề trong cùng giờ là cùng 1 sự kiện nên điểm nhiễu của 1 ảnh được
        kéo về trung bình ±`window` ảnh: điểm' = (1-γ)·điểm + γ·trung bình cửa sổ. γ=0 = không đổi."""
        if not gamma or window < 1:
            return scores
        out = np.empty(self.N, dtype=np.float32)
        k = 2 * window + 1
        ker = np.ones(k, dtype=np.float32) / k
        for ids in self.by_video.values():
            x = scores[ids].astype(np.float32)
            m = np.convolve(np.pad(x, window, mode="edge"), ker, mode="valid")
            out[ids] = (1.0 - gamma) * x + gamma * m
        return out

    def refine(self, scores: np.ndarray, mask=None, prf_weight: float | None = None, prf_k: int | None = None,
               smooth_gamma: float | None = None, smooth_window: int | None = None, gap: int = 30,
               weights: dict | None = None) -> np.ndarray:
        """Bước sau khi có điểm chữ (+ giờ/số người): PRF rồi làm mượt thời gian. None = lấy từ config (search.*),
        mặc định đều 0 = tắt. Điểm PRF được z-score nên prf_weight cùng đơn vị với điểm chữ đã chuẩn hoá."""
        cfg = self.cfg.get("search", {})
        pw = cfg.get("prf_weight", 0) if prf_weight is None else prf_weight
        pk = int(cfg.get("prf_k", 5) if prf_k is None else prf_k)
        g = cfg.get("smooth_gamma", 0) if smooth_gamma is None else smooth_gamma
        w = int(cfg.get("smooth_window", 2) if smooth_window is None else smooth_window)
        if pw:
            scores = scores + float(pw) * self.prf_scores(scores, pk, mask, gap, weights)
        if g:
            scores = self.temporal_smooth(scores, w, float(g))
        return scores

    # --------------------------------------------------------------- helpers
    def mask(self, videos="", batches: str = "") -> np.ndarray | None:
        """videos: chuỗi '11,13' (ô gõ tay cũ / log cũ) hoặc danh sách ['11', '13'] (ô chọn nhiều giờ)."""
        mk = None
        if isinstance(videos, (list, tuple, set)):
            videos = ",".join(str(v) for v in videos)
        videos = videos or ""
        if videos.strip():
            vs = {v.strip().zfill(2) if v.strip().isdigit() else v.strip()
                  for v in videos.replace(";", ",").split(",") if v.strip()}
            mk = self.meta.video.isin(vs).to_numpy()
        if batches.strip():
            bs = {b.strip() for b in batches.replace(";", ",").split(",") if b.strip()}
            mb = self.meta.batch.isin(bs).to_numpy()
            mk = mb if mk is None else (mk & mb)
        return mk

    def hours_mask(self, hours) -> np.ndarray | None:
        """[8, 9] -> mask các ảnh thuộc giờ 08, 09 (None nếu danh sách rỗng)."""
        if not hours:
            return None
        return self.meta.video.isin({f"{int(h):02d}" for h in hours}).to_numpy()

    def apply_hours(self, scores: np.ndarray, mask, hours, mode) -> tuple[np.ndarray, np.ndarray | None]:
        """Ưu tiên giờ đọc được từ gợi ý (src/timehint.py). mode: 'filter' = chỉ giữ các giờ đó,
        số > 0 = cộng thêm bấy nhiêu (đơn vị z-score) cho ảnh trong các giờ đó, None/0 = bỏ qua."""
        hm = self.hours_mask(hours)
        if hm is None or not mode:
            return scores, mask
        if mode == "filter":
            return scores, hm if mask is None else (mask & hm)
        s = scores.copy()
        s[hm] += float(mode)
        return s, mask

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

    def extent(self, scores: np.ndarray, row: int, margin: float = 1.0, tol: int = 2) -> tuple[int, int]:
        """Đoạn liền kề (cùng giờ) quanh `row` mà điểm còn >= điểm(row) − margin: trả (ảnh đầu, ảnh cuối) của đoạn.
        Cho phép gián đoạn tối đa `tol` ảnh điểm thấp liên tiếp (nhiễu) — dùng để nhảy tới 'ảnh ĐẦU TIÊN / CUỐI CÙNG
        còn thấy vật này' (KIS13 'tấm cuối còn đĩa cheese', KIS15 'ảnh đầu tiên trên bàn trà'). scores = điểm truy vấn
        chữ, hoặc image_scores(row) khi không có chữ."""
        ids = self.by_video[self.video[row]]
        p = int(self.pos_in_video[row])
        thr = float(scores[row]) - float(margin)
        ends = []
        for step in (-1, 1):
            best, miss, i = p, 0, p
            while 0 <= i + step < len(ids):
                i += step
                if scores[ids[i]] >= thr:
                    best, miss = i, 0
                else:
                    miss += 1
                    if miss > tol:
                        break
            ends.append(int(ids[best]))
        return ends[0], ends[1]

    def neighbors(self, row: int, n: int = 10) -> list[int]:
        ids = self.by_video[self.video[row]]
        p = self.pos_in_video[row]
        return ids[max(0, p - n): p + n + 1].tolist()

    def row_info(self, row: int) -> dict:
        return self.meta.iloc[row].to_dict()

    def path(self, row: int) -> str:
        return str(Path(self.cfg["data_root"]) / self.meta.relpath.iat[row])
