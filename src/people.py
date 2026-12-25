"""Chỉ mục NGƯỜI (dùng chung cho mọi câu hỏi về người):
- tìm 1 người theo mô tả, tìm người giống,
- chấm điểm 1 THUỘC TÍNH bất kỳ do người dùng gõ (đeo kính, đeo camera trên đầu, mặc tạp dề...),
- gom nhóm theo ngoại hình để đếm số người khác nhau (lọc theo thuộc tính nếu có).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _norm(X):
    X = X.astype(np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _z(s):
    return (s - s.mean()) / (s.std() + 1e-8)


class PeopleIndex:
    def __init__(self, cfg: dict, engine):
        d = Path(cfg["index_dir"]) / "people"
        self.p = pd.read_csv(d / "people.csv")
        key = str(self.p.model.iat[0]) if len(self.p) else cfg["models"][0]["key"]
        ep = d / f"emb_{key}.npy"
        if not ep.exists():
            raise FileNotFoundError(f"chưa có {ep.name} — cell 4b chạy với --skip-embed hoặc chưa xong phần embedding")
        self.X = _norm(np.load(ep))  # toàn thân
        hp = d / f"emb_head_{key}.npy"
        self.H = _norm(np.load(hp)) if hp.exists() else None  # vùng đầu (kính, mũ, camera...)
        if len(self.X) != len(self.p) or (self.H is not None and len(self.H) != len(self.p)):
            raise ValueError(f"embedding người ({len(self.X)}) không khớp people.csv ({len(self.p)}) — "
                             f"cell 4b chưa chạy xong phần embedding (hoặc chạy với --skip-embed)")
        if self.H is None:
            print("[people] chưa có embedding vùng đầu -> thuộc tính chỉ chấm trên toàn thân "
                  "(chạy lại build_people.py để có)")
        self.model = next((m for m in engine.models if m["key"] == key), None)
        self.engine = engine
        self.thumb_dir = Path(cfg["index_dir"]) / "people_thumbs"
        self._link_cache = {}
        print(f"[people] {len(self.p)} người, model '{key}'")

    # ---------------------------------------------------------------- crops
    def thumb(self, pid: int) -> str:
        out = self.thumb_dir / f"{pid}.jpg"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            r = self.p.iloc[pid]
            with Image.open(self.engine.path(int(r.row))) as im:
                w, h = r.x2 - r.x1, r.y2 - r.y1
                c = im.convert("RGB").crop((max(0, int(r.x1 - .06 * w)), max(0, int(r.y1 - .06 * h)),
                                            int(r.x2 + .06 * w), int(r.y2 + .06 * h)))
                c.thumbnail((200, 260))
                tmp = out.with_suffix(".tmp.jpg")
                c.save(tmp, quality=85)
                tmp.replace(out)
        return str(out)

    def boxed(self, pid: int) -> str:
        """Ảnh gốc có khoanh khung đỏ quanh người này."""
        out = self.thumb_dir.parent / "people_boxes" / f"{pid}.jpg"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            from PIL import ImageDraw

            r = self.p.iloc[pid]
            with Image.open(self.engine.path(int(r.row))) as im:
                im = im.convert("RGB")
                w = max(4, im.width // 250)
                ImageDraw.Draw(im).rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 30, 30), width=w)
                tmp = out.with_suffix(".tmp.jpg")
                im.save(tmp, quality=88)
                tmp.replace(out)
        return str(out)

    def row_of(self, pid: int) -> int:
        return int(self.p.row.iat[pid])

    def caption(self, pid: int, extra: str = "") -> str:
        return f"{self.engine.meta.stem.iat[self.row_of(pid)]}{extra}"

    # --------------------------------------------------------------- text
    def _text_vec(self, vi: str, en: str):
        m = self.model
        if m is None or m.get("enc") is None:
            raise RuntimeError("Model của chỉ mục người không được nạp trong app")
        texts = [t for t, ok in ((vi, m.get("query_lang") in ("vi", "both")),
                                 (en, m.get("query_lang") in ("en", "both"))) if t and ok] or [vi or en]
        enc = getattr(self.engine, "_encode", None)  # dùng chung cache câu của engine (app + benchmark --text-cache)
        q = (enc(m, texts) if enc else m["enc"].encode_text(texts)).mean(0)
        return q / (np.linalg.norm(q) + 1e-8)

    def frame_scores(self, vi: str, en: str, n_frames: int) -> np.ndarray:
        """Điểm 'người khớp mô tả nhất' cho từng ẢNH: max cosine giữa câu và vector toàn thân của mọi người
        trong ảnh đó. Ảnh không có người nhận điểm thấp nhất (không có bằng chứng).
        Dùng để cộng vào điểm cả khung khi đề tả 1 người (camera cố định: thứ phân biệt các ảnh là người)."""
        q = self._text_vec(vi, en)
        s = (self.X @ q).astype(np.float32)
        out = np.full(n_frames, -np.inf, np.float32)
        if len(s):
            np.maximum.at(out, self.p.row.to_numpy(), s)
        out[~np.isfinite(out)] = float(s.min()) if len(s) else 0.0
        return out

    def text_search(self, vi: str, en: str, k: int = 60):
        s = self.X @ self._text_vec(vi, en)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    def attr_z(self, vi: str, en: str) -> np.ndarray:
        """Điểm thuộc tính (z-score) cho từng người: lấy max giữa toàn thân và vùng đầu.
        z >= ~1: thấy rõ thuộc tính. Điểm thấp KHÔNG có nghĩa là không có (có thể quay lưng/bị che)."""
        q = self._text_vec(vi, en)
        z = _z(self.X @ q)
        if self.H is not None:
            z = np.maximum(z, _z(self.H @ q))
        return z

    def order_members(self, mem) -> list[int]:
        """Sắp người trong nhóm: giống ĐA SỐ nhất lên đầu, ảnh lạc loài (gom nhầm) xuống cuối."""
        mem = np.asarray(mem)
        c = self.X[mem].mean(0)
        sim = self.X[mem] @ (c / (np.linalg.norm(c) + 1e-8))
        return mem[np.argsort(-sim)].tolist()

    def similar(self, pid: int, k: int = 60):
        s = self.X @ self.X[pid]
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]

    # -------------------------------------------------------------- counting
    def max_per_frame(self, attr: np.ndarray | None = None, thr: float = 1.0, top: int = 12):
        """Khung hình có nhiều người nhất (có thuộc tính nếu có) -> chặn dưới cho số người."""
        sel = self.p if attr is None else self.p[attr >= thr]
        cnt = sel.groupby("row").size().sort_values(ascending=False).head(top)
        return [(int(r), int(n)) for r, n in cnt.items()]

    def _conflict(self, ids, lab) -> float:
        """Tỉ lệ cặp người CÙNG KHUNG HÌNH bị xếp chung nhóm (phải ~0 nếu mỗi nhóm đúng là 1 người)."""
        df = pd.DataFrame({"row": self.p.row.to_numpy()[ids], "lab": lab})
        k = df.groupby("row").size()
        total = float((k * (k - 1) / 2).sum())
        if total == 0:
            return 0.0
        c = df.groupby(["row", "lab"]).size()
        return float((c * (c - 1) / 2).sum()) / total

    # ------------------------------------------------------------ re-id
    def features(self, kind: str = "body+head") -> np.ndarray:
        """'body' = toàn thân (quần áo); 'body+head' = ghép thêm vùng đầu (tóc, kính, mũ, mặt) —
        giúp tách những người mặc cùng đồng phục."""
        if kind == "body+head" and self.H is not None:
            return _norm(np.concatenate([self.X, self.H], 1))
        return self.X

    def tracklets(self, ids: np.ndarray, max_gap: int = 12, min_iou: float = 0.5) -> np.ndarray:
        """Nối người ở 2 frame liền nhau của cùng giờ/video (cách <= max_gap frame) có khung chồng lên nhau
        (IoU >= min_iou, ghép 1-1) -> chắc chắn cùng 1 người. Trả về nhãn vệt cho từng phần tử của ids."""
        parent = np.arange(len(ids))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        P = self.p.iloc[ids]
        vid = self.engine.video[P.row.to_numpy()]
        frm = self.engine.frame[P.row.to_numpy()]
        box = P[["x1", "y1", "x2", "y2"]].to_numpy()
        df = pd.DataFrame({"i": np.arange(len(ids)), "v": vid, "f": frm})
        for _, g in df.groupby("v"):
            frames = np.sort(g.f.unique())
            by_f = {f: gg.i.to_numpy() for f, gg in g.groupby("f")}
            for fa, fb in zip(frames[:-1], frames[1:]):
                if fb - fa > max_gap:
                    continue
                A, B = by_f[fa], by_f[fb]
                ba, bb = box[A][:, None, :], box[B][None, :, :]
                iw = np.clip(np.minimum(ba[..., 2], bb[..., 2]) - np.maximum(ba[..., 0], bb[..., 0]), 0, None)
                ih = np.clip(np.minimum(ba[..., 3], bb[..., 3]) - np.maximum(ba[..., 1], bb[..., 1]), 0, None)
                inter = iw * ih
                area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
                iou = inter / (area(ba) + area(bb) - inter + 1e-6)
                used_a, used_b = set(), set()
                for flat in np.argsort(-iou, axis=None):
                    x, y = divmod(int(flat), iou.shape[1])
                    if iou[x, y] < min_iou:
                        break
                    if x in used_a or y in used_b:
                        continue
                    used_a.add(x)
                    used_b.add(y)
                    parent[find(A[x])] = find(B[y])
        roots = np.array([find(i) for i in range(len(ids))])
        return np.unique(roots, return_inverse=True)[1]

    def _split_conflicts(self, groups_units, unit_rows, UF):
        """Tách đệ quy nhóm nào còn 2 người cùng 1 khung hình (ràng buộc cứng)."""
        from scipy.cluster.hierarchy import fcluster, linkage

        out = []
        stack = [list(g) for g in groups_units]
        while stack:
            g = stack.pop()
            rows = np.concatenate([unit_rows[u] for u in g])
            if len(rows) == len(np.unique(rows)) or len(g) == 1:
                out.append(g)
                continue
            if len(g) == 2:
                stack += [[g[0]], [g[1]]]
                continue
            lab = fcluster(linkage(UF[g], "average", metric="cosine"), t=2, criterion="maxclust")
            parts = [[u for u, l in zip(g, lab) if l == k] for k in np.unique(lab)]
            if len(parts) < 2:  # không tách được theo ngoại hình -> tách đôi theo thứ tự
                parts = [g[: len(g) // 2], g[len(g) // 2:]]
            stack += parts
        return out

    def cluster(self, dist: float = 0.0, min_size: int = 3, attr: np.ndarray | None = None,
                thr: float = 1.0, only_attr: bool = True, max_crops: int = 6000, max_conflict: float = 0.02,
                feature: str = "body+head", use_tracklets: bool = True, split: bool = True):
        """Gom nhóm người (average linkage, cosine) với 2 ràng buộc:
          - cùng vệt (tracklet: frame liền nhau, khung chồng nhau) -> buộc cùng nhóm,
          - cùng khung hình -> không được cùng nhóm (split=True tách đệ quy nhóm vi phạm).
        dist <= 0 -> TỰ CHỌN ngưỡng: lớn nhất sao cho <= max_conflict cặp cùng khung hình bị gộp (trước khi tách).
        Trả về (nhóm sắp theo số ảnh giảm dần, ngưỡng đã dùng, tỉ lệ xung đột sau cùng)."""
        from scipy.cluster.hierarchy import fcluster, linkage

        # Người nhỏ (< 60 px, thường ngồi ở phòng khách phía sau) vẫn được ĐẾM, nhưng ảnh cắt quá nhỏ để so ngoại hình
        # -> không đưa vào gom nhóm (giữ đúng hành vi cũ khi build_people.py còn lọc --min-height 60).
        h = (self.p.y2 - self.p.y1).to_numpy()
        ids = np.flatnonzero(h >= 60) if (h >= 60).any() else np.arange(len(self.p))
        conf = self.p.conf.to_numpy()
        if len(ids) > max_crops:  # giữ các khung người rõ nhất
            area = ((self.p.x2 - self.p.x1) * (self.p.y2 - self.p.y1)).to_numpy()
            ids = np.sort(ids[np.argsort(-(conf[ids] * np.sqrt(area[ids])))[:max_crops]])
        F = self.features(feature)[ids]
        key = (len(ids), int(ids.sum()), feature, use_tracklets)
        if key not in self._link_cache:
            unit = self.tracklets(ids) if use_tracklets else np.arange(len(ids))
            n_u = unit.max() + 1
            UF = np.zeros((n_u, F.shape[1]), np.float32)
            np.add.at(UF, unit, F)
            UF = _norm(UF)
            rows_all = self.p.row.to_numpy()[ids]
            unit_rows = [rows_all[unit == u] for u in range(n_u)]
            Z = linkage(UF, "average", metric="cosine") if n_u > 1 else None
            self._link_cache = {key: (unit, UF, unit_rows, Z)}
        unit, UF, unit_rows, Z = self._link_cache[key]
        n_u = len(unit_rows)
        cut = lambda t: fcluster(Z, t=t, criterion="distance") if Z is not None else np.ones(n_u, int)
        if dist <= 0 and Z is not None:
            dist = float(np.quantile(Z[:, 2], 0.02))
            for t in np.linspace(np.quantile(Z[:, 2], 0.02), np.quantile(Z[:, 2], 0.999), 60):
                if self._conflict(ids, cut(t)[unit]) > max_conflict:
                    break
                dist = float(t)
        ulab = cut(dist)
        groups_units = [list(np.where(ulab == c)[0]) for c in np.unique(ulab)]
        if split:
            groups_units = self._split_conflicts(groups_units, unit_rows, UF)
        lab = np.empty(len(ids), int)
        for gi, g in enumerate(groups_units):
            for u in g:
                lab[unit == u] = gi
        conflict = self._conflict(ids, lab)
        groups = []
        for c in np.unique(lab):
            mem = ids[lab == c]
            if len(mem) < min_size:
                continue
            frac = float((attr[mem] >= thr).mean()) if attr is not None else None
            if attr is not None and only_attr and frac < 0.2:
                continue
            rep = self.order_members(mem)[0]  # ảnh điển hình nhất của nhóm
            groups.append({"members": mem.tolist(), "rep": rep, "size": len(mem), "attr_frac": frac})
        groups.sort(key=lambda g: -g["size"])
        self.last_labels = (ids, lab)
        return groups, dist, conflict
