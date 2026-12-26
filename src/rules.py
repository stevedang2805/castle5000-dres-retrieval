"""Bộ phân tích câu theo LUẬT (rule-based) + chấm điểm bằng NHÃN đã gắn sẵn cho từng ảnh.

Ý tưởng giống các hệ lifelog / AI Challenge dùng "bộ lọc metadata": đọc từ câu tiếng Việt những ràng buộc rõ ràng
(bao nhiêu nữ / nam, ai mặc áo màu gì, có vật gì) rồi so với nhãn máy đã gắn cho mọi ảnh (YOLO: người + vật;
zero-shot SigLIP2: giới tính, màu áo của từng người — bench/person_attrs.py; tuỳ chọn: nhãn VLM / YOLOE).
Mỗi ràng buộc là 1 điểm cộng MỀM (không loại ảnh), trọng số chọn trên bộ chỉnh tham số.

Tách riêng khỏi CLIP vì: CLIP đọc tối đa 64 token, không đếm được, hay nhầm "áo xanh của người A" với
"áo xám của người B" (gán thuộc tính sai người — Yuksekgonul et al. ICLR'23 "bag-of-words"); luật thì giải thích được.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

NUM = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
_NUM_RE = r"(\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)"
MAN_W = r"(?:người đàn ông|đàn ông|chàng trai|anh chàng|thanh niên|anh|ông|nam|thầy|cậu)"
WOMAN_W = r"(?:người phụ nữ|phụ nữ|cô gái|cô|chị|bà|nữ)"

# màu áo tiếng Việt -> các lớp màu của bench/person_attrs.py (cụm dài đặt trước cụm ngắn)
COLOR_VI = [
    ("xanh dương", ["blue", "navy blue", "light blue"]), ("xanh lam", ["blue", "navy blue", "light blue"]),
    ("xanh nước biển", ["blue", "navy blue"]), ("xanh da trời", ["light blue", "blue"]),
    ("xanh lá", ["green", "dark green"]), ("xanh lục", ["green", "dark green"]),
    ("xanh đậm", ["navy blue", "dark green", "blue"]), ("xanh đen", ["navy blue", "black"]),
    ("xanh than", ["navy blue"]), ("xanh nhạt", ["light blue"]),
    ("xanh", ["blue", "navy blue", "light blue", "green", "dark green"]),
    ("tối màu", ["black", "navy blue", "dark green", "brown", "gray"]),
    ("sẫm màu", ["black", "navy blue", "dark green", "brown", "gray"]),
    ("đỏ hồng", ["red", "pink"]), ("đỏ", ["red"]), ("hồng", ["pink"]), ("trắng", ["white"]),
    ("đen", ["black"]), ("xám", ["gray"]), ("sám", ["gray"]), ("ghi", ["gray"]), ("vàng", ["yellow"]),
    ("cam", ["orange"]), ("nâu", ["brown"]), ("tím", ["purple"]), ("be", ["beige"]), ("kem", ["beige"]),
]
PATTERN_VI = [("sọc caro", ["plaid", "checkered"]), ("kẻ caro", ["plaid", "checkered"]), ("caro", ["plaid", "checkered"]),
              ("kẻ ô", ["plaid", "checkered"]), ("ô vuông", ["plaid", "checkered"]), ("kẻ sọc", ["striped"]),
              ("sọc", ["striped"])]
# từ chỉ áo / đồ (thân trên); "mặt áo" (gõ nhầm của "mặc áo") vẫn khớp vì chỉ cần chữ "áo"
GARMENT = (r"(?<!\w)(?:áo(?:\s+(?:sơ mi|thun|phông|polo|khoác|len|ba lỗ|dài tay|ngắn tay|vest|hoodie|thể thao))*"
           r"|sơ mi|đồ|trang phục)(?!\w)")
# cửa sổ màu sau từ áo dừng ở dấu câu / động từ / món đồ khác ("áo trắng dài tay và váy đen" -> chỉ lấy "trắng")
_STOP = re.compile(r"[,;.!?]|(?<!\w)(?:đeo|đứng|cầm|và|quần|váy|giày|đang|đi|tay|đội|cúi|ngồi|ở|cạnh|với|bên|còn"
                   r"|người|nhưng)(?!\w)")
_OTHER_EVENT = re.compile(r"(?<!\w)(?:sau đó|trước đó|lúc sau|một lúc sau|rồi sau)(?!\w)")

# vật -> tên lớp COCO của YOLO (index/people/objects.csv). Cụm dài trước; chỉ khớp nguyên từ.
OBJ_VI = [
    ("tủ lạnh", "refrigerator"), ("lò vi sóng", "microwave"), ("lò nướng", "oven"), ("dùng bếp", "oven"),
    ("bếp ga", "oven"), ("bếp từ", "oven"), ("mặt bếp", "oven"), ("bồn rửa", "sink"), ("chậu rửa", "sink"),
    ("rửa chén", "sink"), ("rửa bát", "sink"), ("ghế sofa", "couch"), ("sofa", "couch"), ("ghế dài", "couch"),
    ("ghế", "chair"), ("ly rượu", "wine glass"), ("chai", "bottle"), ("cái ly", "cup"), ("ly", "cup"),
    ("cốc", "cup"), ("tách", "cup"), ("tô", "bowl"), ("bát", "bowl"), ("dao", "knife"), ("kéo", "scissors"),
    ("thìa", "spoon"), ("muỗng", "spoon"), ("máy tính xách tay", "laptop"), ("laptop", "laptop"),
    ("máy tính", "laptop"), ("điện thoại", "cell phone"), ("tivi", "tv"), ("ti vi", "tv"), ("chuối", "banana"),
    ("quả cam", "orange"), ("trái cam", "orange"), ("táo", "apple"), ("cà rốt", "carrot"), ("sách", "book"),
    ("bình hoa", "vase"), ("lọ hoa", "vase"), ("chậu cây", "potted plant"), ("cây cảnh", "potted plant"),
    ("bàn ăn", "dining table"), ("túi xách", "handbag"), ("ba lô", "backpack"), ("con chó", "dog"),
    ("con mèo", "cat"), ("giường", "bed"), ("đồng hồ", "clock"), ("máy nướng bánh mì", "toaster"),
]
ALONE_RE = r"(?:1 mình|một mình|không có ai|chỉ có 1 người|chỉ có một người)"

# vật -> tên lớp của YOLOE prompt-free (~4.585 tên, bench/yoloe_tags.py -> index/people/yoloe_objects.csv): phủ được
# vật NGOÀI COCO của đề thi (dứa, thớt, chảo, ấm trà, khăn, tạp dề, khay giấy bạc...). Cụm dài trước; cụm có danh sách
# rỗng chỉ để "nuốt" chữ (vd "bàn trà" không phải gói trà). Không đưa "camera": ai cũng đeo camera trên đầu.
_SINK = ["kitchen sink", "sink"]
_BIN = ["waste container", "recycling bin", "bin", "garbage"]
OBJ_VI_OPEN = [
    ("máy nướng bánh mì", ["toaster"]), ("bàn trà", []), ("ghế quầy bar", ["bar stool"]), ("rửa chén bát", _SINK),
    ("rửa chén", _SINK), ("rửa bát", _SINK),
    ("quả dứa", ["pineapple"]), ("trái dứa", ["pineapple"]), ("dứa", ["pineapple"]), ("quả thơm", ["pineapple"]),
    ("trái thơm", ["pineapple"]), ("thớt", ["cutting board"]), ("ấm trà", ["tea pot"]),
    ("ấm nước", ["tea pot", "jug", "thermos"]), ("gói trà", ["tea", "tea bag"]), ("trà", ["tea", "tea bag"]),
    ("chảo", ["frying pan", "pan", "wok"]), ("nồi cơm", ["rice cooker"]), ("nồi", ["pot", "crock pot", "pressure cooker"]),
    ("tạp dề", ["apron"]), ("khăn", ["towel", "hand towel", "dishrag", "face towel"]), ("sọt rác", _BIN),
    ("thùng rác", _BIN), ("giấy bạc", ["foil"]), ("khay nhôm", ["tray", "foil"]), ("khay", ["tray"]),
    ("phô mai", ["cheese"]), ("cheese", ["cheese"]), ("đĩa", ["plate", "dishes"]), ("cây thông", ["christmas tree"]),
    ("tủ lạnh", ["fridge"]), ("mã qr", ["qr code"]), ("qr code", ["qr code"]), ("laptop", ["laptop"]),
    ("máy tính", ["laptop", "computer screen"]), ("nước cam", ["orange juice", "juice"]),
    ("hộp", ["carton", "box", "cardboard box"]), ("chai", ["bottle", "glass bottle"]),
    ("cốc", ["mug", "cup", "coffee cup"]), ("ly", ["cup", "mug", "wine glass", "beer glass"]),
    ("tô thủy tinh", ["glass bowl", "bowl"]), ("tô", ["bowl", "mixing bowl", "glass bowl"]), ("bát", ["bowl"]),
    ("phới", ["whisk"]), ("ghế sofa", ["couch"]), ("sofa", ["couch"]), ("bồn rửa", _SINK), ("tủ bếp", ["kitchen cabinet"]), ("dùng bếp", ["stove", "gas stove", "induction cooker"]),
    ("tivi", ["television"]), ("dao", ["knife", "kitchen knife"]),
]


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").lower()


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUM[tok]


@dataclass
class Parsed:
    n_women: int = 0                      # cận dưới số nữ được nhắc
    n_men: int = 0                        # cận dưới số nam được nhắc
    clothes: list = field(default_factory=list)  # [{"gender": "man"|"woman"|None, "colors": [...], "pattern": [...]}]
    objects: list = field(default_factory=list)  # tên lớp COCO
    alone: bool = False

    def empty(self) -> bool:
        return not (self.n_women or self.n_men or self.clothes or self.objects or self.alone)

    def summary(self) -> str:
        parts = []
        if self.n_women or self.n_men:
            parts.append(f"≥{self.n_women} nữ, ≥{self.n_men} nam")
        for c in self.clothes:
            g = {"man": "nam", "woman": "nữ"}.get(c["gender"], "?")
            parts.append(f"{g} áo {'/'.join(c['colors'] + c['pattern'])}")
        if self.objects:
            parts.append("vật: " + ", ".join(self.objects))
        if self.alone:
            parts.append("một mình")
        return "; ".join(parts)


def main_event(text: str) -> str:
    """Bỏ phần tả SỰ KIỆN KHÁC ("Sau đó ...", "Trước đó, ...") — ràng buộc ở đó không nằm trong ảnh cần tìm."""
    keep = []
    for s in re.split(r"(?<=[.!?;])\s+", text):
        keep.append(_OTHER_EVENT.split(s)[0])
    return " ".join(k for k in keep if k.strip())


def _gender_before(text: str, pos: int, window: int = 60) -> str | None:
    """Giới tính của cụm áo: từ chỉ người GẦN NHẤT đứng trước (trong ~60 ký tự, cùng câu)."""
    left = re.split(r"[.!?;]", text[max(0, pos - window):pos])[-1]
    best, where = None, -1
    for g, pat in (("man", MAN_W), ("woman", WOMAN_W)):
        for m in re.finditer(rf"(?<!\w){pat}(?!\w)", left):
            if m.start() > where:
                best, where = g, m.start()
    return best


def _find_all(pairs, s):
    """Mọi cụm (từ điển pairs) có trong s, cụm dài ưu tiên; mỗi vị trí chỉ dùng 1 lần."""
    out, used = [], s
    for vi, cls in pairs:
        r = rf"(?<!\w){re.escape(vi)}(?!\w)"
        if re.search(r, used):
            out += [c for c in cls if c not in out]
            used = re.sub(r, " ", used)
    return out


def parse(text: str) -> Parsed:
    t = main_event(_nfc(text))
    p = Parsed()
    for m in re.finditer(rf"(?<!\w){_NUM_RE}\s+(?:người\s+)?(?:phụ nữ|nữ|cô gái)(?!\w)", t):
        p.n_women = max(p.n_women, _num(m.group(1)))
    for m in re.finditer(rf"(?<!\w){_NUM_RE}\s+(?:người\s+)?(?:đàn ông|nam|chàng trai)(?!\w)", t):
        p.n_men = max(p.n_men, _num(m.group(1)))
    if not p.n_women and re.search(r"(?<!\w)(?:người phụ nữ|cô gái)(?!\w)", t):
        p.n_women = 1
    if not p.n_men and re.search(r"(?<!\w)người đàn ông(?!\w)", t):
        p.n_men = 1

    # cụm áo: "(mặc|mặt) áo [loại] [màu] <màu…|hoạ tiết>", "sơ mi caro xanh trắng", "anh áo xanh", "đồ đen"
    for m in re.finditer(GARMENT, t):
        win = t[m.end():m.end() + 45]
        stop = _STOP.search(win)
        win = win[:stop.start()] if stop else win
        pattern = _find_all(PATTERN_VI, win)
        rest = win
        for vi, _ in PATTERN_VI:
            rest = re.sub(rf"(?<!\w){re.escape(vi)}(?!\w)", " ", rest)
        colors = _find_all(COLOR_VI, rest)
        if colors or pattern:
            p.clothes.append({"gender": _gender_before(t, m.start()), "colors": colors, "pattern": pattern})

    seen = set()
    for vi, cls in OBJ_VI:
        if cls not in seen and re.search(rf"(?<!\w){re.escape(vi)}(?!\w)", t):
            # "nhà bếp"/"bàn bếp"/"tủ bếp" không phải cái bếp; "ly" trong "xếp ly" vẫn là cái ly
            p.objects.append(cls)
            seen.add(cls)
    p.alone = bool(re.search(ALONE_RE, t))
    return p


def _calibrate(p: np.ndarray) -> np.ndarray:
    q = p / np.maximum(p.mean(0, keepdims=True), 1e-6)
    return (q / np.maximum(q.sum(1, keepdims=True), 1e-6)).astype(np.float32)


class RuleScorer:
    """Tính các đặc trưng theo luật cho mọi ảnh (mảng N) từ nhãn đã có trong index/people."""

    def __init__(self, n_images: int, people_rows: np.ndarray, attrs: dict, objects=None, person_conf=None,
                 conf: float = 0.3, obj_conf: float = 0.35, calibrate: bool = False):
        self.N = n_images
        keep = np.ones(len(people_rows), bool) if person_conf is None else (np.asarray(person_conf) >= conf)
        self.rows = np.asarray(people_rows)[keep]
        self.p_woman = np.asarray(attrs["p_woman"])[keep]
        self.p_color = np.asarray(attrs["p_color"])[keep]
        self.colors = [str(c) for c in attrs["colors"]]
        self.p_pattern = np.asarray(attrs["p_pattern"])[keep]
        if calibrate:  # chia cho tần suất trung bình của lớp rồi chuẩn hoá lại ("calibrate before use"):
            # câu mẫu zero-shot có lớp "hút" mọi người (checkered: >50% số người) -> bỏ thiên lệch đó
            self.p_color, self.p_pattern = _calibrate(self.p_color), _calibrate(self.p_pattern)
        self.patterns = [str(c) for c in attrs["patterns"]]
        self.n_people = np.bincount(self.rows, minlength=n_images).astype(np.float32)
        self.n_women = np.bincount(self.rows, weights=self.p_woman, minlength=n_images).astype(np.float32)
        self.n_men = self.n_people - self.n_women
        self.obj = {}
        if objects is not None:
            o = objects[objects.conf >= obj_conf]
            for name, g in o.groupby("name"):
                a = np.zeros(n_images, np.float32)
                a[g.row.to_numpy(dtype=int)] = 1.0
                self.obj[name] = a

    def _per_image_max(self, per_person: np.ndarray) -> np.ndarray:
        out = np.zeros(self.N, np.float32)
        np.maximum.at(out, self.rows, per_person.astype(np.float32))
        return out

    def features(self, p: Parsed) -> dict:
        """Các đặc trưng thô (chưa nhân trọng số). Câu không nhắc gì -> mảng 0 (không đổi thứ hạng)."""
        z = np.zeros(self.N, np.float32)
        f = {"gender": z, "cloth": z, "obj": z, "alone": z}
        if p.n_women or p.n_men:
            # phạt phần THIẾU (máy hay đếm thiếu nên không phạt phần thừa)
            f["gender"] = -(np.maximum(0, p.n_women - self.n_women) + np.maximum(0, p.n_men - self.n_men))
        if p.clothes:
            acc = np.zeros(self.N, np.float32)
            for c in p.clothes:
                s = np.ones(len(self.rows), np.float32)
                ci = [self.colors.index(x) for x in c["colors"] if x in self.colors]
                pi = [self.patterns.index(x) for x in c["pattern"] if x in self.patterns]
                if ci:
                    s *= self.p_color[:, ci].sum(1)
                if pi:
                    s *= self.p_pattern[:, pi].sum(1)
                if c["gender"] == "woman":
                    s *= self.p_woman
                elif c["gender"] == "man":
                    s *= 1.0 - self.p_woman
                acc += self._per_image_max(s)
            f["cloth"] = acc / len(p.clothes)
        objs = [o for o in p.objects if o in self.obj]
        if objs:
            # vật hiếm có trọng số cao hơn (IDF): 'chai' có ở hầu hết ảnh bếp nên gần như không phân biệt được gì
            idf = np.array([np.log(self.N / (1.0 + self.obj[o].sum())) for o in objs], np.float32)
            idf = np.maximum(idf, 0)
            if idf.sum() > 0:
                f["obj"] = sum(w * self.obj[o] for w, o in zip(idf, objs)) / idf.sum()
        if p.alone:
            f["alone"] = (self.n_people <= 1).astype(np.float32)
        return f


def open_object_groups(text: str, table=OBJ_VI_OPEN) -> list:
    """Các nhóm tên lớp YOLOE cho từng vật câu nhắc (chỉ trong sự kiện chính)."""
    used, out = main_event(_nfc(text)), []
    for vi, names in table:
        r = rf"(?<!\w){re.escape(vi)}(?!\w)"
        if re.search(r, used):
            if names:
                out.append(list(names))
            used = re.sub(r, " ", used)
    return out


class OpenObjectScorer:
    """Đặc trưng vật từ vựng mở: mỗi vật câu nhắc -> độ tin cậy cao nhất của YOLOE cho vật đó trong ảnh (mềm, 0..1),
    gộp các vật theo trọng số IDF (vật có ở gần hết ảnh thì gần như không tính)."""

    def __init__(self, n_images: int, objects, min_conf: float = 0.15, table=OBJ_VI_OPEN):
        self.N, self.table, self.conf = n_images, table, {}
        o = objects[objects.conf >= min_conf]
        for name, g in o.groupby("name"):
            a = np.zeros(n_images, np.float32)
            np.maximum.at(a, g.row.to_numpy(dtype=int), g.conf.to_numpy(dtype=np.float32))
            self.conf[name] = a

    def features(self, text: str) -> np.ndarray:
        feats, w = [], []
        for g in open_object_groups(text, self.table):
            g = [n for n in g if n in self.conf]
            if not g:
                continue
            a = np.max([self.conf[n] for n in g], axis=0)
            feats.append(a)
            w.append(max(0.0, float(np.log(self.N / (1.0 + (a > 0).sum())))))
        if not feats or sum(w) == 0:
            return np.zeros(self.N, np.float32)
        return (sum(wi * f for wi, f in zip(w, feats)) / sum(w)).astype(np.float32)


class RuleBoost:
    """Cộng điểm theo luật vào điểm tìm kiếm của app (config search.rule_weights, mặc định {} = tắt).

    Dùng nhãn đã gắn sẵn trong index/people: attrs_siglip2.npz (giới tính, màu/hoạ tiết áo từng người — bench/person_attrs.py),
    objects.csv (YOLO-COCO), yoloe_objects.csv (YOLOE từ vựng mở — bench/yoloe_tags.py). Thiếu file nào thì luật đó tắt.
    """

    def __init__(self, index_dir, n_images: int, yoloe_conf: float = 0.15):
        import pandas as pd
        from pathlib import Path

        d = Path(index_dir) / "people"
        pp = pd.read_csv(d / "people.csv")
        af = d / "attrs_siglip2.npz"
        self.has_attrs = af.exists()
        attrs = dict(np.load(af)) if self.has_attrs else {
            "p_woman": np.full(len(pp), 0.5), "p_color": np.ones((len(pp), 1)), "colors": np.array(["any"]),
            "p_pattern": np.ones((len(pp), 1)), "patterns": np.array(["any"])}
        objs = pd.read_csv(d / "objects.csv") if (d / "objects.csv").exists() else None
        self.rules = RuleScorer(n_images, pp.row.to_numpy(), attrs, objs, pp.conf.to_numpy())
        yf = d / "yoloe_objects.csv"
        self.open = OpenObjectScorer(n_images, pd.read_csv(yf), min_conf=yoloe_conf) if yf.exists() else None
        self.N = n_images

    def scores(self, vi: str, weights: dict) -> tuple[np.ndarray, str]:
        """-> (điểm cộng thêm cho mọi ảnh, ghi chú luật đã hiểu từ câu để hiện cho người dùng)."""
        p = parse(vi)
        f = self.rules.features(p)
        if not self.has_attrs:
            f["gender"] = f["cloth"] = np.zeros(self.N, np.float32)
        f["oobj"] = self.open.features(vi) if self.open is not None else np.zeros(self.N, np.float32)
        out = np.zeros(self.N, np.float32)
        for k, w in (weights or {}).items():
            if w and k in f:
                out += float(w) * f[k]
        groups = open_object_groups(vi) if self.open is not None and weights.get("oobj") else []
        note = p.summary()
        if groups:
            note = "; ".join(x for x in (note, "vật: " + ", ".join(g[0] for g in groups)) if x)
        return out, note
