"""Đếm người + vật thể (YOLO, 80 lớp COCO) trên 1 ảnh, có khung làm bằng chứng.

Dữ liệu do build_people.py tạo: index/people/people.csv (người) + index/people/objects.csv (vật khác).
CHƯA chạy build_people.py (cell 4b) -> chế độ "live": chỉ chạy YOLO trên ảnh đang xem (+ khung lân cận) khi cần,
nên đếm / khung / hỏi từng người vẫn dùng được; riêng "ảnh đông nhất toàn bộ dữ liệu" và tab Người cần cell 4b.
Dùng cho câu QA kiểu "có bao nhiêu người / cốc / ghế trong cảnh …": tìm đúng ảnh trước, rồi đếm có bằng chứng.
Máy có thể sót vật bị che / nhầm vật nhỏ -> luôn nhìn lại ảnh có khung trước khi nộp.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

COLORS = [(255, 59, 48), (0, 122, 255), (52, 199, 89), (255, 149, 0), (175, 82, 222), (255, 204, 0),
          (90, 200, 250), (255, 45, 85)]


COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]
# Tham số phát hiện dùng chung cho build_people.py và chế độ live (để số đếm 2 nơi giống nhau)
# Đo 30/11 trên 22 ảnh đếm bằng mắt (cả 3 batch): conf 0.4 + bỏ người cao < 60px -> đếm đúng 73% (toàn đếm THIẾU,
# mất người ngồi sofa phòng khách); conf 0.3, không lọc chiều cao -> 91% (20/22), không ảnh nào đếm dư.
# Chia 4 ô: đếm dư nặng. Đo lại: python bench/count_bench.py
DET = {"model": "yolo11m.pt", "conf": 0.3, "obj_conf": 0.3, "min_height": 0, "imgsz": 960}


def detect(model, paths: list[str], conf: float = DET["conf"], obj_conf: float = DET["obj_conf"],
           min_height: int = DET["min_height"], imgsz: int = DET["imgsz"], batch: int = 32):
    """YOLO trên danh sách ảnh -> (người [(i, x1, y1, x2, y2, conf)], vật [(i, tên, conf, x1, y1, x2, y2)]),
    i = vị trí trong `paths`. Người: conf >= conf và cao >= min_height px; vật khác: conf >= obj_conf."""
    import torch

    dev = 0 if torch.cuda.is_available() else "cpu"
    people, objs = [], []
    for s in range(0, len(paths), batch):
        res = model.predict(paths[s:s + batch], conf=min(conf, obj_conf), imgsz=imgsz, device=dev, verbose=False)
        for j, r in enumerate(res):
            xyxy, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), c, k in zip(xyxy, cf, cl):
                if int(k) == 0:
                    if c >= conf and y2 - y1 >= min_height:
                        people.append((s + j, float(x1), float(y1), float(x2), float(y2), float(c)))
                elif c >= obj_conf:
                    objs.append((s + j, r.names[int(k)], float(c), float(x1), float(y1), float(x2), float(y2)))
    return people, objs


class ObjectIndex:
    def __init__(self, cfg: dict, engine):
        d = Path(cfg["index_dir"]) / "people"
        self.engine = engine
        self.det_cfg = {**DET, **(cfg.get("detect") or {})}
        self.live = not (d / "people.csv").exists()
        self._model = None
        self._done: set[int] = set()
        frames = []
        if (d / "people.csv").exists():
            p = pd.read_csv(d / "people.csv")
            frames.append(p.assign(name="person")[["row", "name", "conf", "x1", "y1", "x2", "y2"]])
        if (d / "objects.csv").exists():
            frames.append(pd.read_csv(d / "objects.csv")[["row", "name", "conf", "x1", "y1", "x2", "y2"]])
        self.has_objects = (d / "objects.csv").exists()
        self.det = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["row", "name", "conf", "x1", "y1", "x2", "y2"])
        self.by_row = {r: g for r, g in self.det.groupby("row")}
        self.out_dir = Path(cfg["index_dir"]) / "object_boxes"
        if self.live:
            self.has_objects = True
            print("[objects] chưa có index/people (cell 4b) -> chạy YOLO trực tiếp trên ảnh đang xem khi cần")

    def known(self, row: int) -> bool:
        """Đã có kết quả phát hiện cho ảnh này chưa (luôn đúng khi đã chạy build_people.py)."""
        return not self.live or row in self._done

    def ensure(self, rows) -> None:
        """Chế độ live: chạy YOLO cho các ảnh chưa phát hiện (1 lượt batch), thêm vào self.det."""
        if not self.live:
            return
        todo = [int(r) for r in dict.fromkeys(rows) if int(r) not in self._done]
        if not todo:
            return
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.det_cfg["model"])
        c = self.det_cfg
        ppl, objs = detect(self._model, [self.engine.path(r) for r in todo], c["conf"], c["obj_conf"],
                           c["min_height"], c["imgsz"])
        new = [pd.DataFrame([(todo[i], "person", cf, x1, y1, x2, y2) for i, x1, y1, x2, y2, cf in ppl],
                            columns=["row", "name", "conf", "x1", "y1", "x2", "y2"]),
               pd.DataFrame([(todo[i], n, cf, x1, y1, x2, y2) for i, n, cf, x1, y1, x2, y2 in objs],
                            columns=["row", "name", "conf", "x1", "y1", "x2", "y2"])]
        new = [f for f in new if len(f)]
        if new:
            self.det = pd.concat([self.det] + new, ignore_index=True)
            # người trước vật (giống thứ tự khi đọc từ index) -> số trên khung khớp với "hỏi từng người"
            self.det["_p"] = (self.det.name != "person").astype(int)
            self.det = self.det.sort_values(["_p"], kind="stable").drop(columns="_p").reset_index(drop=True)
            self.by_row = {r: g for r, g in self.det.groupby("row")}
        self._done.update(todo)

    def annotate(self, row: int, min_conf: float = 0.35, only: str = "") -> tuple[str, dict]:
        self.ensure([row])
        g = self.by_row.get(row)
        if g is None:
            g = self.det.iloc[0:0]
        g = g[g.conf >= min_conf]
        if only.strip():
            keep = {w.strip().lower() for w in only.split(",") if w.strip()}
            g = g[g.name.str.lower().isin(keep)]
        counts = g.name.value_counts().to_dict()
        names = sorted(counts, key=lambda n: -counts[n])
        color = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / f"{row}_{int(min_conf * 100)}_{abs(hash(only)) % 10**6}.jpg"
        with Image.open(self.engine.path(row)) as im:
            im = im.convert("RGB")
            d = ImageDraw.Draw(im)
            w = max(3, im.width // 320)
            try:
                font = ImageFont.load_default(size=max(14, im.width // 60))
            except TypeError:  # Pillow cũ
                font = ImageFont.load_default()
            for k, r in enumerate(g.itertuples(), 1):
                c = color[r.name]
                d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=c, width=w)
                label = f"{k}. {r.name} {r.conf:.2f}"
                x0, y0, x1, y1 = d.textbbox((r.x1, r.y1), label, font=font)
                d.rectangle([x0, y0, x1 + 6, y1 + 4], fill=c)
                d.text((r.x1 + 3, r.y1 + 2), label, fill=(255, 255, 255), font=font)
            im.save(out, quality=88)
        return str(out), counts
