"""Trợ lý VLM gợi ý đáp án cho task QA (người vẫn là người quyết định nộp gì).

Mặc định Qwen2.5-VL-3B-Instruct (~7.5 GB VRAM ở fp16, vừa T4 cùng 2 text encoder).
Có thể đổi sang Qwen/Qwen2.5-VL-7B-Instruct hoặc Qwen/Qwen3-VL-4B-Instruct nếu GPU lớn (L4/A100).
Model chỉ được tải ở lần hỏi đầu tiên.
"""
from __future__ import annotations

import re
import threading

from PIL import Image

from . import gpu

PROMPT_VI = ("Trả lời câu hỏi dựa trên (các) ảnh camera trong bếp. Chỉ ghi đáp án ngắn nhất có thể "
             "(một con số, một màu, hoặc vài từ), không giải thích.\nCâu hỏi: {q}")
PROMPT_PERSON_VI = ("Ảnh là vùng cắt từ camera bếp. Chỉ xét người được khoanh khung ĐỎ.\n"
                    "Câu hỏi: {q}\nTrả lời ngắn nhất cho riêng người này (vd: cốc, điện thoại, không cầm gì), "
                    "không giải thích.")
PROMPT_PERSON_EN = ("The image is a crop from a kitchen camera. Only consider the person inside the RED box."
                    "\nQuestion: {q}\nGive the shortest answer for this person only (e.g. mug, phone, "
                    "nothing), no explanation.")
PROMPT_EN = ("Answer the question using the kitchen camera image(s). Reply with the shortest possible answer "
             "(a number, a colour, or a few words), no explanation.\nQuestion: {q}")


def person_crop(im: Image.Image, box, pad_x: float = 0.25, pad_y: float = 0.12, min_side: int = 336,
                mark: bool = True) -> Image.Image:
    """Cắt rộng quanh khung người (tay cầm đồ hay thò ra ngoài khung YOLO) rồi phóng to cho VLM nhìn rõ đồ vật nhỏ."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 - pad_x * w), min(im.width, x2 + pad_x * w)
    y1, y2 = max(0, y1 - pad_y * h), min(im.height, y2 + pad_y * h)
    ox, oy = int(x1), int(y1)
    c = im.crop((ox, oy, int(x2), int(y2)))
    s = max(1.0, min_side / max(1, min(c.size)))
    if s > 1:
        c = c.resize((int(c.width * s), int(c.height * s)), Image.BICUBIC)
    if mark:  # khoanh đỏ đúng người được hỏi (ảnh cắt rộng có thể dính người bên cạnh)
        from PIL import ImageDraw

        bx = [(float(box[0]) - ox) * s, (float(box[1]) - oy) * s, (float(box[2]) - ox) * s, (float(box[3]) - oy) * s]
        ImageDraw.Draw(c).rectangle(bx, outline=(255, 0, 0), width=max(2, int(c.width / 150)))
    return c


def _is_vietnamese(s: str) -> bool:
    import unicodedata

    s = unicodedata.normalize("NFC", s or "")
    return bool(re.search(r"[ăâđêôơưàáạảãèéẹẻẽìíịỉĩòóọỏõùúụủũỳýỵỷỹ]", s.lower()))


class VLMAssistant:
    def __init__(self, cfg: dict):
        self.name = cfg.get("model", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.max_pixels = int(cfg.get("max_pixels", 1024 * 28 * 28))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 48))
        self.quant = cfg.get("quant") or ""  # "4bit": nén NF4 phần chữ, để bản 8-9B vừa T4
        self.dtype = cfg.get("dtype") or "auto"  # auto | fp16 | bf16
        self.vram_gb = float(cfg.get("vram_gb") or 8.5)  # bản 3B ở fp16: ~7,5 GB + phần chạy
        self.model = self.processor = None
        self.lock = gpu.LOCK  # chung với reranker: T4 không chứa nổi cả hai, model nào cần thì model kia nhường (src/gpu.py)
        self.busy = threading.RLock()

    def unload(self):
        self.model = self.processor = None

    def load(self):
        if self.model is not None:
            return
        gpu.make_room(self, self.vram_gb)
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # transformers cũ
            from transformers import AutoModelForVision2Seq as AutoVLM
        from .qwen_vl import nf4, pick_dtype

        # không hỏi torch.cuda.is_bf16_supported(): trên T4 hàm đó trả True vì PyTorch giả lập được bf16, nhưng chạy rất chậm
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.dtype) or pick_dtype(torch)
        kw = {"device_map": "cuda"} if torch.cuda.is_available() else {}
        if self.quant == "4bit":
            kw = nf4(dtype, ("visual", "model.visual", "lm_head"))
        self.processor = AutoProcessor.from_pretrained(self.name, max_pixels=self.max_pixels)
        self.model = AutoVLM.from_pretrained(self.name, torch_dtype=dtype, **kw).eval()
        gpu.loaded(self)
        print(f"[vlm] đã tải {self.name} ({dtype}{', nén 4-bit' if self.quant else ''})")

    def _prompt(self, messages) -> str:
        # Qwen3.5 trở đi có chế độ suy nghĩ dài trước khi trả lời: tắt, vì chỉ cần đáp án ngắn. Model không có chế độ này bỏ qua tham số
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _yes_no_ids(self):
        tok = self.processor.tokenizer
        ids = {}
        for w in ("Yes", "No"):
            ids[w] = tok(w, add_special_tokens=False).input_ids[0]
        return ids["Yes"], ids["No"]

    def verify(self, description: str, image_paths: list[str], side: int = 640) -> list[float]:
        """Xác suất 'Yes' cho câu hỏi 'ảnh này có khớp mô tả không?' — 1 lượt forward/ảnh, không sinh chữ.
        Ảnh được thu nhỏ (cạnh dài <= side) để nhanh: ~300 token ảnh/ảnh."""
        import torch

        description = (description or "").strip()
        if not description:
            raise ValueError("Chưa có mô tả")
        out = []
        with self.lock:
            self.load()
            y_id, n_id = self._yes_no_ids()
            if _is_vietnamese(description):
                prompt = (f"Ảnh này có khớp với MỌI chi tiết của mô tả sau không?\nMô tả: {description}\n"
                          f"Chỉ trả lời Yes hoặc No.")
            else:
                prompt = (f"Does this image match EVERY detail of this description?\nDescription: {description}\n"
                          f"Answer only Yes or No.")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = self._prompt(messages)
            for p in image_paths:
                im = Image.open(p).convert("RGB")
                im.thumbnail((side, side))
                inputs = self.processor(text=[text], images=[im], return_tensors="pt").to(self.model.device)
                with torch.no_grad():
                    logits = self.model(**inputs).logits[0, -1].float()
                pair = torch.stack([logits[y_id], logits[n_id]]).softmax(0)
                out.append(float(pair[0]))
        return out

    def ask(self, question: str, image_paths: list[str]) -> str:
        import torch

        question = (question or "").strip()
        if not question:
            raise ValueError("Chưa có câu hỏi")
        if not image_paths:
            raise ValueError("Chưa chọn ảnh")
        with self.lock:
            self.load()
            imgs = [Image.open(p).convert("RGB") for p in image_paths]
            # nhiều ảnh -> chia đều ngân sách điểm ảnh (5 ảnh x max_pixels làm tràn 15 GB của T4)
            per = max(200_000, self.max_pixels // len(imgs))
            for im in imgs:
                if im.width * im.height > per:
                    s = (per / (im.width * im.height)) ** 0.5
                    im.thumbnail((int(im.width * s), int(im.height * s)))
            prompt = (PROMPT_VI if _is_vietnamese(question) else PROMPT_EN).format(q=question)
            content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
            messages = [{"role": "user", "content": content}]
            text = self._prompt(messages)
            inputs = self.processor(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
            try:
                with torch.no_grad():
                    out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise RuntimeError("GPU hết bộ nhớ — hỏi với ít khung hơn (1 ảnh / 3 khung)") from None
            ans = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0]
        return ans.strip().strip(".").strip()

    def ask_people(self, question: str, image_path: str, boxes: list, max_side: int = 640) -> list[str]:
        """Hỏi riêng từng người: mỗi khung người -> 1 ảnh cắt -> 1 câu trả lời ngắn (đúng thứ tự boxes)."""
        import torch

        question = (question or "").strip()
        if not question:
            raise ValueError("Chưa có câu hỏi")
        out = []
        with self.lock:
            self.load()
            tpl = PROMPT_PERSON_VI if _is_vietnamese(question) else PROMPT_PERSON_EN
            messages = [{"role": "user", "content": [{"type": "image"},
                                                     {"type": "text", "text": tpl.format(q=question)}]}]
            text = self._prompt(messages)
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                for b in boxes:
                    c = person_crop(im, b)
                    c.thumbnail((max_side, max_side))
                    inputs = self.processor(text=[text], images=[c], return_tensors="pt").to(self.model.device)
                    with torch.no_grad():
                        o = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
                    a = self.processor.batch_decode(o[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                    out.append(a.strip().strip(".").strip())
        return out


def nen_san(model: str, ra: str) -> str:
    """Nén 4-bit một lần rồi lưu ra đĩa. App bỏ model khỏi GPU mỗi khi reranker cần chỗ; nạp lại từ bản đã nén (~6 GB) nhanh hơn
    nhiều so với đọc lại bản gốc (~19 GB) rồi nén lại. Đã có sẵn thì không làm gì."""
    import shutil
    from pathlib import Path

    d = Path(ra)
    if (d / "xong.txt").exists():
        print(f"[vlm] đã có bản nén sẵn ở {d}")
        return str(d)
    v = VLMAssistant({"model": model, "quant": "4bit"})
    v.load()
    tam = d.with_name(d.name + "_tam")  # ghi vào thư mục tạm trước: bị ngắt giữa chừng thì không để lại bản dở mang tên thật
    shutil.rmtree(tam, ignore_errors=True)
    v.model.save_pretrained(tam)
    v.processor.save_pretrained(tam)
    (tam / "xong.txt").write_text(model, encoding="utf-8")
    shutil.rmtree(d, ignore_errors=True)
    tam.rename(d)
    print(f"[vlm] đã lưu bản nén 4-bit của {model} vào {d} ({sum(f.stat().st_size for f in d.iterdir()) / 1e9:.1f} GB)")
    return str(d)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Nén 4-bit sẵn model hỏi đáp (cell 3c)")
    ap.add_argument("--nen", required=True, help="tên model trên Hugging Face")
    ap.add_argument("--ra", required=True, help="thư mục lưu bản nén")
    a = ap.parse_args()
    nen_san(a.nen, a.ra)
