"""Trợ lý VLM gợi ý đáp án cho task QA (người vẫn là người quyết định nộp gì).

Mặc định Qwen2.5-VL-3B-Instruct (~7.5 GB VRAM ở fp16, vừa T4 cùng 2 text encoder).
Có thể đổi sang Qwen/Qwen2.5-VL-7B-Instruct hoặc Qwen/Qwen3-VL-4B-Instruct nếu GPU lớn (L4/A100).
Model chỉ được tải ở lần hỏi đầu tiên.
"""
from __future__ import annotations

import re
import threading

from PIL import Image

PROMPT_VI = ("Trả lời câu hỏi dựa trên (các) ảnh camera trong bếp. Chỉ ghi đáp án ngắn nhất có thể "
             "(một con số, một màu, hoặc vài từ), không giải thích.\nCâu hỏi: {q}")
PROMPT_EN = ("Answer the question using the kitchen camera image(s). Reply with the shortest possible answer "
             "(a number, a colour, or a few words), no explanation.\nQuestion: {q}")


def _is_vietnamese(s: str) -> bool:
    return bool(re.search(r"[ăâđêôơưàáạảãèéẹẻẽìíịỉĩòóọỏõùúụủũỳýỵỷỹ]", s.lower()))


class VLMAssistant:
    def __init__(self, cfg: dict):
        self.name = cfg.get("model", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.max_pixels = int(cfg.get("max_pixels", 1024 * 28 * 28))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 48))
        self.model = self.processor = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # transformers cũ
            from transformers import AutoModelForVision2Seq as AutoVLM
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            kw = {"device_map": "cuda"}
        else:
            dtype, kw = torch.float32, {}
        self.processor = AutoProcessor.from_pretrained(self.name, max_pixels=self.max_pixels)
        self.model = AutoVLM.from_pretrained(self.name, torch_dtype=dtype, **kw).eval()
        print(f"[vlm] đã tải {self.name} ({dtype})")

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
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
            prompt = (PROMPT_VI if _is_vietnamese(question) else PROMPT_EN).format(q=question)
            content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            ans = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0]
        return ans.strip().strip(".").strip()
