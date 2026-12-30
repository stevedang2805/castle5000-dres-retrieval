"""Bộ mã hoá ảnh/văn bản dùng open_clip (hỗ trợ CLIP, DFN, SigLIP, SigLIP2...)."""
from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F


def pick_device(pref: str = "auto") -> str:
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class OpenCLIPEncoder:
    def __init__(self, arch: str, pretrained: str, device: str = "auto", text_only: bool = False):
        import open_clip

        self.device = pick_device(device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(arch)
        from .gpu import trim_ram

        trim_ram()  # checkpoint fp32 (~4 GB với ViT-H / so400m) đã lên GPU -> trả RAM ngay
        self.text_only = text_only
        if text_only:
            # khi truy vấn chỉ cần nhánh văn bản (embedding ảnh đã có trong index)
            # -> bỏ nhánh ảnh để tiết kiệm ~40-60% RAM/VRAM, chừa chỗ cho VLM
            self.model.visual = None
            trim_ram()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def _autocast(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def encode_image_tensor(self, x: torch.Tensor) -> np.ndarray:
        if self.text_only:
            raise RuntimeError("Encoder được tạo ở chế độ text_only")
        with self._autocast():
            f = self.model.encode_image(x.to(self.device))
        return F.normalize(f.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_images(self, pil_images) -> np.ndarray:
        x = torch.stack([self.preprocess(im.convert("RGB")) for im in pil_images])
        return self.encode_image_tensor(x)

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)  # tokenizer tự cắt theo context length
        with self._autocast():
            f = self.model.encode_text(tok)
        return F.normalize(f.float(), dim=-1).cpu().numpy()
