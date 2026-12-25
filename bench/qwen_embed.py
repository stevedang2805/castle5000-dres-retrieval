"""Mã hoá ẢNH và CÂU bằng Qwen3-VL-Embedding-2B (thử thay / thêm vào DFN). Chạy trên Colab GPU (T4 trở lên).

    # 1) dựng chỉ mục ảnh (~5.000 ảnh, chạy tiếp được nếu Colab ngắt): index/emb/qwen3vl/part_*.npy
    python bench/qwen_embed.py --config config.colab.yaml --repo /content/Qwen3-VL-Embedding

Cách nạp mô hình:
  - Ưu tiên code CHÍNH THỨC của Qwen (git clone https://github.com/QwenLM/Qwen3-VL-Embedding -> --repo),
    lớp Qwen3VLEmbedder, nạp theo đường dẫn file (repo của Qwen cũng có thư mục tên `src` -> không import thẳng được).
  - Không có repo / nạp lỗi -> tự cài đặt lại theo mô tả trên thẻ mô hình: chat template với lời dặn hệ thống
    ("Represent the user's input." cho ảnh), lấy vector của token cuối, chuẩn hoá L2. Script in ra đang dùng cách nào.
Ảnh được thu nhỏ về cạnh dài --max-side (mặc định 960 px, ~500 token ảnh) trước khi đưa vào mô hình cho nhanh.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
KEY = "qwen3vl"
QUERY_INSTRUCTION = "Retrieve images or text relevant to the user's query."  # ví dụ trong README của Qwen
DOC_INSTRUCTION = "Represent the user's input."  # lời dặn mặc định của mô hình


def _pick_dtype(torch):
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16  # T4 (7.5) không có bf16 -> fp16


class QwenEmbedder:
    """encode_text(list[str]) / encode_images(list[PIL.Image]) -> np.ndarray (n, 2048) đã chuẩn hoá L2."""

    def __init__(self, repo: str | None = None, model_id: str = MODEL_ID, dtype: str = "auto"):
        import torch

        self.torch = torch
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}.get(dtype) or _pick_dtype(torch)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id
        self.impl = None
        if repo:
            try:
                self._load_official(Path(repo))
            except Exception as e:  # noqa: BLE001
                print(f"[qwen] không nạp được code chính thức ({type(e).__name__}: {e}) -> dùng bản tự cài đặt")
        if self.impl is None:
            self._load_own()
        print(f"[qwen] {model_id} | cách nạp: {self.impl} | dtype {self.dtype} | {self.device}")

    # --- cách 1: code chính thức
    def _load_official(self, repo: Path):
        f = repo / "src" / "models" / "qwen3_vl_embedding.py"
        if not f.exists():
            cand = list(repo.rglob("qwen3_vl_embedding.py"))
            if not cand:
                raise FileNotFoundError(f"không thấy qwen3_vl_embedding.py trong {repo}")
            f = cand[0]
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = mod.Qwen3VLEmbedder
        params = inspect.signature(cls.__init__).parameters
        kw = {}
        if "torch_dtype" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kw["torch_dtype"] = self.dtype
        self.model = cls(model_name_or_path=self.model_id, **kw)
        try:
            self.model.model.to(self.device)
        except Exception:  # noqa: BLE001
            pass
        self.impl = "chính thức (Qwen3VLEmbedder)"

    def _official(self, items):
        out = self.model.process(items)
        out = out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out, dtype=np.float32)
        return out

    # --- cách 2: tự cài đặt theo thẻ mô hình
    def _load_own(self):
        from transformers import AutoModel, AutoProcessor

        torch = self.torch
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "right"
        self.net = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype).to(self.device).eval()
        self.impl = "tự cài đặt (chat template + token cuối + L2)"
        self._torch = torch

    def _own(self, items):
        torch = self.torch
        texts, images = [], []
        for it in items:
            content = []
            if it.get("image") is not None:
                content.append({"type": "image"})
                images.append(it["image"])
            if it.get("text"):
                content.append({"type": "text", "text": it["text"]})
            conv = [{"role": "system", "content": [{"type": "text", "text": it.get("instruction") or DOC_INSTRUCTION}]},
                    {"role": "user", "content": content or [{"type": "text", "text": ""}]}]
            texts.append(self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True))
        enc = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            h = self.net(**enc).last_hidden_state
        last = enc["attention_mask"].sum(1) - 1
        v = h[torch.arange(h.shape[0], device=h.device), last].float()
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()

    # --- chung
    def _run(self, items):
        if self.impl.startswith("chính thức"):
            try:
                v = self._official(items)
            except Exception as e:  # noqa: BLE001
                print(f"\n[qwen] code chính thức lỗi khi chạy ({type(e).__name__}: {e}) -> chuyển sang bản tự cài đặt")
                del self.model
                self.torch.cuda.empty_cache()
                self._load_own()
                v = self._own(items)
        else:
            v = self._own(items)
        v = np.asarray(v, dtype=np.float32)
        if not np.isfinite(v).all():
            raise FloatingPointError("vector có NaN/inf — chạy lại với --dtype fp32")
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

    def encode_text(self, texts, batch: int = 16):
        out = [self._run([{"text": t, "instruction": QUERY_INSTRUCTION} for t in texts[i:i + batch]])
               for i in range(0, len(texts), batch)]
        return np.concatenate(out) if out else np.zeros((0, 2048), np.float32)

    def encode_images(self, images):
        return self._run([{"image": im, "instruction": DOC_INSTRUCTION} for im in images])


def load_image(path, max_side: int):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def main():
    from src.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo", default=None, help="thư mục git clone của QwenLM/Qwen3-VL-Embedding (tuỳ chọn)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--part-size", type=int, default=512, help="lưu mỗi bao nhiêu ảnh (chạy tiếp khi bị ngắt)")
    args = ap.parse_args()

    import pandas as pd

    cfg = load_config(args.config)
    index_dir = Path(cfg["index_dir"])
    meta = pd.read_csv(index_dir / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    out = index_dir / "emb" / KEY
    out.mkdir(parents=True, exist_ok=True)
    paths = [str(Path(cfg["data_root"]) / p) for p in meta.relpath]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"thiếu {len(missing)} ảnh (vd {missing[0]}) — kiểm tra data_root / đã giải nén đủ Batch1-3 chưa")

    emb = QwenEmbedder(args.repo, args.model, args.dtype)
    # kiểm tra nhanh: câu mô tả phải gần ảnh hơn câu vô nghĩa
    probe = emb.encode_images([load_image(paths[0], args.max_side)])
    t = emb.encode_text(["a photo of a room", "zzzz qqqq"])
    print(f"[qwen] chiều vector {probe.shape[1]}; cos(ảnh, 'a photo of a room') {float(probe[0] @ t[0]):.3f} "
          f"> cos(ảnh, chuỗi vô nghĩa) {float(probe[0] @ t[1]):.3f} ?")
    # phần đã lưu từ lần chạy trước phải cùng cách nạp + cùng cỡ ảnh, không thì làm lại từ đầu
    tag = out / "progress.json"
    now = {"impl": emb.impl, "max_side": args.max_side, "model": args.model, "part_size": args.part_size,
           "dtype": str(emb.dtype).replace("torch.", "")}
    if tag.exists() and json.loads(tag.read_text()) != now:
        print(f"[qwen] phần đã lưu được tạo khác cách ({tag.read_text()}) -> xoá, làm lại")
        for p in out.glob("part_*.npy"):
            p.unlink()
    tag.write_text(json.dumps(now, ensure_ascii=False))

    t0, done = time.time(), 0
    n_parts = (len(paths) + args.part_size - 1) // args.part_size
    for pi in range(n_parts):
        f = out / f"part_{pi:04d}.npy"
        lo, hi = pi * args.part_size, min(len(paths), (pi + 1) * args.part_size)
        if f.exists() and np.load(f, mmap_mode="r").shape[0] == hi - lo:
            continue
        vecs = []
        for i in range(lo, hi, args.batch_size):
            ims = [load_image(p, args.max_side) for p in paths[i:min(hi, i + args.batch_size)]]
            vecs.append(emb.encode_images(ims))
            done += len(ims)
            if done % 200 < len(ims) or i + len(ims) >= len(paths):
                rate = done / (time.time() - t0)
                left = (len(paths) - i - len(ims)) / rate / 60
                print(f"[qwen] {i + len(ims)}/{len(paths)} ảnh | {rate:.1f} ảnh/s | còn ~{left:.0f} phút", flush=True)
        np.save(f, np.concatenate(vecs).astype(np.float16))
    if emb.impl != now["impl"]:
        for p in out.glob("part_*.npy"):
            p.unlink()
        tag.unlink()
        sys.exit("[qwen] cách nạp mô hình đổi giữa chừng -> đã xoá các phần, chạy lại cell này")
    (out / "info.json").write_text(json.dumps({"arch": args.model, "pretrained": "hf", "max_side": args.max_side,
                                               "impl": emb.impl, "n": len(paths)}, ensure_ascii=False))
    print(f"[qwen] xong: {out} ({len(paths)} ảnh, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
