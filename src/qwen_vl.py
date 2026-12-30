"""Qwen3-VL-Embedding (mã hoá câu / ảnh) và Qwen3-VL-Reranker (xếp lại top-K) — hai phần TUỲ CHỌN của app, cần GPU.

- QwenEmbedder: dùng chung cho script dựng chỉ mục ảnh (bench/qwen_embed.py) và cho app, nên câu và ảnh luôn được mã hoá
  cùng một cách. Ưu tiên code CHÍNH THỨC của Qwen (--repo), không có thì tự cài đặt theo thẻ mô hình: lời dặn hệ thống,
  lấy vector của token cuối, chuẩn hoá L2.
- QwenTextEncoder: cùng giao diện encode_text() với src/encoders.OpenCLIPEncoder, bỏ nhánh ảnh sau khi nạp để đỡ tốn VRAM.
- QwenReranker: cross-encoder đọc cùng lúc câu + ảnh, 1 lượt chạy / ảnh, không sinh chữ. Nạp ở lần dùng đầu tiên.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import shutil
import threading
from pathlib import Path

import numpy as np

from . import gpu

EMBED_ID = "Qwen/Qwen3-VL-Embedding-2B"
RERANK_ID = "Qwen/Qwen3-VL-Reranker-2B"
QUERY_INSTRUCTION = "Retrieve images or text relevant to the user's query."  # ví dụ trong README của Qwen
SCENE_INSTRUCTION = "Retrieve images that match the user's description of a scene."
DOC_INSTRUCTION = "Represent the user's input."  # lời dặn mặc định của mô hình


def pick_dtype(torch):
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16  # T4 (7.5) không có bf16 -> fp16


def nf4(dtype, skip=("visual", "model.visual"), device=0) -> dict:
    """Tham số nạp bản 8B trên T4 16 GB: nén NF4 phần chữ (~5,5 GB), giữ nguyên các lớp trong `skip` (phần mắt chỉ ~1,2 GB)."""
    from transformers import BitsAndBytesConfig

    return {"device_map": {"": device}, "quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=list(skip))}


def reranker_path(model_id: str = RERANK_ID) -> str:
    """Tên / đường dẫn để nạp reranker. Repo Qwen3-VL-Reranker-8B trên Hugging Face khai báo lớp tính điểm ở `1_CausalScoreHead`
    nhưng thư mục thật tên `1_LogitScore` (xem ngày 30/12/2026), nên CrossEncoder(model_id) tải đủ 17 GB rồi mới báo TypeError.
    Gặp repo lệch như vậy: tải về rồi chép cấu hình sang đúng tên được khai báo. Repo bình thường: trả về nguyên tên."""
    if model_id == RERANK_ID:
        return model_id
    p = Path(model_id)
    if not p.is_dir():
        from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

        mods = json.loads(Path(hf_hub_download(model_id, "modules.json")).read_text(encoding="utf-8"))
        have = {f.split("/")[0] for f in list_repo_files(model_id) if "/" in f}
        if all(not m["path"] or m["path"] in have for m in mods):
            return model_id
        p = Path(snapshot_download(model_id, ignore_patterns=["scripts/*", "*.md"]))
    for m in json.loads((p / "modules.json").read_text(encoding="utf-8")):
        if m["path"] and not (p / m["path"]).exists():
            same = [d for d in p.glob(f"{m['idx']}_*") if (d / "config.json").exists()]
            if len(same) != 1:
                raise FileNotFoundError(f"{p}: modules.json cần thư mục {m['path']} nhưng không có")
            shutil.copytree(same[0], p / m["path"])
            print(f"[rerank] {model_id}: khai báo {m['path']} nhưng thư mục thật là {same[0].name} -> đã sửa")
    return str(p)


def load_reranker(model_id: str = RERANK_ID, dtype=None, quant: str = "", device: str = "cuda"):
    """CrossEncoder của Qwen3-VL-Reranker. quant="4bit" cho bản 8B: ngoài phần mắt còn giữ nguyên lm_head, vì điểm yes/no lấy ở đó."""
    import torch
    from sentence_transformers import CrossEncoder

    kw = {"torch_dtype": dtype or pick_dtype(torch)}
    if quant == "4bit":  # có device_map thì sentence-transformers không gọi .to(device) (bitsandbytes cấm)
        kw.update(nf4(kw["torch_dtype"], ("visual", "model.visual", "lm_head"), 0 if device.startswith("cuda") else device))
        return CrossEncoder(reranker_path(model_id), model_kwargs=kw)
    if device == "auto":  # chia model ra mọi GPU của máy, vd bản 8B không nén (~17 GB) trên 2 T4
        return CrossEncoder(reranker_path(model_id), model_kwargs={**kw, "device_map": "auto"})
    return CrossEncoder(reranker_path(model_id), device=device, model_kwargs=kw)


class QwenEmbedder:
    """encode_text(list[str]) / encode_images(list[PIL.Image]) -> np.ndarray (n, d) đã chuẩn hoá L2 (2B: d = 2048, 8B: 4096)."""

    def __init__(self, repo: str | None = None, model_id: str = EMBED_ID, dtype: str = "auto", quant: str = ""):
        import torch

        self.torch = torch
        self.quant = quant
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}.get(dtype) or pick_dtype(torch)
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

    def _quant_kw(self) -> dict:
        return nf4(self.dtype, device=0 if self.device == "cuda" else "cpu") if self.quant == "4bit" else {}

    # --- cách 1: code chính thức (repo của Qwen cũng có thư mục tên `src` -> nạp theo đường dẫn file)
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
        kw.update(self._quant_kw())
        self.model = cls(model_name_or_path=self.model_id, **kw)
        try:
            self.model.model.to(self.device)
        except Exception:  # noqa: BLE001
            pass
        self.impl = "chính thức (Qwen3VLEmbedder)"

    def _official(self, items):
        out = self.model.process(items)
        return out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out, dtype=np.float32)

    # --- cách 2: tự cài đặt theo thẻ mô hình
    def _load_own(self):
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "right"
        self.net = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype, **self._quant_kw()).eval()
        if not self.quant:
            self.net.to(self.device)
        self.impl = "tự cài đặt (chat template + token cuối + L2)"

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

    def encode_text(self, texts, batch: int = 16, instruction: str = QUERY_INSTRUCTION):
        out = [self._run([{"text": t, "instruction": instruction} for t in texts[i:i + batch]])
               for i in range(0, len(texts), batch)]
        return np.concatenate(out) if out else np.zeros((0, 2048), np.float32)

    def encode_images(self, images):
        return self._run([{"image": im, "instruction": DOC_INSTRUCTION} for im in images])


class QwenTextEncoder:
    """Nhánh câu của Qwen3-VL-Embedding cho SearchEngine. Báo lỗi ngay lúc khởi động nếu không có GPU, để engine bỏ qua
    model này và chạy bằng các model còn lại, thay vì đứng app giữa giờ thi. Thiếu VRAM thì nhường chỗ (src/gpu.py)."""

    def __init__(self, model_id: str = EMBED_ID, quant: str = "", allow_cpu: bool = False, vram_gb: float = 4.0):
        import torch

        if not torch.cuda.is_available() and not allow_cpu:
            raise RuntimeError("cần GPU")
        self.name, self.quant, self.vram_gb = model_id, quant, float(vram_gb)
        self.busy = threading.Lock()
        self.emb = None
        self.load()

    def load(self):
        with gpu.LOCK:
            if self.emb is None:
                gpu.make_room(self, self.vram_gb)
                emb = QwenEmbedder(None, self.name, "auto", self.quant)
                net = getattr(emb.net, "model", emb.net)
                if getattr(net, "visual", None) is not None:  # câu chữ không đi qua nhánh ảnh
                    net.visual = None
                    gpu._empty()
                self.emb = emb
                gpu.loaded(self)
            return self.emb

    def unload(self):
        self.emb = None

    def encode_text(self, texts: list[str]) -> np.ndarray:
        while True:
            emb = self.emb or self.load()
            with self.busy:
                if self.emb is emb:  # None = vừa phải nhường GPU cho model khác giữa 2 dòng trên -> nạp lại
                    return emb.encode_text(list(texts))


def blend(old, new, beta: float, logit: bool = False) -> np.ndarray:
    """Điểm mới trong nhóm được xếp lại = (1-β)·z(điểm tìm kiếm) + β·z(điểm reranker).
    logit=True: đổi điểm 0..1 của reranker về logit trước. Nén 4-bit kéo mọi logit xuống gần như cùng một lượng (đo trên bản 2B:
    −1,42 đến −1,52); z của logit không đổi khi cộng hằng số, còn z của xác suất thì đổi và làm tụt kết quả (docs/nang_cap_dot4.md)."""
    if logit:
        p = np.clip(np.asarray(new, np.float64), 1e-6, 1 - 1e-6)
        new = np.log(p / (1 - p))

    def z(x):
        x = np.asarray(x, np.float64)
        return (x - x.mean()) / (x.std() + 1e-6)

    return (1 - beta) * z(old) + beta * z(new)


def reorder(rows: list, scores: list, p: list, beta: float, logit: bool = False):
    """Xếp lại len(p) dòng đầu theo điểm trộn, phần sau giữ nguyên -> (rows, điểm tìm kiếm, điểm reranker) theo thứ tự mới.
    Giữ điểm tìm kiếm GỐC đi kèm từng ảnh: xếp lại lần nữa vẫn ra đúng danh sách đó, không cộng dồn điểm reranker."""
    n = len(p)
    order = [int(i) for i in np.argsort(-blend(scores[:n], p, beta, logit), kind="stable")]
    return [rows[i] for i in order] + rows[n:], [scores[i] for i in order] + scores[n:], [p[i] for i in order]


class QwenReranker:
    """Chấm độ khớp từng cặp (câu, ảnh) trong 0..1. cfg = mục `rerank` của config.yaml."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.name = cfg.get("model") or RERANK_ID
        self.top_k = int(cfg.get("top_k", 20))
        self.beta = float(cfg.get("beta", 0.6))
        self.max_side = int(cfg.get("max_side", 896))
        self.batch = int(cfg.get("batch", 4))
        self.quant = cfg.get("quant") or ""  # "4bit" khi dùng bản 8B trên T4
        self.logit = bool(cfg.get("logit", self.quant))  # trộn theo logit: mặc định chỉ bật cho bản nén (xem blend)
        self.vram_gb = float(cfg.get("vram_gb") or (9.0 if self.quant else 5.0))
        self.model = None
        self.busy = threading.RLock()
        self.cache: dict[tuple, float] = {}  # (câu, ảnh) -> điểm: bấm lại hoặc 👍 rồi tìm lại cùng câu thì không chấm lại

    def load(self):
        with gpu.LOCK:
            if self.model is not None:
                return
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("reranker cần GPU")
            gpu.make_room(self, self.vram_gb)
            self.model = load_reranker(self.name, quant=self.quant)
            gpu.loaded(self)
            print(f"[rerank] đã tải {self.name}")

    def unload(self):
        self.model = None

    def score(self, text: str, image_paths: list[str]) -> list[float]:
        text = (text or "").strip()
        if not text:
            raise ValueError("Chưa có câu truy vấn")
        todo = [p for p in dict.fromkeys(image_paths) if (text, p) not in self.cache]
        new = dict(zip(todo, self._score(text, todo))) if todo else {}
        out = [new[p] if p in new else self.cache[(text, p)] for p in image_paths]
        if len(self.cache) > 5000:
            self.cache.clear()
        self.cache.update({(text, p): s for p, s in new.items()})
        return out

    def _score(self, text: str, image_paths: list[str]) -> list[float]:
        import torch
        from PIL import Image

        with gpu.LOCK, self.busy:
            self.load()
            ims = []
            for p in image_paths:
                im = Image.open(p).convert("RGB")
                im.thumbnail((self.max_side, self.max_side))
                ims.append(im)
            s = self.model.predict([(text, im) for im in ims], prompt=SCENE_INSTRUCTION, batch_size=self.batch,
                                   activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        s = np.asarray(s, np.float64).reshape(-1)
        if not np.isfinite(s).all():
            raise FloatingPointError("reranker trả về NaN")
        return [float(x) for x in s]
