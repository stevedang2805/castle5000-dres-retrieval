"""Chỉ mục Qwen3-VL-Embedding-2B (2 tỷ tham số, Apache-2.0, hỗ trợ tiếng Việt) cho 5.000 ảnh + vector câu của bộ đo.

Model nhúng dựa trên MLLM (Qwen3-VL) — khác CLIP/SigLIP ở chỗ phía chữ là cả 1 LLM: đọc được câu dài (không bị cắt ở
64/77 token), hiểu tiếng Việt trực tiếp (không cần dịch). Paper: Qwen3-VL-Embedding & Qwen3-VL-Reranker
(arXiv 2601.04720). Chạy bằng sentence-transformers >= 5.4.

    # ảnh (lưu theo phần, chạy lại sẽ làm tiếp phần còn thiếu); CPU ~vài giây/ảnh, GPU T4 ~0,1 s/ảnh
    python bench/build_qwen3vl.py images --data-root E:/HK5/IR/doan/data --max-side 640
    # câu của bộ đo (tiếng Việt + bản dịch trong text cache)
    python bench/build_qwen3vl.py texts --text-cache bench/colab_20261203_v2/text_cache_v2.npz
    # CPU: chỉ ảnh ứng viên top-K (tầng xếp hạng lại), đo bằng bench/rerank_qwen3vl.py eval
    python bench/build_qwen3vl.py cand --data-root E:/HK5/IR/doan/data --k 30
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
QUERY_PROMPT = "Retrieve images that match the user's description of a scene."


def load_model(device: str, dtype: str, path: str = MODEL, quant: str = ""):
    import torch
    from sentence_transformers import SentenceTransformer

    td = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    kw = {"torch_dtype": td}
    if quant == "4bit":  # bản 8B trên T4 16 GB: NF4 (~5,5 GB)
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    return SentenceTransformer(path, device=device, model_kwargs=kw)


def cmd_images(a):
    import pandas as pd
    from PIL import Image

    meta = pd.read_csv(Path(a.index_dir) / "meta.csv")
    out = Path(a.index_dir) / "emb" / a.key
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.device, a.dtype, a.model, a.quant)
    n = len(meta) if not a.limit else min(a.limit, len(meta))
    t0, done = time.time(), 0
    for start in range(0, n, a.part):
        f = out / f"part_{start // a.part:04d}.npy"
        if f.exists() and not a.limit:
            continue
        rows = meta.iloc[start:min(start + a.part, n)]
        ims = []
        for rel in rows.relpath:
            im = Image.open(Path(a.data_root) / rel).convert("RGB")
            im.thumbnail((a.max_side, a.max_side))
            ims.append(im)
        E = model.encode(ims, batch_size=a.batch, convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)
        done += len(ims)
        if a.limit:
            print(f"[qwen3vl] thử {len(ims)} ảnh: {(time.time() - t0) / len(ims):.2f} s/ảnh, dim {E.shape[1]}")
            return
        np.save(f, E.astype(np.float16))
        el = time.time() - t0
        print(f"[qwen3vl] {start + len(ims)}/{n} ảnh — {el / done:.2f} s/ảnh, còn ~{el / done * (n - start - len(ims)) / 60:.0f} phút",
              flush=True)
    (out / "info.json").write_text(json.dumps({"arch": a.model, "pretrained": "hf", "max_side": a.max_side,
                                               "n": int(n)}, ensure_ascii=False), encoding="utf-8")
    print(f"[qwen3vl] xong -> {out}")


def _bench_texts(a) -> list:
    from benchmark import _read_translations

    tr = _read_translations(Path(a.text_cache)) if a.text_cache else {}
    texts = []
    for p in a.bench:
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            q = json.loads(l)
            for t in (q["vi"], q.get("en", ""), tr.get(q["vi"], "")):
                if t and t not in texts:
                    texts.append(t)
    return texts


def _encode_texts(model, a) -> dict:
    """Vector câu (có câu lệnh truy vấn) cho mọi câu của bộ đo -> a.out (npz texts/vecs); có sẵn thì đọc lại."""
    if Path(a.out).exists():
        c = np.load(a.out, allow_pickle=True)
        return dict(zip([str(t) for t in c["texts"]], c["vecs"].astype(np.float32)))
    texts = _bench_texts(a)
    t0 = time.time()
    V = model.encode(texts, prompt=QUERY_PROMPT, batch_size=8, convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, texts=np.array(texts, dtype=object), vecs=V.astype(np.float32))
    print(f"[qwen3vl] {len(texts)} câu ({(time.time() - t0) / len(texts):.2f} s/câu) -> {a.out}", flush=True)
    return dict(zip(texts, V.astype(np.float32)))


def cmd_texts(a):
    _encode_texts(load_model(a.device, a.dtype, a.model, a.quant), a)


def cmd_cand(a):
    """Chỉ nhúng ảnh nằm trong top-K của cấu hình đang dùng (bench/upgrade_v2/rerank_candidates.json): model 2 tỷ
    tham số làm TẦNG XẾP HẠNG LẠI (cascade) — cách chạy được trên CPU, khỏi nhúng cả 5.000 ảnh. Ảnh được xử lý theo
    hạng tốt nhất của nó trong mọi câu, nên dừng giữa chừng vẫn đo được top-10/top-20. Ghi điểm theo đúng định dạng
    của bench/rerank_qwen3vl.py -> đo bằng `rerank_qwen3vl.py eval --scores … --k 10|20|30`."""
    from PIL import Image

    data = json.loads(Path(a.candidates).read_text(encoding="utf-8"))
    best, rel = {}, {}
    for q in data:
        for i, c in enumerate(q["cand"][:a.k]):
            best[c[1]] = min(best.get(c[1], 10 ** 9), i)
            rel[c[1]] = c[2]
    order = sorted(best, key=lambda s: (best[s], s))
    emb_f = Path(a.out_dir) / f"{a.key}_cand_emb.npz"
    have = {}
    if emb_f.exists():
        z = np.load(emb_f, allow_pickle=True)
        have = dict(zip([str(s) for s in z["stems"]], z["vecs"].astype(np.float32)))
    model = load_model(a.device, a.dtype, a.model, a.quant)
    tv = _encode_texts(model, a)
    score_f = Path(a.out_dir) / f"rerank_scores_{a.key}.json"

    def write_scores():
        out = {}
        for q in data:
            for lang, t in (("vi", q["vi"]), ("en", q["en"] or q["vi"])):
                if t in tv:
                    out[f"{q['id']}|{lang}"] = {c[1]: float(tv[t] @ have[c[1]]) for c in q["cand"][:a.k] if c[1] in have}
        score_f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    todo = [s for s in order if s not in have]
    print(f"[qwen3vl] {len(order)} ảnh ứng viên (top-{a.k} của {len(data)} câu), còn {len(todo)}", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), a.save_every):
        chunk = todo[i:i + a.save_every]
        ims = []
        for s in chunk:
            im = Image.open(Path(a.data_root) / rel[s]).convert("RGB")
            im.thumbnail((a.max_side, a.max_side))
            ims.append(im)
        E = model.encode(ims, batch_size=a.batch, convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)
        have.update(zip(chunk, E.astype(np.float32)))
        np.savez_compressed(emb_f, stems=np.array(list(have), dtype=object),
                            vecs=np.stack(list(have.values())).astype(np.float16))
        write_scores()
        n = i + len(chunk)
        depth = min(best[s] for s in todo[n:]) if n < len(todo) else a.k
        el = time.time() - t0
        print(f"[qwen3vl] {n}/{len(todo)} ảnh — {el / n:.2f} s/ảnh, còn ~{el / n * (len(todo) - n) / 60:.0f} phút; "
              f"đã đủ top-{depth} cho mọi câu", flush=True)
    write_scores()
    print(f"[qwen3vl] xong -> {score_f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("images", "texts", "cand"):
        s = sub.add_parser(name)
        s.add_argument("--device", default="cpu")
        s.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
        s.add_argument("--model", default=MODEL, help="tên trên HF hoặc thư mục đã tải sẵn")
        s.add_argument("--quant", default="", choices=("", "4bit"))
        s.add_argument("--threads", type=int, default=0, help="số luồng CPU (0 = số lõi - 2)")
    si = sub.choices["images"]
    si.add_argument("--index-dir", default="index")
    si.add_argument("--key", default="qwen3vl2b", help="thư mục con trong index/emb (vd qwen3vl2b_896, qwen3vl8b)")
    si.add_argument("--data-root", required=True)
    si.add_argument("--max-side", type=int, default=640, help="thu ảnh về cạnh dài này (640 -> ~220 token ảnh)")
    si.add_argument("--batch", type=int, default=4)
    si.add_argument("--part", type=int, default=250)
    si.add_argument("--limit", type=int, default=0, help="chỉ đo tốc độ trên N ảnh đầu, không lưu")
    for name in ("texts", "cand"):
        st = sub.choices[name]
        st.add_argument("--bench", nargs="+", default=["bench/kis_all.jsonl", "bench/kis_official.jsonl"])
        st.add_argument("--text-cache", default="bench/colab_20261203_v2/text_cache_v2.npz")
        st.add_argument("--out", default="bench/upgrade_v2/qwen3vl_text_cache.npz", help="file vector câu")
    sc = sub.choices["cand"]
    sc.add_argument("--candidates", default="bench/upgrade_v2/rerank_candidates.json")
    sc.add_argument("--k", type=int, default=30)
    sc.add_argument("--key", default="qwen3vl2b")
    sc.add_argument("--data-root", required=True)
    sc.add_argument("--max-side", type=int, default=640)
    sc.add_argument("--batch", type=int, default=4)
    sc.add_argument("--save-every", type=int, default=24)
    sc.add_argument("--out-dir", default="bench/upgrade_v2")
    a = ap.parse_args()
    if a.device == "cpu":
        import torch
        torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 8) - 2))
    {"images": cmd_images, "texts": cmd_texts, "cand": cmd_cand}[a.cmd](a)


if __name__ == "__main__":
    main()
