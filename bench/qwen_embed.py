"""Mã hoá ẢNH và CÂU bằng Qwen3-VL-Embedding-2B (thử thay / thêm vào DFN). Chạy trên Colab GPU (T4 trở lên).

    # 1) dựng chỉ mục ảnh (~5.000 ảnh, chạy tiếp được nếu Colab ngắt): index/emb/qwen3vl/part_*.npy
    python bench/qwen_embed.py --config config.colab.yaml --repo /content/Qwen3-VL-Embedding

Phần nạp mô hình + mã hoá nằm ở src/qwen_vl.py (app dùng chung).
Ảnh được thu nhỏ về cạnh dài --max-side (mặc định 960 px, ~500 token ảnh) trước khi đưa vào mô hình cho nhanh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.qwen_vl import DOC_INSTRUCTION, EMBED_ID as MODEL_ID, QUERY_INSTRUCTION, QwenEmbedder, SCENE_INSTRUCTION  # noqa: E402

KEY = "qwen3vl"


def load_image(path, max_side: int):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def encode_text_file(emb, src: str, key: str, out: str):
    """Mã hoá mọi câu trong src (.json: danh sách câu; .npz: file text cache của bộ đo) -> out (.npz, cùng định dạng
    text cache): khoá `<key>` = câu lệnh gốc của Qwen, `<key>_scene` = câu lệnh nói rõ là tìm ảnh theo mô tả cảnh."""
    if src.endswith(".npz"):
        texts = [str(t) for t in np.load(src)[f"{KEY}__texts"]]
    else:
        texts = json.loads(Path(src).read_text(encoding="utf-8"))
    try:
        same = np.load(out)[f"{key}_scene__texts"].tolist() == texts and f"{key}__vecs" in np.load(out).files
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):  # chưa có, hoặc ghi dở khi bị ngắt
        same = False
    if same:
        print(f"[qwen] đã có vector của đúng {len(texts)} câu này: {out}", flush=True)
        return
    arr = {}
    for k, ins in ((key, QUERY_INSTRUCTION), (f"{key}_scene", SCENE_INSTRUCTION)):
        arr[f"{k}__texts"] = np.array(texts, dtype=str)
        arr[f"{k}__vecs"] = emb.encode_text(texts, instruction=ins).astype(np.float32)
    np.savez_compressed(out, **arr)
    print(f"[qwen] {len(texts)} câu x {len(arr) // 2} câu lệnh -> {out}", flush=True)


def encode_doc_file(emb, src: str, out: str):
    """Mã hoá VĂN BẢN tài liệu (mô tả ảnh do VLM viết): src = .json {mã ảnh: mô tả} -> out .npz gồm ids, vecs."""
    docs = json.loads(Path(src).read_text(encoding="utf-8"))
    v = emb.encode_text(list(docs.values()), instruction=DOC_INSTRUCTION)
    np.savez_compressed(out, ids=np.array(list(docs), dtype=str), vecs=v.astype(np.float16))
    print(f"[qwen] {len(docs)} mô tả -> {out}", flush=True)


def main():
    from src.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo", default=None, help="thư mục git clone của QwenLM/Qwen3-VL-Embedding (tuỳ chọn)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--quant", default="", choices=["", "4bit"], help="4bit: nạp bản 8B trên GPU 16 GB")
    ap.add_argument("--key", default=KEY, help="thư mục con trong index/emb (vd qwen3vl8b)")
    ap.add_argument("--texts", default=None, help="mã hoá thêm các câu trong file này (.json hoặc text cache .npz)")
    ap.add_argument("--text-out", default=None, help="file .npz ghi vector câu (đi với --texts)")
    ap.add_argument("--docs", default=None, help=".json {mã ảnh: mô tả} cần mã hoá như tài liệu (đi với --doc-out)")
    ap.add_argument("--doc-out", default=None)
    ap.add_argument("--only-texts", action="store_true", help="chỉ mã hoá câu / mô tả, không nhúng ảnh")
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--part-size", type=int, default=512, help="lưu mỗi bao nhiêu ảnh (chạy tiếp khi bị ngắt)")
    ap.add_argument("--parts", default="", help="chỉ làm các phần này, vd 4-9 (chia việc cho nhiều máy)")
    ap.add_argument("--ref", default="", help=".npy vector của vài ảnh ĐẦU TIÊN do máy khác tạo: lệch nhiều thì dừng (không gộp được)")
    args = ap.parse_args()

    import pandas as pd

    cfg = load_config(args.config)
    index_dir = Path(cfg["index_dir"])
    meta = pd.read_csv(index_dir / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    out = index_dir / "emb" / args.key
    paths = [str(Path(cfg["data_root"]) / p) for p in meta.relpath]
    if args.only_texts:  # chỉ cần câu -> không đòi có ảnh, không đụng thư mục index
        if not (args.texts and args.text_out) and not (args.docs and args.doc_out):
            sys.exit("--only-texts cần đi với --texts/--text-out hoặc --docs/--doc-out")
        emb = QwenEmbedder(args.repo, args.model, args.dtype, args.quant)
        if args.texts:
            encode_text_file(emb, args.texts, args.key, args.text_out)
        if args.docs:
            encode_doc_file(emb, args.docs, args.doc_out)
        return
    out.mkdir(parents=True, exist_ok=True)
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"thiếu {len(missing)} ảnh (vd {missing[0]}) — kiểm tra data_root / đã giải nén đủ Batch1-3 chưa")

    emb = QwenEmbedder(args.repo, args.model, args.dtype, args.quant)
    # kiểm tra nhanh: câu mô tả phải gần ảnh hơn câu vô nghĩa
    probe = emb.encode_images([load_image(paths[0], args.max_side)])
    t = emb.encode_text(["a photo of a room", "zzzz qqqq"])
    print(f"[qwen] chiều vector {probe.shape[1]}; cos(ảnh, 'a photo of a room') {float(probe[0] @ t[0]):.3f} "
          f"> cos(ảnh, chuỗi vô nghĩa) {float(probe[0] @ t[1]):.3f} ?")
    if args.ref:
        ref = np.load(args.ref).astype(np.float32)
        v = emb.encode_images([load_image(p, args.max_side) for p in paths[:len(ref)]])
        cos = (v * ref).sum(1) / np.linalg.norm(ref, axis=1)
        print(f"[qwen] so với máy khác trên {len(ref)} ảnh mẫu: cos nhỏ nhất {cos.min():.4f}", flush=True)
        if cos.min() < 0.97:
            sys.exit("[qwen] vector lệch so với phần đã có -> không gộp được, dừng để kiểm tra")
    if args.texts:
        encode_text_file(emb, args.texts, args.key, args.text_out)
    # phần đã lưu từ lần chạy trước phải cùng cách nạp + cùng cỡ ảnh, không thì làm lại từ đầu
    tag = out / "progress.json"
    now = {"impl": emb.impl, "max_side": args.max_side, "model": args.model, "part_size": args.part_size,
           "dtype": str(emb.dtype).replace("torch.", ""), **({"quant": args.quant} if args.quant else {})}
    if tag.exists() and json.loads(tag.read_text(encoding="utf-8")) != now:
        print(f"[qwen] phần đã lưu được tạo khác cách ({tag.read_text(encoding='utf-8')}) -> xoá, làm lại")
        for p in out.glob("part_*.npy"):
            p.unlink()
    tag.write_text(json.dumps(now, ensure_ascii=False), encoding="utf-8")

    t0, done = time.time(), 0
    n_parts = (len(paths) + args.part_size - 1) // args.part_size
    span = {pi: (pi * args.part_size, min(len(paths), (pi + 1) * args.part_size)) for pi in range(n_parts)}

    def ready(pi):
        try:
            return np.load(out / f"part_{pi:04d}.npy", mmap_mode="r").shape[0] == span[pi][1] - span[pi][0]
        except (OSError, ValueError, EOFError):  # chưa có, hoặc ghi dở khi bị ngắt
            return False

    first, _, last = args.parts.partition("-")
    todo = range(int(first), min(n_parts, int(last or first) + 1)) if args.parts else range(n_parts)
    todo = [pi for pi in todo if not ready(pi)]
    total = sum(span[pi][1] - span[pi][0] for pi in todo)
    print(f"[qwen] cần mã hoá {total} ảnh ({len(todo)} phần)", flush=True)
    for pi in todo:
        f, (lo, hi) = out / f"part_{pi:04d}.npy", span[pi]
        vecs = []
        for i in range(lo, hi, args.batch_size):
            ims = [load_image(p, args.max_side) for p in paths[i:min(hi, i + args.batch_size)]]
            vecs.append(emb.encode_images(ims))
            done += len(ims)
            if done % 200 < len(ims) or done >= total:
                rate = done / (time.time() - t0)
                print(f"[qwen] {done}/{total} ảnh | {rate:.1f} ảnh/s | còn ~{(total - done) / rate / 60:.0f} phút", flush=True)
        np.save(f, np.concatenate(vecs).astype(np.float16))
    if emb.impl != now["impl"]:
        for p in out.glob("part_*.npy"):
            p.unlink()
        tag.unlink()
        sys.exit("[qwen] cách nạp mô hình đổi giữa chừng -> đã xoá các phần, chạy lại cell này")
    if not all(ready(pi) for pi in range(n_parts)):
        print(f"[qwen] xong {len(todo)} phần được giao ({time.time() - t0:.0f} s); chỉ mục chưa đủ {n_parts} phần nên chưa ghi info.json")
        return
    (out / "info.json").write_text(json.dumps({"arch": args.model, "pretrained": "hf", "max_side": args.max_side,
                                               "impl": emb.impl, "n": len(paths)}, ensure_ascii=False))
    print(f"[qwen] xong: {out} ({len(paths)} ảnh, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
