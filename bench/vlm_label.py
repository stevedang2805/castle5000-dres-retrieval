"""Gắn NHÃN CÓ CẤU TRÚC cho từng ảnh bằng VLM mạnh (mặc định Qwen3-VL-4B-Instruct, arXiv 2511.21631) — chạy trên GPU.

Mỗi ảnh -> 1 JSON: nơi chốn, số người, TỪNG NGƯỜI (giới tính, màu/kiểu/hoạ tiết áo, hành động, có đeo camera trên đầu),
đồ vật, hoạt động, chữ nhìn thấy, 1 câu mô tả chi tiết. Dùng cho:
  (1) bộ chấm theo luật (src/rules.py) — thay nhãn zero-shot SigLIP2 bằng nhãn VLM (đếm nam/nữ, màu áo, vật ngoài COCO);
  (2) tìm bằng CHỮ trên mô tả ("Vision-Free Retrieval", arXiv 2509.19203: mô tả có cấu trúc do VLM viết + bộ nhúng chữ
      đạt/vượt model đa phương thức) — câu tiếng Việt dài không còn bị cắt ở 64 token.
Lưu dần từng dòng (chạy lại sẽ làm tiếp). T4 fp16, lô 8: ~1–1,5 s/ảnh -> 5.000 ảnh ~1,5–2 giờ.

    python bench/vlm_label.py --data-root /content/data --index-dir <index> --out <index>/labels/qwen3vl4b.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

PROMPT = """You label photos taken in a shared house (kitchen, living room, dining area) for a search engine.
Return ONLY one JSON object, no markdown:
{"location": "kitchen|living room|dining area|hallway|other",
 "people_count": <int, every visible person incl. partly visible>,
 "people": [{"gender": "man|woman|unknown", "top_color": "<main color of upper clothing>",
             "top_type": "t-shirt|shirt|polo|sweater|jacket|hoodie|apron|other", "pattern": "plain|striped|plaid|printed|other",
             "action": "<short verb phrase>", "head_camera": true|false}],
 "objects": ["<notable objects, specific names e.g. teapot, cutting board, pineapple, toaster, laptop>"],
 "activity": "<what the group is doing>",
 "text_visible": "<any readable text, else empty>",
 "caption": "<one detailed sentence describing the scene>"}"""


def parse_json(txt: str):
    a, b = txt.find("{"), txt.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(txt[a:b + 1])
    except json.JSONDecodeError:
        return None


def main():
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--index-dir", default="index")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out or Path(a.index_dir) / "labels" / "qwen3vl4b.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["row"] for l in open(out, encoding="utf-8") if l.strip()}
    meta = pd.read_csv(Path(a.index_dir) / "meta.csv")
    todo = [r for r in range(len(meta)) if r not in done][: a.limit or None]
    print(f"[vlm_label] {len(done)} ảnh đã có, còn {len(todo)}")
    td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[a.dtype]
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=td, device_map="auto").eval()
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    t0, n_bad = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            rows = todo[i:i + a.batch]
            convs = []
            for r in rows:
                im = Image.open(Path(a.data_root) / meta.relpath[r]).convert("RGB")
                im.thumbnail((a.max_side, a.max_side))
                convs.append([{"role": "user", "content": [{"type": "image", "image": im},
                                                           {"type": "text", "text": PROMPT}]}])
            inp = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False)
            texts = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, t in zip(rows, texts):
                j = parse_json(t)
                n_bad += j is None
                f.write(json.dumps({"row": int(r), "stem": meta.stem[r], "label": j, "raw": None if j else t},
                                   ensure_ascii=False) + "\n")
            f.flush()
            k = i + len(rows)
            el = time.time() - t0
            print(f"[vlm_label] {k}/{len(todo)} — {el / k:.2f} s/ảnh, JSON lỗi {n_bad}, còn ~{el / k * (len(todo) - k) / 60:.0f} phút",
                  flush=True)
    print(f"[vlm_label] xong -> {out}")


if __name__ == "__main__":
    main()
