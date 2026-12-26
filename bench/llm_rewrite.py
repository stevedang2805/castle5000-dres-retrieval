"""Hướng 3: LLM viết lại câu truy vấn (query rewriting) — chạy trên Colab (GPU), rồi đo trên máy bằng bench/llm_rewrite_eval.py.

Ý tưởng (bài giảng: query reformulation / LLM-assisted retrieval): câu gợi ý của BTC là tiếng Việt, dài, có cụm thời gian
("sau đó", "lúc 7h"), tên riêng, lỗi gõ. Máy dịch giữ nguyên tất cả -> CLIP nhận cả phần không nhìn thấy được.
Ở đây Qwen2.5-1.5B-Instruct (LLM chỉ chữ, nhỏ, nạp thẳng vào GPU) viết lại thành 1 câu tiếng Anh ngắn, chỉ tả những gì
camera thấy (đồ vật, màu, quần áo, số người, hành động). Câu viết lại THAY bản dịch máy ở model EN (DFN) và phần EN
của SigLIP2; câu tiếng Việt gốc vẫn đưa cho SigLIP2 như cũ; giờ vẫn đọc từ câu gốc (src/timehint.py).

Các bước (1 lần chạy, ~5-10 phút trên T4):
  1) sinh câu viết lại cho mọi câu của --bench (mặc định bộ chỉnh 24 câu + đề thi thật 96 mốc gợi ý)
  2) giải phóng Qwen, nạp model chữ của engine, mã hoá câu viết lại (cả câu + ô ảnh)
  3) ghi --out (.npz giống --save-text-cache; mục 'translations' = câu viết lại) + --json (để đọc bằng mắt)

    python bench/llm_rewrite.py --config config.colab.yaml --out /content/drive/MyDrive/.../text_cache_llm.npz

Không đụng app / config: chỉ để ĐO. Ví dụ few-shot dưới đây tự viết, KHÔNG lấy từ đề thi.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import save_text_cache  # noqa: E402
from src.config import load_config  # noqa: E402

SYSTEM = (
    "You rewrite search queries for an image retrieval system over lifelog photos taken inside one house "
    "(kitchen, living room; fixed and wearable cameras). The query is a Vietnamese description of ONE photo. "
    "Write ONE short English sentence (at most 35 words) describing only what is VISIBLE in that photo: people "
    "(count, gender, clothing colors), actions, objects, colors, text on screens. "
    "Drop time of day, clock times, dates, words like 'then', 'after that', 'before', and anything not visible. "
    "Replace personal names with 'a man', 'a woman' or 'a person'. Fix obvious typos. "
    "Output only the sentence, no quotes, no explanation."
)
# tự viết, không lấy từ bộ đề (tránh rò đáp án)
FEW_SHOT = [
    ("Buổi sáng lúc 8h, anh Nam mặc áo thun trắng đang rửa chén ở bồn rửa. Sau đó anh ấy lau tay bằng khăn màu đỏ.",
     "A man in a white t-shirt washing dishes at the kitchen sink and drying his hands with a red towel."),
    ("3 người ngồi quanh bàn ăn, trên bàn có một hộp pizza mở và vài lon nước ngọt. Lúc đó là buổi tối.",
     "Three people sitting around a dining table with an open pizza box and several soda cans."),
]


def make_messages(vi: str) -> list[dict]:
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    for q, a in FEW_SHOT:
        msgs += [{"role": "user", "content": [{"type": "text", "text": q}]},
                 {"role": "assistant", "content": [{"type": "text", "text": a}]}]
    msgs.append({"role": "user", "content": [{"type": "text", "text": vi}]})
    return msgs


def clean(ans: str) -> str:
    ans = ans.strip().split("\n")[0].strip().strip('"').strip()
    for pre in ("Rewritten:", "Query:", "English:", "Answer:"):
        if ans.lower().startswith(pre.lower()):
            ans = ans[len(pre):].strip()
    return ans


def rewrite_all(cfg, texts: list[str], model_name: str, max_new_tokens: int = 80) -> dict:
    """Model CHỈ CHỮ (mặc định Qwen2.5-1.5B-Instruct, ~3 GB fp16): nạp thẳng vào GPU, ít RAM.
    (Bản đầu dùng Qwen2.5-VL-3B qua src/vlm.py bị Colab giết vì hết RAM lúc nạp trọng số.)"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[llm_rewrite] nạp {model_name} trên {dev}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16 if dev == "cuda" else torch.float32,
        device_map=dev, low_cpu_mem_usage=True).eval()
    out, t0 = {}, time.time()
    for i, vi in enumerate(texts):
        msgs = [{"role": m["role"], "content": m["content"][0]["text"]} for m in make_messages(vi)]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok([prompt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out[vi] = clean(tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        if i < 5 or (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(texts)}] {vi[:70]}…\n      -> {out[vi]}", flush=True)
    print(f"[llm_rewrite] {len(texts)} câu, {time.time() - t0:.0f}s")
    del model, tok
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", nargs="+", default=["bench/kis_all.jsonl", "bench/kis_official.jsonl"])
    ap.add_argument("--out", default="bench/text_cache_llm.npz")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="LLM chỉ chữ để viết lại")
    ap.add_argument("--json", default=None, help="ghi thêm {câu gốc: câu viết lại} (mặc định cạnh --out)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    qs = [json.loads(l) for p in args.bench for l in open(ROOT / p, encoding="utf-8") if l.strip()]
    texts = list(dict.fromkeys(q["vi"] for q in qs))
    print(f"[llm_rewrite] {len(qs)} câu, {len(texts)} câu khác nhau")

    rw = rewrite_all(cfg, texts, args.model)
    js = Path(args.json or Path(args.out).with_suffix(".json"))
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(rw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[llm_rewrite] đã ghi {js}")

    from src.search import SearchEngine

    eng = SearchEngine(cfg, load_text_models=True)
    for vi in texts:  # mã hoá đúng các chuỗi mà ablation.components sẽ hỏi (cả câu + ô ảnh) -> vào _tcache
        eng.text_scores(vi, rw[vi] or vi, tile_weight=0)
        if eng.has_tiles:
            eng.tile_scores(vi, rw[vi] or vi)
    save_text_cache(eng, args.out, {k: v for k, v in rw.items() if v})


if __name__ == "__main__":
    main()
