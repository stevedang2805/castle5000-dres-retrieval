"""So các CÁCH DỊCH câu truy vấn Việt -> Anh (chạy trên GPU Colab), ghi vector câu để đo trên máy bằng bench/opt_eval.py.

Vì sao: Google Dịch không gọi được từ Colab nên app dùng opus-mt, model này dịch hỏng nhiều từ của đề ('ấm nước' -> 'someone',
'dứa' -> 'batteries', 'sám' không hiểu). DFN chỉ đọc tiếng Anh, SigLIP2 và Qwen đọc cả hai, nên câu dịch hỏng kéo cả ba xuống.
  opus  = đường dịch đang dùng trong app (bảng thuật ngữ + Helsinki-NLP/opus-mt-vi-en)
  vinai = vinai/vinai-translate-vi2en-v2 (448M tham số, giấy phép AGPL-3.0), dịch từng câu
  qwen  = Qwen3-VL-4B-Instruct, dịch sát nghĩa, được dặn trước là ảnh bếp và sửa lỗi gõ theo ngữ cảnh
Đầu ra (--out, .npz): vector SigLIP2 + DFN của mọi câu (cả câu + từng câu con); --json: {cách dịch: {câu Việt: câu Anh}}.

    python bench/text_variants.py --config config.colab.yaml --out OUT/text_variants.npz --json OUT/text_variants.json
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

from src.translate import split_sentences  # noqa: E402

VINAI = "vinai/vinai-translate-vi2en-v2"
QWEN = "Qwen/Qwen3-VL-4B-Instruct"
# không chứa ví dụ nào lấy từ đề thi (tránh rò đáp án)
QWEN_SYSTEM = (
    "You translate Vietnamese descriptions of one photo into natural English. The photos come from a camera fixed in the "
    "kitchen of a shared house; people cook, eat and clean, and some wear a small camera on their head. "
    "Translate faithfully and completely, sentence by sentence: keep every number, colour, position, object and time. "
    "Do not add, merge, drop or guess anything. The text may contain typos or missing accents: choose the meaning that fits "
    "a kitchen photo. Output only the English translation."
)


def free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tr_opus(texts):
    from src import translate as T

    T.BACKEND = "offline"
    out = {}
    for t in texts:
        en, src = T.translate(t)
        out[t] = en if src != "lỗi" else ""
    T._marian = None
    return out


def tr_vinai(texts, batch=32):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(VINAI, src_lang="vi_VN")
    model = AutoModelForSeq2SeqLM.from_pretrained(VINAI, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    en_id = tok.convert_tokens_to_ids("en_XX")
    sents = list(dict.fromkeys(s for t in texts for s in (split_sentences(t) or [t])))
    done = {}
    for i in range(0, len(sents), batch):
        inp = tok(sents[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            g = model.generate(**inp, decoder_start_token_id=en_id, num_beams=5, max_new_tokens=200, early_stopping=True)
        done.update(zip(sents[i:i + batch], tok.batch_decode(g, skip_special_tokens=True)))
    return {t: " ".join(done[s].strip() for s in (split_sentences(t) or [t])) for t in texts}


def tr_qwen(texts, model_name=QWEN, batch=16):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_name)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.float16 if dev == "cuda" else torch.float32,
                                                        device_map=dev, low_cpu_mem_usage=True).eval()
    out = {}
    order = sorted(texts, key=len)
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        prompts = [proc.tokenizer.apply_chat_template([{"role": "system", "content": QWEN_SYSTEM}, {"role": "user", "content": t}],
                                                      tokenize=False, add_generation_prompt=True) for t in part]
        inp = proc.tokenizer(prompts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=220, do_sample=False)
        for t, o in zip(part, proc.tokenizer.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[t] = " ".join(o.strip().split())
    return {t: out[t] for t in texts}


def main():
    from benchmark import save_text_cache  # nạp trước: thiếu file thì báo ngay, không đợi dịch xong mới lỗi
    from src.config import load_config
    from src.search import SearchEngine

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", nargs="+", default=["bench/kis_all.jsonl", "bench/kis_official.jsonl", "bench/kis_dev45.jsonl"])
    ap.add_argument("--translators", default="opus,vinai,qwen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    qs = [json.loads(l) for p in a.bench for l in open(ROOT / p, encoding="utf-8") if l.strip()]
    texts = list(dict.fromkeys(q["vi"] for q in qs))
    js = Path(a.json)
    js.parent.mkdir(parents=True, exist_ok=True)
    maps = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    for name in a.translators.split(","):
        todo = [t for t in texts if t not in maps.get(name, {})]
        if todo:
            t0 = time.time()
            maps.setdefault(name, {}).update({"opus": tr_opus, "vinai": tr_vinai, "qwen": tr_qwen}[name](todo))
            js.write_text(json.dumps(maps, ensure_ascii=False, indent=1), encoding="utf-8")  # lưu ngay, lỗi sau không mất
            print(f"[dịch] {name}: {len(todo)} câu, {time.time() - t0:.0f} s", flush=True)
            free_gpu()
        for t in texts[-3:]:
            print("   ", name, "|", maps[name][t][:200], flush=True)

    eng = SearchEngine(load_config(a.config), load_text_models=True)
    for vi in texts:
        for name in maps:
            en = maps[name].get(vi) or ""
            for m in eng.models:
                eng._encode(m, eng._texts(m, vi, en, True) or [vi])
    save_text_cache(eng, a.out, maps.get("opus") or {})
    allt = list(dict.fromkeys(t for m in eng.models for t in m["_tcache"]))
    js.with_name(js.stem + "_texts.json").write_text(json.dumps(allt, ensure_ascii=False), encoding="utf-8")
    print(f"[dịch] xong: {len(texts)} câu gốc, {len(allt)} chuỗi (cả câu con) -> {a.out}")


if __name__ == "__main__":
    main()
