"""Chạy thử trên GPU thật (T4) đúng đường đi của app khi BẬT cell 3b, không cần giao diện:
SearchEngine có thêm Qwen3-VL-Embedding-2B -> top-20 sự kiện -> Qwen3-VL-Reranker-2B xếp lại (src/qwen_vl.reorder, như app)
-> hỏi VLM Qwen2.5-VL-3B 1 câu -> xếp lại lần nữa. Ba model GPU dùng chung 15 GB nên kiểm cả việc nhường VRAM (src/gpu.py).
In thời gian từng bước, VRAM cao nhất, và hạng đáp án (theo sự kiện) trước / sau xếp lại cho vài câu của đề thi.

    python bench/smoke_qwen_t4.py --config config.verify.yaml [--n 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=6, help="số câu đề thi (gợi ý cuối) để chạy thử")
    a = ap.parse_args()
    import torch

    from src import translate as tr
    from src.config import load_config
    from src.qwen_vl import QwenReranker, reorder
    from src.search import SearchEngine
    from src.vlm import VLMAssistant

    cfg = load_config(a.config)
    tr.BACKEND = cfg.get("translate_backend", "auto")
    cfg["models"] = [m for m in cfg["models"] if m["key"] != "qwen3vl"] + [
        {"key": "qwen3vl", "arch": "Qwen/Qwen3-VL-Embedding-2B", "pretrained": "hf", "weight": 1.0, "query_lang": "both"}]
    cfg["rerank"] = {"enabled": True, "top_k": 20, "beta": 0.6, "auto": True}  # đúng như cell 3b ghi vào config
    gb = lambda: torch.cuda.max_memory_allocated() / 2**30  # noqa: E731
    ok = True
    t = time.time()
    eng = SearchEngine(cfg)
    rr = QwenReranker(cfg["rerank"])
    print(f"[smoke] nạp chỉ mục {time.time() - t:.0f} s | GPU {torch.cuda.get_device_name(0)}", flush=True)
    qs = [json.loads(l) for l in open(ROOT / "bench" / "kis_official.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["id"].endswith("_h6")][: a.n]

    def ev_rank(rows, targets):
        tg = [(eng.video[r], eng.frame[r]) for r in range(len(eng.meta)) if eng.meta.stem.iat[r] in targets]
        return next((i + 1 for i, r in enumerate(rows) if any(eng.video[r] == v and abs(eng.frame[r] - f) <= 30 for v, f in tg)),
                    None)

    last = None
    for q in qs:
        try:
            t0 = time.time()
            en = tr.translate(q["vi"])[0]
            S = eng.text_scores(q["vi"], en)
            ev = eng.topk_events(S, 20)
            rows, sc = [r for r, _, _ in ev], [float(s) for _, s, _ in ev]
            t1 = time.time()
            p = rr.score(q["vi"], [eng.path(r) for r in rows])
            new, _, _ = reorder(rows, sc, p, rr.beta, rr.logit)
            t2 = time.time()
            last = new
            print(f"[smoke] {q['id']}: tìm {t1 - t0:.1f} s, xếp lại top-20 {t2 - t1:.1f} s | hạng sự kiện "
                  f"{ev_rank(rows, q['targets'])} -> {ev_rank(new, q['targets'])} | VRAM cao nhất {gb():.1f} GB", flush=True)
        except Exception:  # noqa: BLE001
            ok = False
            traceback.print_exc()
    try:
        vlm = VLMAssistant(cfg.get("vlm", {}))
        t0 = time.time()
        ans = vlm.ask("Có bao nhiêu người trong ảnh?", [eng.path(last[0])])
        print(f"[smoke] VLM {vlm.name}: '{ans}' trong {time.time() - t0:.1f} s | VRAM cao nhất {gb():.1f} GB", flush=True)
        t0 = time.time()
        ans = vlm.ask("Có bao nhiêu người trong ảnh?", [eng.path(r) for r in last[:3]])
        print(f"[smoke] VLM, 3 ảnh trong {time.time() - t0:.1f} s: '{ans}' | VRAM cao nhất {gb():.1f} GB", flush=True)
        t0 = time.time()
        rr.score(qs[0]["vi"] + " ", [eng.path(r) for r in last[:5]])  # câu khác -> không lấy điểm cũ, phải nạp lại reranker
        print(f"[smoke] xếp lại sau khi dùng VLM: {time.time() - t0:.1f} s (gồm nạp lại nếu bị nhường VRAM)", flush=True)
        t0 = time.time()
        vlm.ask("Có bao nhiêu người trong ảnh?", [eng.path(last[0])])
        print(f"[smoke] quay lại VLM: {time.time() - t0:.1f} s (gồm nạp lại nếu bị nhường VRAM)", flush=True)
    except Exception:  # noqa: BLE001
        ok = False
        traceback.print_exc()
    print("[smoke] KẾT QUẢ:", "chạy được hết" if ok else "CÓ LỖI (xem ở trên)")


if __name__ == "__main__":
    main()
