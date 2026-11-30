"""Đo trợ lý VLM trên bộ câu hỏi QA có đáp án (mặc định bench/qa_set.jsonl). KHÔNG nộp gì lên DRES.

    python bench_qa.py --config config.colab.yaml
    python bench_qa.py --config config.colab.yaml --model Qwen/Qwen2.5-VL-7B-Instruct   # thử model khác

Chỉ đo khâu TRẢ LỜI: VLM được đưa đúng ảnh đáp án (giả sử đã tìm đúng ảnh), để tách lỗi của VLM
khỏi lỗi tìm kiếm. Hai biến thể: chỉ ảnh đáp án / ảnh đáp án + 2 frame trước + 2 frame sau.
Chấm 2 mức:
  - chặt: cùng nghĩa với 1 đáp án chấp nhận theo src/qa_match.py (3 = ba = three, đỏ = red...),
  - nới: đáp án chấp nhận nằm trong câu trả lời (VLM trả lời dài nhưng có ý đúng).
Bộ câu hỏi do Claude gán nhãn bằng cách xem ảnh (29/11/2026) — nhỏ (11 câu), chỉ để so tương đối.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.qa_match import equivalent, normalize


def judge(pred: str, accept: list[str]) -> tuple[bool, bool]:
    strict = any(equivalent(pred, a) for a in accept)
    p = normalize(pred)
    loose = strict or any(normalize(a) and normalize(a) in p for a in accept)
    return strict, loose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench/qa_set.jsonl")
    ap.add_argument("--model", default=None, help="đổi model VLM (mặc định: vlm.model trong config)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    vcfg = dict(cfg.get("vlm", {}) or {})
    if args.model:
        vcfg["model"] = args.model
    from src.vlm import VLMAssistant

    vlm = VLMAssistant(vcfg)
    meta = pd.read_csv(Path(cfg["index_dir"]) / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    path = {s: str(Path(cfg["data_root"]) / r) for s, r in zip(meta.stem, meta.relpath)}
    order = {v: g.sort_values("frame").stem.tolist() for v, g in meta.groupby("video")}

    def with_neighbors(stem: str, n: int = 2) -> list[str]:
        seq = order[stem.rsplit("_", 1)[0]]
        i = seq.index(stem)
        return seq[max(0, i - n): i + n + 1]

    qs = [json.loads(l) for l in open(args.bench, encoding="utf-8") if l.strip()]
    rows = []
    for q in qs:
        for variant, stems in (("1 ảnh", q["frames"][:1]), ("±2 frame", with_neighbors(q["frames"][0]))):
            t0 = time.time()
            try:
                pred = vlm.ask(q["question"], [path[s] for s in stems])
            except Exception as e:  # ghi lỗi, đo tiếp câu khác
                pred = f"LỖI {type(e).__name__}: {e}"
            dt = time.time() - t0
            strict, loose = judge(pred, q["accept"])
            rows.append({"id": q["id"], "loại": q.get("type", ""), "biến thể": variant, "câu hỏi": q["question"],
                         "đáp án": q["answer"], "VLM trả lời": pred, "đúng (chặt)": strict, "đúng (nới)": loose,
                         "giây": round(dt, 2)})
            print(f"{'✓' if strict else ('~' if loose else '✗')} [{variant}] {q['id']}: {pred!r} (đáp án {q['answer']!r}, {dt:.1f}s)")
    df = pd.DataFrame(rows)
    print(f"\nModel: {vlm.name}")
    for v, g in df.groupby("biến thể"):
        print(f"{v:<10} đúng chặt {g['đúng (chặt)'].mean():.0%}, nới {g['đúng (nới)'].mean():.0%}, "
              f"{g['giây'].mean():.1f} s/câu ({len(g)} câu)")
        for t, gt in g.groupby("loại"):
            print(f"    {t:<6} chặt {gt['đúng (chặt)'].mean():.0%} ({len(gt)} câu)")
    out = Path(args.out or f"bench/qa_results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(out, index=False)
    print("Kết quả:", out)


if __name__ == "__main__":
    main()
