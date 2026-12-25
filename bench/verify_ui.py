"""Kiểm chứng các cải tiến sau thi chưa có số đo riêng, trên 96 truy vấn của đề thi (bench/kis_official.jsonl).

Chạy từ thư mục gốc repo, trên máy đã có index/ (vector ảnh, ô ảnh, index/people/people.csv). Không cần GPU, ~1–3 phút:

    python bench/verify_ui.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz

In ra 4 phần (và ghi cùng nội dung vào bench/verify_ui_results.txt):
  A. Tái lập cấu hình chốt: phải ra MRR 0.245 (lúc thi) và 0.353 (ô ảnh 0.5 + giờ 2.0 + số người 1.0).
  B. Lọc theo buổi (ô chọn Sáng/Trưa/Chiều/Tối): so cộng điểm giờ (+2.0) với lọc cứng theo buổi đọc từ câu,
     và mức trần khi người dùng chọn đúng buổi chứa đáp án ngay từ gợi ý đầu.
  C. Tua frame: khi một sự kiện trong 20 sự kiện đầu đã đúng cảnh mà ảnh đúng chưa ở top-5, phải tua bao nhiêu ảnh
     từ ảnh đại diện tới ảnh đáp án gần nhất; bao nhiêu trường hợp vượt quá ±12 ảnh (mục frame lân cận lúc thi).
  D. Phản hồi 👍 (mô phỏng) chạy lại trên cấu hình chốt hiện tại (số cũ 36% → 52% đo trên cấu hình trước khi vá dịch).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablation import components, score  # noqa: E402
from benchmark import _event_has_target, load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402
try:
    from src.timehint import DAY_PARTS, hours_from_parts  # noqa: E402
except ImportError:  # code cũ (trước khi có ô chọn buổi): dùng đúng bảng buổi của bản mới
    DAY_PARTS = {"Sáng": (8, 11), "Trưa": (11, 14), "Chiều": (13, 17), "Tối": (18, 20)}

    def hours_from_parts(parts):
        hours = set()
        for p in parts or []:
            name = str(p).split("(")[0].strip()
            if name in DAY_PARTS:
                a, b = DAY_PARTS[name]
                hours |= set(range(a, b + 1))
        return sorted(hours)

BASE = {"tile": 0.0, "hour": 0.0, "count": 0.0, "person": 0.0}
FINAL = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}
LINES: list[str] = []


def say(s=""):
    print(s)
    LINES.append(s)


def parts_for_hours(hours) -> list[str]:
    """Các buổi (DAY_PARTS) có chứa ít nhất một giờ trong danh sách."""
    return [k for k, (a, b) in DAY_PARTS.items() if any(a <= h <= b for h in hours)]


def rank_of(eng, s, mask, targets, stems, k=300):
    ranked = [r for r, _ in eng.topk(s, k, mask)]
    return next((i + 1 for i, r in enumerate(ranked) if stems[r] in targets), None)


def fmt(name, ranks, ids):
    m = summarize(ranks)
    per_h = []
    for h in range(1, 7):
        rr = [r for r, i in zip(ranks, ids) if i.endswith(f"_h{h}")]
        if rr:
            per_h.append(np.mean([1 / r if r else 0 for r in rr]))
    hs = " / ".join(f"{x:.2f}" for x in per_h)
    return (f"  {name:<46} MRR {m['MRR']:.3f}  R@1 {m['R@1']:.2f}  R@10 {m['R@10']:.2f}  R@30 {m['R@30']:.2f}"
            + (f"  | MRR h1..h6: {hs}" if hs else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", default="bench/colab_20261203_v2/text_cache_v2.npz")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--out", default="bench/verify_ui_results.txt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    eng = SearchEngine(cfg, load_text_models=False)
    trans = load_text_cache(eng, args.text_cache)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    s2r = {s: i for i, s in enumerate(stems)}
    qs = [json.loads(l) for l in open(args.test, encoding="utf-8") if l.strip()]
    C = components(eng, None, pc, qs, trans)
    ids = [c["id"] for c in C]
    say(f"[verify_ui] {len(C)} truy vấn, ô ảnh: {eng.has_tiles}, số người: {pc is not None}")
    if not eng.has_tiles:
        say("  ⚠️ Không thấy index/tiles: số ô ảnh sẽ là 0, kết quả A sẽ KHÔNG ra 0.353.")

    # ---------------- A
    say("\nA. Tái lập (kỳ vọng: lúc thi 0.245, cấu hình chốt 0.353)")
    base_r = [rank_of(eng, *score(eng, c, BASE, pc), c["targets"], stems) for c in C]
    final_r = [rank_of(eng, *score(eng, c, FINAL, pc), c["targets"], stems) for c in C]
    say(fmt("Hệ thống lúc thi", base_r, ids))
    say(fmt("Cấu hình chốt (ô 0.5, giờ +2.0, số người +1.0)", final_r, ids))

    # ---------------- B
    say("\nB. Lọc theo buổi trong ngày")
    nohour = dict(FINAL, hour=0.0)
    text_part, oracle_part, n_text = [], [], 0
    for c in C:
        s, mask = score(eng, c, nohour, pc)
        # (1) buổi suy từ giờ đọc được trong câu -> lọc cứng như khi người dùng tick ô buổi tương ứng
        if c["hours"]:
            n_text += 1
            hrs = hours_from_parts(parts_for_hours(c["hours"]))
            s1, m1 = eng.apply_hours(s, mask, hrs, "filter")
        else:
            s1, m1 = score(eng, c, FINAL, pc)
        text_part.append(rank_of(eng, s1, m1, c["targets"], stems))
        # (2) trần: người dùng chọn đúng buổi chứa giờ của ảnh đáp án, ở mọi mốc gợi ý
        ans_hours = sorted({int(eng.video[s2r[t]]) for t in c["targets"] if t in s2r})
        hrs = hours_from_parts(parts_for_hours(ans_hours))
        s2, m2 = eng.apply_hours(s, mask, hrs, "filter")
        oracle_part.append(rank_of(eng, s2, m2, c["targets"], stems))
    say(f"  ({n_text}/{len(C)} truy vấn có giờ đọc được trong câu)")
    say(fmt("Cấu hình chốt: cộng +2.0 cho giờ đọc từ câu", final_r, ids))
    say(fmt("Lọc cứng theo buổi suy từ câu", text_part, ids))
    say(fmt("Trần: chọn đúng buổi chứa đáp án ở mọi mốc", oracle_part, ids))

    # ---------------- C
    say("\nC. Tua frame: số ảnh phải tua từ sự kiện đúng cảnh tới ảnh đáp án (cấu hình chốt, 20 sự kiện đầu)")
    for win in (30, 120, 300):
        steps, need = [], 0
        for c, r0 in zip(C, final_r):
            if r0 is not None and r0 <= 5:
                continue
            need += 1
            s, mask = score(eng, c, FINAL, pc)
            shown = [x for x, _, _ in eng.topk_events(s, 20, mask, gap=30)]
            trows = [s2r[t] for t in c["targets"] if t in s2r]
            best = None
            for x in shown:
                cand = [abs(int(eng.pos_in_video[x]) - int(eng.pos_in_video[t])) for t in trows
                        if eng.video[x] == eng.video[t] and abs(int(eng.frame[x]) - int(eng.frame[t])) <= win]
                if cand:
                    best = min(cand)
                    break
            if best is not None:
                steps.append(best)
        st = np.array(steps)
        if len(st):
            say(f"  cảnh = ±{win:>3} frame: {len(st)}/{need} truy vấn (ảnh đúng chưa ở top-5) có sự kiện đúng cảnh; "
                f"số ảnh phải tua: trung vị {np.median(st):.0f}, lớn nhất {st.max()}; "
                f"≤ 3 ảnh: {(st <= 3).sum()}, 4–12 ảnh: {((st > 3) & (st <= 12)).sum()}, > 12 ảnh (ngoài ±12 lúc thi): {(st > 12).sum()}")
        else:
            say(f"  cảnh = ±{win} frame: không có truy vấn nào")

    # ---------------- D
    say("\nD. Mô phỏng 👍 một lần trên cấu hình chốt (ảnh cùng cảnh ±120 frame trong 20 sự kiện đầu)")
    res = {b: [] for b in (0.0, 1.0, 1.5, 2.0)}
    clicked = 0
    for c, r0 in zip(C, final_r):
        s, mask = score(eng, c, FINAL, pc)
        solved = r0 is not None and r0 <= 5
        shown = [x for x, _, _ in eng.topk_events(s, 20, mask, gap=30)]
        trows = [s2r[t] for t in c["targets"] if t in s2r]
        pos = [x for x in shown if any(eng.video[x] == eng.video[t] and abs(int(eng.frame[x]) - int(eng.frame[t])) <= 120
                                       for t in trows)]
        if solved or not pos:
            for b in res:
                res[b].append(r0)
            continue
        clicked += 1
        im = eng.image_scores(pos[0])
        for b in res:
            res[b].append(rank_of(eng, s + b * im, mask, c["targets"], stems))
    say(f"  bấm 👍 ở {clicked} truy vấn")
    for b, rr in res.items():
        top5 = np.mean([r is not None and r <= 5 for r in rr])
        say(f"  β = {b:<4} top-5 {top5:.2f}   " + fmt('', rr, ids).strip())

    Path(args.out).write_text("\n".join(LINES), encoding="utf-8")
    print(f"\nĐã ghi {args.out} — gửi file này cho người viết báo cáo.")


if __name__ == "__main__":
    main()
