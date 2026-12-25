"""Tìm ảnh từ dòng lệnh (không cần giao diện): câu tiếng Việt -> top-k sự kiện, mỗi sự kiện in ảnh đại diện.

    python search_cli.py "1 người đàn ông đang sửa camera"
    python search_cli.py "Buổi tối, cửa tủ lạnh màu đen mở ra" --k 10
    python search_cli.py "..." --en "A man is fixing the camera."          # tự đưa câu tiếng Anh, bỏ qua bước dịch

Dùng đúng cấu hình tìm kiếm của app (config.yaml): gộp z-score SigLIP2 + DFN, ô ảnh (nếu có index/tiles),
cộng điểm giờ đọc từ câu, ưu tiên số người. Cần index/ (build_index.py hoặc tải sẵn, xem README).
--text-cache FILE.npz: dùng vector câu đã lưu thay vì nạp model chữ (chỉ chạy được với câu có sẵn trong file).
"""
from __future__ import annotations

import argparse

from src import translate as tr
from src.config import load_config
from src.search import SearchEngine, add_count_prior, load_person_counts
from src.timehint import mentioned_count, parse_hours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="câu truy vấn tiếng Việt")
    ap.add_argument("--en", default=None, help="câu tiếng Anh (bỏ trống = tự dịch)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    eng = SearchEngine(cfg, load_text_models=not args.text_cache)
    en = args.en
    if args.text_cache:
        from benchmark import load_text_cache

        cached = load_text_cache(eng, args.text_cache)
        en = en if en is not None else cached.get(args.query, "")
    elif en is None and cfg.get("translate"):
        tr.BACKEND = cfg.get("translate_backend", "auto")
        tr.OFFLINE_MODEL = cfg.get("translate_offline_model") or tr.OFFLINE_MODEL
        en, src = tr.translate(args.query)
        en = en if src != "lỗi" else ""
    sc = cfg.get("search", {})
    s = eng.text_scores(args.query, en or "")
    hours = parse_hours(args.query)[0]
    s, mask = eng.apply_hours(s, None, hours, sc.get("hour_hint", 0))
    s = add_count_prior(s, load_person_counts(cfg["index_dir"], eng.N), mentioned_count(args.query),
                        sc.get("count_prior", 0))
    print(f"Câu: {args.query}\nTiếng Anh: {en or '(không có)'}" + (f"\nGiờ đọc từ câu: {hours}" if hours else ""))
    for i, (r, score, _) in enumerate(eng.topk_events(s, args.k, mask, gap=sc.get("event_gap", 30))):
        m = eng.meta.iloc[r]
        print(f"{i + 1:>2}. {m.stem:<10} {m.relpath:<22} giờ {m.video}  điểm {score:.2f}")


if __name__ == "__main__":
    main()
