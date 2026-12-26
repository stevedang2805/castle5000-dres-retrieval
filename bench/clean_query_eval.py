"""Bộ định tuyến câu theo LUẬT cho phần CLIP: bỏ khỏi câu truy vấn những câu con KHÔNG tả ảnh cần tìm —
"Sau đó … / Trước đó …" (sự kiện khác; đã có ô tìm chuỗi riêng) và câu chỉ nói giờ ("Lúc đó là vào buổi tối"; giờ đã
dùng riêng ở bộ lọc giờ). CLIP lấy trung bình mọi câu con nên những câu này làm loãng / kéo lệch truy vấn.

Bộ chỉnh tham số (kis_all) gần như không có câu "Sau đó" nên KHÔNG chọn được gì trên đó: đây là quy tắc thiết kế
sẵn, chỉ báo số trên đề thi (V0 = đang dùng). Vector câu con lấy từ text cache (không cần model).

    python bench/clean_query_eval.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation import components, evaluate, row  # noqa: E402
from benchmark import load_text_cache  # noqa: E402
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.router import _is_time_sentence  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402
from src.translate import split_sentences  # noqa: E402

CHOSEN = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}
OTHER_VI = re.compile(r"^\W*(?:và\s+)?(?:sau đó|trước đó|một lúc sau|lát sau|ngay sau đó|rồi sau đó)\b", re.I)
OTHER_EN = re.compile(r"^\W*(?:and\s+)?(?:after that|afterwards|then|later|before that|earlier|previously|shortly after)\b",
                      re.I)
TIME_EN = re.compile(r"^\W*(?:it was|that was|this was|at that time|it is|the time was|around|at about|it's)\b.{0,40}"
                     r"(?:morning|afternoon|evening|night|noon|breakfast|lunch|dinner|\d+\s*(?:am|pm|o'clock|h))\W*$", re.I)


def flagged(s: str, lang: str) -> bool:
    if lang == "vi":
        return bool(OTHER_VI.match(s)) or _is_time_sentence(s)
    return bool(OTHER_EN.match(s)) or bool(TIME_EN.match(s.strip()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    a = ap.parse_args()
    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, a.text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()
    test_q = [json.loads(l) for l in open(a.test, encoding="utf-8") if l.strip()]
    orig = eng._texts
    mode = {"v": "V0"}
    stats = {"n_q": 0, "n_drop": 0}

    def cleaned(m, vi, en, split):
        texts = orig(m, vi, en, split)
        if mode["v"] == "V0":
            return texts
        drop = {s for s in split_sentences(vi) if flagged(s, "vi")} | {s for s in split_sentences(en) if flagged(s, "en")}
        if not drop:
            return texts
        out = [t for t in texts if t not in drop]
        if mode["v"] == "V2":  # bỏ cả vector câu ĐẦY ĐỦ (vẫn chứa phần bị loại), chỉ giữ câu con còn lại
            out = [t for t in out if t not in (vi, en)] or out
        if m["key"] == eng.models[0]["key"]:
            stats["n_q"] += 1
            stats["n_drop"] += len(drop)
        return out

    eng._texts = cleaned
    for v, name in (("V0", "đang dùng (trung bình mọi câu con)"), ("V1", "bỏ câu 'Sau đó/Trước đó' + câu chỉ nói giờ"),
                    ("V2", "V1 + bỏ vector câu đầy đủ khi có câu bị loại")):
        mode["v"] = v
        stats.update(n_q=0, n_drop=0)
        for m in eng.models:  # cache điểm theo câu được xây lại mỗi biến thể
            m.pop("_scache", None)
        test_c = components(eng, people, pc, test_q, tr)
        si, se = evaluate(eng, test_c, CHOSEN, pc, stems, events=True)
        r = row(name, si, se, [c["id"] for c in test_c])
        print(f"{v} {name:<46} [{stats['n_q']} câu bị sửa, {stats['n_drop']} câu con bị bỏ] KIỂM MRR {r['ảnh MRR']:.3f} "
              f"R@1 {r['ảnh R@1']:.3f} R@5 {r['ảnh R@5']:.3f} R@10 {r['ảnh R@10']:.3f} R@30 {r['ảnh R@30']:.3f} "
              f"sk R@10 {r['sự kiện R@10']:.3f} | h1..h6 " + " ".join(f"{r[f'MRR h{h}']:.3f}" for h in range(1, 7)))


if __name__ == "__main__":
    main()
