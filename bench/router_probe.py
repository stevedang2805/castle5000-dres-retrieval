"""Kiểm tiền đề của 'router' (bộ điều phối theo loại câu): chọn trọng số ô ảnh THEO TỪNG CÂU có lợi hơn trọng số cố định?
Chạy trên máy, không cần GPU (dùng text_cache + index/ có sẵn), ~5 phút vì phần điểm người:

    python bench/router_probe.py

- A: cấu hình chốt (ô 0.5, giờ 2, số người 1, người 0.25) cho mọi câu
- B: ORACLE — mỗi câu tự chọn trọng số ô ảnh tốt nhất trong lưới (trần trên, không đạt được thật vì phải biết đáp án)
- C: luật đơn giản — câu ngắn (< N từ) thì tắt ô ảnh, còn lại 0.5
Kết quả 03/12 (MRR mức ảnh): đề thi A 0.333 · B 0.386 · C(N=8) 0.346 | bộ chỉnh A 0.629 · B 0.684 · C không đổi
(bộ chỉnh không có câu ngắn nên KHÔNG kiểm được luật C trên bộ chỉnh -> số 0.346 có nguy cơ 'chỉnh theo đề').
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from ablation import components, score  # noqa: E402
from benchmark import load_text_cache, summarize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.people import PeopleIndex  # noqa: E402
from src.search import SearchEngine, load_person_counts  # noqa: E402

TEXT_CACHE = "bench/colab_20261203/text_cache.npz"
BASE = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.25}
TILES = (0.0, 0.25, 0.5, 0.75, 1.0)


def main():
    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, TEXT_CACHE)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()

    def load(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    def rank(c, v):
        s, m = score(eng, c, v, pc)
        ranked = [r for r, _ in eng.topk(s, 300, m)]
        return next((i + 1 for i, r in enumerate(ranked) if stems[r] in c["targets"]), None)

    def rr(r):
        return 1.0 / r if r else 0.0

    out = {}
    for name, path in (("chỉnh (kis_all)", "bench/kis_all.jsonl"), ("kiểm (đề thi)", "bench/kis_official.jsonl")):
        qs = load(path)
        comps = components(eng, people, pc, qs, tr)
        words = [len(q["vi"].split()) for q in qs]
        A = [rank(c, BASE) for c in comps]
        per_tile = {t: [rank(c, {**BASE, "tile": t}) for c in comps] for t in TILES}
        B = [max((per_tile[t][i] for t in TILES), key=rr) for i in range(len(qs))]
        res = {"A chốt": summarize(A)["MRR"], "B oracle ô ảnh/câu": summarize(B)["MRR"]}
        for n in (6, 8, 10, 12):
            C = [per_tile[0.0][i] if words[i] < n else per_tile[0.5][i] for i in range(len(qs))]
            res[f"C luật: < {n} từ thì tắt ô"] = summarize(C)["MRR"]
        for t in TILES:
            res[f"cố định ô {t}"] = summarize(per_tile[t])["MRR"]
        out[name] = {k: round(float(v), 3) for k, v in res.items()}
        gain = sorted(((rr(B[i]) - rr(A[i]), qs[i]["id"], A[i], B[i]) for i in range(len(qs))), reverse=True)[:8]
        out[name + " — lợi nhất"] = [f"{g[1]}: {g[2]} -> {g[3]}" for g in gain if g[0] > 0]
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
