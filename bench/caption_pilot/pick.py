import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "bench")
sys.stdout.reconfigure(encoding="utf-8")
from ablation import components, score
from benchmark import load_text_cache
from src.config import load_config
from src.people import PeopleIndex
from src.search import SearchEngine, load_person_counts
cfg = load_config(None); eng = SearchEngine(cfg, load_text_models=False)
people = PeopleIndex(cfg, eng); pc = load_person_counts(cfg["index_dir"], eng.N); stems = eng.meta.stem.to_numpy()
tr = load_text_cache(eng, "bench/colab_20261203_v2/text_cache_v2.npz")
qs = [json.loads(l) for l in open("bench/kis_official.jsonl", encoding="utf-8") if l.strip() and '"_h6"' in l or l.strip() and json.loads(l)["id"].endswith("_h6")]
qs = [q for q in qs if q["id"].endswith("_h6")]
comps = components(eng, people, pc, qs, tr)
v = dict(tile=.5, hour=2., count=1., person=0.)
out = []
for q, c in zip(qs, comps):
    s, mask = score(eng, c, v, pc)
    ranked = [r for r, _ in eng.topk(s, 300, mask)]
    tg = set(q["targets"])
    rank = next((i + 1 for i, r in enumerate(ranked) if stems[r] in tg), None)
    wrong = [stems[r] for r in ranked if stems[r] not in tg][:4]
    ans = sorted(tg)[:2] if len(tg) <= 2 else [sorted(tg)[0], sorted(tg)[len(tg) // 2]]
    rows = {st: eng.path(int(next(i for i, x in enumerate(stems) if x == st))) for st in ans + wrong}
    out.append({"id": q["id"], "rank": rank, "vi": q["vi"], "en": tr.get(q["vi"], ""), "answers": ans, "wrong": wrong, "paths": {k: str(p) for k, p in rows.items()}})
    print(q["id"], "hạng ảnh", rank, "| đáp án", ans, "| sai", wrong)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
