import json, re, sys
from rank_bm25 import BM25Okapi
sys.stdout.reconfigure(encoding="utf-8")
pick = {q["id"]: q for q in json.load(open(sys.argv[1], encoding="utf-8"))}
caps = json.load(open(sys.argv[2], encoding="utf-8"))
STOP = set("a an the of in on at to and or with is are there image shows this that it its his her their one other two some various can be has have which who while from as by for into near next side left right center background foreground also".split())
def tok(t):
    w = re.findall(r"[a-z]+", t.lower())
    return [x[:-1] if x.endswith("s") and len(x) > 3 else x for x in w if x not in STOP]
stems = list(caps); bm = BM25Okapi([tok(caps[s]) for s in stems])
tot = win = 0; rr = []
for qid, q in pick.items():
    grp = [s for s in q["answers"] + q["wrong"] if s in caps]
    if not grp: continue
    sc = dict(zip(stems, bm.get_scores(tok(q["en"]))))
    order = sorted(grp, key=lambda s: -sc[s])
    best_ans = min(order.index(a) + 1 for a in q["answers"] if a in caps)
    rr.append(1 / best_ans); tot += 1; win += best_ans == 1
    print(f"{qid} (CLIP hạng ảnh {q['rank']}): BM25 đặt đáp án ở vị trí {best_ans}/{len(grp)} | " + " ".join(f"{s}{'*' if s in q['answers'] else ''}={sc[s]:.1f}" for s in order))
print(f"\nĐáp án đứng đầu nhóm: {win}/{tot}; MRR trong nhóm {sum(rr)/len(rr):.2f}; ngẫu nhiên ≈ {sum(len([a for a in q['answers'] if a in caps])/len([s for s in q['answers']+q['wrong'] if s in caps]) for q in pick.values() if any(s in caps for s in q['answers']))/tot:.2f}")
