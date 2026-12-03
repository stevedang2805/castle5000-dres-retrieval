"""Mô phỏng người dùng bấm 👍 (relevance feedback) — nguồn của số "top-5 36% -> 52%" trong docs/de_xuat_nang_cap.md.

Với mỗi truy vấn chưa có ảnh đúng ở top-5, nếu trong 20 sự kiện đầu có ảnh CÙNG CẢNH với đáp án (cùng video, cách <= WIN frame),
"người dùng" bấm 👍 ảnh đó 1 lần; điểm mới = điểm cũ + beta x image_scores(ảnh 👍). Giả định người nhận ra đúng cảnh -> trần lạc quan.
Cấu hình nền = cấu hình đã chốt (ô ảnh 0.5, giờ 2.0, số người 1.0, người 0.25).
Chạy từ thư mục gốc repo (cần index/ và bench/colab_20261203/text_cache.npz):  python bench/rf_sim.py
"""
import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'.')
import numpy as np
from ablation import components, score
from benchmark import load_text_cache
from src.config import load_config
from src.search import SearchEngine, load_person_counts
from src.people import PeopleIndex
cfg=load_config(None); eng=SearchEngine(cfg, load_text_models=False)
trn=load_text_cache(eng,'bench/colab_20261203/text_cache.npz')
people=PeopleIndex(cfg,eng); pc=load_person_counts(cfg['index_dir'],eng.N); stems=eng.meta.stem.to_numpy()
s2r={s:i for i,s in enumerate(stems)}
B={"tile":0.5,"hour":2.0,"count":1.0,"person":0.25}
def rank(s,mask,tg):
    r=[x for x,_ in eng.topk(s,300,mask)]
    return next((i+1 for i,x in enumerate(r) if stems[x] in tg),None)
def run(path, SHOW=20, WIN=120):
    qs=[json.loads(l) for l in open(path,encoding='utf-8')]
    C=components(eng,people,pc,qs,trn)
    keys=['before','rf0.5','rf1','rf2','only_img']
    res={k:[] for k in keys}; clicked=0; need=0
    for c in C:
        s,mask=score(eng,c,B,pc); tg=c['targets']; r0=rank(s,mask,tg); res['before'].append(r0)
        shown=[x for x,_,_ in eng.topk_events(s,SHOW,mask,gap=30)]
        trows=[s2r[t] for t in tg]
        pos=[x for x in shown if any(eng.video[x]==eng.video[t] and abs(int(eng.frame[x])-int(eng.frame[t]))<=WIN for t in trows)]
        solved = r0 is not None and r0<=5
        need += not solved
        if solved or not pos:
            for k in keys[1:]: res[k].append(r0)
            continue
        clicked+=1
        im=eng.image_scores(pos[0])
        for k,b in [('rf0.5',.5),('rf1',1),('rf2',2)]: res[k].append(rank(s+b*im,mask,tg))
        res['only_img'].append(rank(im,mask,tg))
    f=lambda rr: (np.mean([r is not None and r<=5 for r in rr]), np.mean([r is not None and r<=10 for r in rr]), np.mean([1/r if r else 0 for r in rr]))
    print(f'{path}: {len(C)} truy vấn, {need} chưa có ảnh đúng ở top-5; thấy ảnh CÙNG CẢNH (±{WIN} frame) trong {SHOW} sự kiện đầu ở {clicked} truy vấn đó')
    for k,v in res.items():
        a,b,m=f(v); print(f'  {k:<9} top-5 {a:.2f}  top-10 {b:.2f}  MRR {m:.3f}')
    return res
r=run('bench/kis_official.jsonl'); run('bench/kis_all.jsonl')
r60=run('bench/kis_official.jsonl', WIN=60)
ids=[json.loads(l)['id'] for l in open('bench/kis_official.jsonl',encoding='utf-8')]
for k in ['before','rf1','rf2']:
    first={}
    for i,rr in zip(ids,r[k]):
        t,h=i[:5],int(i[-1])
        if rr is not None and rr<=5 and t not in first: first[t]=h
    print(k,'số câu vào top-5 ở 1 mốc nào đó:',len(first), dict(sorted(first.items())))
