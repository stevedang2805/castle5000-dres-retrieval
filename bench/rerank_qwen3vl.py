"""Xếp hạng lại top-K bằng Qwen3-VL-Reranker (2B/8B, cross-encoder đa phương thức: đọc CÙNG LÚC câu + ảnh, chấm
xác suất "yes" — arXiv 2601.04720). Khác VLM hỏi có/không đã thử (Qwen2.5-VL-3B, kết quả âm) ở chỗ model được HUẤN
LUYỆN riêng cho xếp hạng, chỉ 1 lượt forward/ảnh (không sinh chữ).

Bước 1 (CPU, máy nào cũng được): ghi danh sách ứng viên top-K của cấu hình đang dùng cho mọi câu của bộ đo
    python bench/rerank_qwen3vl.py candidates --text-cache bench/colab_20261203_v2/text_cache_v2.npz --k 30
Bước 2 (GPU Colab; CPU cũng chạy được nhưng ~3–5 s/cặp): chấm điểm từng cặp (câu, ảnh)
    python bench/rerank_qwen3vl.py score --data-root /content/data --device cuda
Bước 3 (CPU): gộp điểm rerank vào điểm cũ, chọn trọng số trên bộ chỉnh, báo trên đề thi
    python bench/rerank_qwen3vl.py eval
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUT = Path("bench/rerank")
CHOSEN = {"tile": 0.5, "hour": 2.0, "count": 1.0, "person": 0.0}  # trọng số đang dùng (config.yaml)
PROMPT = "Retrieve images that match the user's description of a scene."


def _engine(text_cache):
    from ablation import components
    from benchmark import load_text_cache
    from src.config import load_config
    from src.people import PeopleIndex
    from src.search import SearchEngine, load_person_counts

    cfg = load_config(None)
    eng = SearchEngine(cfg, load_text_models=False)
    tr = load_text_cache(eng, text_cache)
    people = PeopleIndex(cfg, eng)
    pc = load_person_counts(cfg["index_dir"], eng.N)
    return eng, tr, people, pc, components


def cmd_candidates(a):
    from ablation import score

    eng, tr, people, pc, components = _engine(a.text_cache)
    stems, rel = eng.meta.stem.to_numpy(), eng.meta.relpath.to_numpy()
    out = []
    for split, path in (("tune", a.tune), ("test", a.test)):
        qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for q, c in zip(qs, components(eng, people, pc, qs, tr)):
            s, mask = score(eng, c, CHOSEN, pc)
            top = eng.topk(s, a.k, mask)
            out.append({"split": split, "id": q["id"], "vi": q["vi"], "en": tr.get(q["vi"]) or q.get("en", ""),
                        "targets": q["targets"], "cand": [[int(r), stems[r], rel[r], float(v)] for r, v in top]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rerank_candidates.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    n_hit = sum(any(c[1] in q["targets"] for c in q["cand"]) for q in out if q["split"] == "test")
    print(f"[rerank] {len(out)} câu, top-{a.k}; đề thi: {n_hit}/{sum(q['split'] == 'test' for q in out)} câu có đáp án trong top-{a.k}")


def cmd_score(a):
    import torch
    from PIL import Image

    from src.qwen_vl import load_reranker

    td = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[a.dtype]
    if a.device == "cpu" and a.threads:
        torch.set_num_threads(a.threads)
    data = json.loads((OUT / "rerank_candidates.json").read_text(encoding="utf-8"))
    if a.split:
        data = [q for q in data if q["split"] in a.split.split(",")]
    if a.order:
        rank = {s: i for i, s in enumerate(a.order.split(","))}
        data = sorted(data, key=lambda q: rank.get(q["split"], len(rank)))
    dst = OUT / f"rerank_scores_{Path(a.model).name}.json"
    done = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    old = json.loads(Path(a.reuse).read_text(encoding="utf-8")) if a.reuse else {}
    check = json.loads(Path(a.check).read_text(encoding="utf-8")) if a.check else {}
    todo = [q for q in data if q["id"] + "|" + a.lang not in done]
    print(f"[rerank] {len(data)} câu, đã chấm sẵn {len(data) - len(todo)}, lần này chấm {min(len(todo), a.limit or 10 ** 9)}", flush=True)
    todo = todo[:a.limit or None]
    if not todo:
        return
    model = load_reranker(a.model, td, a.quant, a.device)
    t0, n, rho = time.time(), 0, []
    for i, q in enumerate(todo, 1):
        key = f"{q['id']}|{a.lang}"
        text = {"vi": q["vi"], "en": q["en"] or q["vi"]}[a.lang]
        have = old.get(key, {})
        need = [c for c in q["cand"][:a.k] if c[1] not in have]
        ims = []
        for _, _, rel, _ in need:
            im = Image.open(Path(a.data_root) / rel).convert("RGB")
            im.thumbnail((a.max_side, a.max_side))
            ims.append(im)
        s = model.predict([(text, im) for im in ims], prompt=PROMPT, batch_size=a.batch,
                          activation_fn=torch.nn.Sigmoid(), show_progress_bar=False) if ims else []
        new = {c[1]: float(v) for c, v in zip(need, s)}
        if not np.isfinite(list(new.values())).all():
            sys.exit(f"[rerank] {key}: điểm NaN -> dừng, không ghi câu này")
        done[key] = {c[1]: new.get(c[1], have.get(c[1])) for c in q["cand"][:a.k]}
        n += len(ims)
        tmp = dst.with_suffix(".tmp")  # ghi xong mới đổi tên: bị ngắt giữa chừng không hỏng phần đã chấm
        tmp.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dst)
        r = (time.time() - t0) / max(n, 1)
        print(f"[rerank] {i}/{len(todo)} câu — {r:.2f} s/cặp — còn ~{r * n / i * (len(todo) - i) / 60:.0f} phút", flush=True)
        if a.show:  # máy không có chỗ lưu bền: điểm nằm luôn trong output của ô (bench/gop_8b.py đọc lại được)
            print(f"#DIEM {key} " + ",".join(f"{c[1]}={done[key][c[1]]:.4g}" for c in q["cand"][:a.k]) + " #", flush=True)
        both = [s for s in done[key] if s in check.get(key, {})]
        if len(both) >= 4 and len(rho) < 5:  # so nhanh với model đã đo: sai cách nạp / sai mẫu câu thì tương quan ≈ 0
            rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
            rho.append(np.corrcoef(rk([done[key][s] for s in both]), rk([check[key][s] for s in both]))[0, 1])
            print(f"[rerank] tương quan hạng với bản đã đo: {np.mean(rho):+.2f} ({len(rho)} câu)", flush=True)
            if len(rho) == 5 and np.mean(rho) < 0.1:
                sys.exit("[rerank] điểm gần như ngẫu nhiên so với bản đã đo -> dừng để kiểm tra cách nạp model")
    print(f"[rerank] xong -> {dst}")


def cmd_eval(a):
    """Điểm cuối trong top-K = (1-β)·z(điểm cũ) + β·z(điểm rerank) — chọn β trên bộ chỉnh; ngoài top-K giữ nguyên thứ tự."""
    from benchmark import summarize

    data = json.loads((OUT / "rerank_candidates.json").read_text(encoding="utf-8"))
    sc = json.loads(Path(a.scores).read_text(encoding="utf-8"))

    def ranks(split, beta):
        rr, ids = [], []
        for q in data:
            if q["split"] != split:
                continue
            r = sc.get(f"{q['id']}|{a.lang}")
            cand = q["cand"][:a.k]
            old = np.array([c[3] for c in cand], np.float32)
            new = np.array([r.get(c[1], np.nan) for c in cand], np.float32) if r else np.full(len(cand), np.nan)
            z = lambda x: (x - np.nanmean(x)) / (np.nanstd(x) + 1e-6)  # noqa: E731
            f = (1 - beta) * z(old) + beta * np.nan_to_num(z(new), nan=-9) if r else old
            order = [cand[i][1] for i in np.argsort(-f)] + [c[1] for c in q["cand"][a.k:]]
            rr.append(next((i + 1 for i, s in enumerate(order) if s in q["targets"]), None))
            ids.append(q["id"])
        return rr, ids

    best = max((summarize(ranks("tune", b)[0])["MRR"], b) for b in np.linspace(0, 1, 11))
    for name, b in (("trước rerank", 0.0), (f"rerank β={best[1]:.1f} (chọn trên bộ chỉnh)", best[1]), ("chỉ rerank", 1.0)):
        t, _ = ranks("tune", b)
        s, ids = ranks("test", b)
        lv = [i.rsplit("_", 1)[-1] for i in ids]
        hs = " ".join(f"{np.mean([1 / x if x else 0 for x, h in zip(s, lv) if h == f'h{k}']):.3f}" for k in range(1, 7))
        m = summarize(s)
        print(f"{name:<38} CHỈNH MRR {summarize(t)['MRR']:.3f} | KIỂM MRR {m['MRR']:.3f} R@1 {m['R@1']:.3f} "
              f"R@5 {m['R@5']:.3f} R@10 {m['R@10']:.3f} | h1..h6 {hs}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--text-cache", required=True)
    c.add_argument("--tune", default="bench/kis_all.jsonl")
    c.add_argument("--test", default="bench/kis_official.jsonl")
    c.add_argument("--k", type=int, default=30)
    s = sub.add_parser("score")
    s.add_argument("--model", default="Qwen/Qwen3-VL-Reranker-2B")
    s.add_argument("--data-root", required=True)
    s.add_argument("--device", default="cuda", help="cuda | cpu | auto = chia model ra mọi GPU (bản 8B không nén trên 2 T4)")
    s.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    s.add_argument("--k", type=int, default=30)
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--max-side", type=int, default=896)
    s.add_argument("--lang", default="vi", choices=("vi", "en"))
    s.add_argument("--threads", type=int, default=0, help="số luồng CPU (0 = mặc định của torch)")
    s.add_argument("--split", default="", help="chỉ chấm câu của các bộ này, vd dev hoặc test,tune (chia việc cho nhiều máy)")
    s.add_argument("--limit", type=int, default=0, help="chỉ chấm bấy nhiêu câu (chạy thử)")
    s.add_argument("--check", default="", help="file điểm của model đã đo: in tương quan hạng ở 5 câu đầu, ≈ 0 thì dừng")
    s.add_argument("--show", action="store_true", help="in điểm từng câu ra màn hình (dòng #DIEM) để không mất khi máy bị thu hồi")
    s.add_argument("--reuse", default="", help="file điểm cũ (cùng model, cùng câu): cặp nào đã có thì không chấm lại")
    s.add_argument("--quant", default="", choices=("", "4bit"), help="4bit: nạp bản 8B (~17 GB ở fp16) vừa T4 15 GB")
    s.add_argument("--order", default="", help="chấm theo thứ tự bộ, vd test,tune,dev (bị ngắt vẫn có đủ bộ quan trọng nhất)")
    e = sub.add_parser("eval")
    e.add_argument("--scores", default="", help="mặc định: <dir>/rerank_scores_Qwen3-VL-Reranker-2B.json")
    e.add_argument("--k", type=int, default=30)
    e.add_argument("--lang", default="vi", choices=("vi", "en"))
    for p in (c, s, e):
        p.add_argument("--dir", default=str(OUT), help="thư mục chứa rerank_candidates.json + file điểm")
    a = ap.parse_args()
    OUT = Path(a.dir)
    if a.cmd == "eval" and not a.scores:
        a.scores = str(OUT / "rerank_scores_Qwen3-VL-Reranker-2B.json")
    {"candidates": cmd_candidates, "score": cmd_score, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
