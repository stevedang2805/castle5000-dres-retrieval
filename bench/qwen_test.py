"""Qwen3-VL-Embedding-2B có thay được DFN không? Đo trên đúng bộ câu của báo cáo.

Cần chạy trước bench/qwen_embed.py (chỉ mục ảnh index/emb/qwen3vl). Trên Colab GPU:

    python bench/qwen_test.py --config config.colab.yaml --text-cache bench/colab_20261203_v2/text_cache_v2.npz \
        --repo /content/Qwen3-VL-Embedding --save-cache text_cache_qwen.npz

Chạy lại không cần GPU / không cần mô hình (sau khi đã có file --save-cache):

    python bench/qwen_test.py --text-cache text_cache_qwen.npz --no-model

Cách đo giống bench/ablation.py: chọn ngôn ngữ câu cho Qwen (vi / en / cả hai) và trọng số Qwen trên bộ CHỈNH
(bench/kis_all.jsonl, 24 câu), rồi báo số trên bộ KIỂM = đề thi (bench/kis_official.jsonl, 16 câu x 6 mốc = 96 truy vấn).
SigLIP2 và DFN dùng đúng vector câu đã lưu (text_cache_v2.npz) nên 2 dòng mốc phải ra 0.245 và 0.353.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import _event_has_target, load_text_cache, save_text_cache, summarize  # noqa: E402
from qwen_embed import KEY, MODEL_ID  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine, add_count_prior, load_person_counts  # noqa: E402
from src.timehint import mentioned_count, parse_hours  # noqa: E402

LANGS = ("vi", "en", "both")
LINES: list[str] = []


def say(s=""):
    print(s)
    LINES.append(s)


def components(eng, qs, translations, has_qwen_model):
    out, enc_time = [], []
    qm = next(m for m in eng.models if m["key"] == KEY)
    for q in qs:
        en = translations.get(q["vi"]) or q.get("en", "")
        c = {"id": q["id"], "targets": set(q["targets"]), "mask": eng.mask("", q.get("batch", "")),
             "hours": parse_hours(q["vi"])[0], "n_say": mentioned_count(q["vi"]), "qwen": {}}
        for lang in LANGS:
            qm["query_lang"] = lang
            t0 = time.time()
            per = eng.model_scores(q["vi"], en)
            if lang == "both" and has_qwen_model:
                enc_time.append(time.time() - t0)
            c["qwen"][lang] = per[KEY]
        c["siglip2"], c["dfn"] = per["siglip2"], per["dfn"]
        c["tiles"] = eng.tile_scores(q["vi"], en) if eng.has_tiles else {}
        out.append(c)
    return out, enc_time


def score(eng, c, w, lang, post, pcounts):
    per = {"siglip2": c["siglip2"], "dfn": c["dfn"], KEY: c["qwen"][lang]}
    s = eng.fuse(per, "zsum", weights=w)
    if post.get("tile") and c["tiles"]:
        tiles = {k: v for k, v in c["tiles"].items() if w.get(k, 0)}
        if tiles:
            s = s + post["tile"] * eng.fuse(tiles, "zsum", weights=w)
    s, mask = eng.apply_hours(s, c["mask"], c["hours"], post.get("hour", 0))
    if post.get("count"):
        s = add_count_prior(s, pcounts, c["n_say"], post["count"])
    return s, mask


def evaluate(eng, comps, w, lang, post, pcounts, stems, gap=30):
    img, ev = [], []
    for c in comps:
        s, mask = score(eng, c, w, lang, post, pcounts)
        ranked = [r for r, _ in eng.topk(s, 300, mask)]
        img.append(next((i + 1 for i, r in enumerate(ranked) if stems[r] in c["targets"]), None))
        evs = [r for r, _, _ in eng.topk_events(s, 300, mask, gap=gap)]
        ev.append(next((i + 1 for i, r in enumerate(evs) if _event_has_target(eng, r, c["targets"], gap)), None))
    return img, ev


def line(name, tune, test, ids):
    a, b = summarize(tune[0]), summarize(test[0])
    e = summarize(test[1])
    per_h = []
    for h in range(1, 7):
        rr = [r for r, i in zip(test[0], ids) if i.endswith(f"_h{h}")]
        if rr:
            per_h.append(np.mean([1 / r if r else 0 for r in rr]))
    say(f"  {name:<44} CHỈNH MRR {a['MRR']:.3f} | KIỂM MRR {b['MRR']:.3f}  R@1 {b['R@1']:.2f}  R@10 {b['R@10']:.2f}  "
        f"R@30 {b['R@30']:.2f}  sự kiện R@10 {e['R@10']:.2f} | MRR h1..h6: " + " / ".join(f"{x:.2f}" for x in per_h))
    return b["MRR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--text-cache", required=True, help="text_cache_v2.npz (SigLIP2 + DFN + bản dịch)")
    ap.add_argument("--repo", default=None, help="git clone QwenLM/Qwen3-VL-Embedding (tuỳ chọn)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--no-model", action="store_true", help="không nạp Qwen: mọi câu phải có sẵn trong --text-cache")
    ap.add_argument("--save-cache", default=None, help="ghi vector câu của cả 3 model + bản dịch ra .npz")
    ap.add_argument("--tune", default="bench/kis_all.jsonl")
    ap.add_argument("--test", default="bench/kis_official.jsonl")
    ap.add_argument("--out", default="bench/qwen_test_results.txt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not any(m["key"] == KEY for m in cfg["models"]):
        cfg["models"].append({"key": KEY, "arch": MODEL_ID, "pretrained": "hf", "weight": 0.0, "query_lang": "both"})
    qdir = Path(cfg["index_dir"]) / "emb" / KEY
    if not list(qdir.glob("part_*.npy")) or not (qdir / "info.json").exists():
        sys.exit(f"chỉ mục ảnh Qwen chưa xong ({qdir}: {len(list(qdir.glob('part_*.npy')))} phần, "
                 f"info.json {'có' if (qdir / 'info.json').exists() else 'chưa có'}) — chạy cell 4 cho tới khi in '[qwen] xong'")
    eng = SearchEngine(cfg, load_text_models=False)
    if not any(m["key"] == KEY for m in eng.models):
        sys.exit(f"chưa có chỉ mục ảnh Qwen ở {cfg['index_dir']}/emb/{KEY} — chạy bench/qwen_embed.py trước")
    translations = load_text_cache(eng, args.text_cache)
    qm = next(m for m in eng.models if m["key"] == KEY)
    info_f = Path(cfg["index_dir"]) / "emb" / KEY / "info.json"
    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    if not args.no_model:
        from qwen_embed import QwenEmbedder

        qm["enc"] = QwenEmbedder(args.repo, MODEL_ID, args.dtype)
        if info.get("impl") and info["impl"] != qm["enc"].impl:
            say(f"CẢNH BÁO: ảnh mã hoá bằng '{info['impl']}' nhưng câu bằng '{qm['enc'].impl}' -> số Qwen không tin được")
    pcounts = load_person_counts(cfg["index_dir"], eng.N)
    stems = eng.meta.stem.to_numpy()

    def load(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    tune_q, test_q = load(args.tune), load(args.test)
    tune_c, _ = components(eng, tune_q, translations, not args.no_model)
    test_c, enc_t = components(eng, test_q, translations, not args.no_model)
    ids = [c["id"] for c in test_c]
    if args.save_cache:
        save_text_cache(eng, args.save_cache, translations)

    say(f"Qwen3-VL-Embedding-2B — {len(tune_q)} câu chỉnh, {len(test_q)} truy vấn kiểm (đề thi) | ảnh Qwen: {info}")
    if enc_t:
        say(f"Mã hoá câu bằng Qwen (cả câu VI + EN + các câu con): trung bình {np.mean(enc_t) * 1000:.0f} ms/truy vấn")

    def run(name, w, lang="both", post=None):
        post = post or {}
        tune = evaluate(eng, tune_c, w, lang, post, pcounts, stems)
        test = evaluate(eng, test_c, w, lang, post, pcounts, stems)
        return line(name, tune, test, ids), tune, test

    def tune_mrr(w, lang, post=None):
        return summarize(evaluate(eng, tune_c, w, lang, post or {}, pcounts, stems)[0])["MRR"]

    W = lambda s, d, q: {"siglip2": s, "dfn": d, KEY: q}  # noqa: E731
    FINAL = {"tile": 0.5, "hour": 2.0, "count": 1.0}

    say("\n1) Từng model riêng lẻ (chưa cộng ô ảnh / giờ / số người)")
    run("chỉ DFN (đã có: 0.213)", W(0, 1, 0))
    run("chỉ SigLIP2", W(1, 0, 0))
    for lang in LANGS:
        run(f"chỉ Qwen, câu {lang}", W(0, 0, 1), lang)
    lang = max(LANGS, key=lambda l: tune_mrr(W(0, 0, 1), l))
    say(f"  -> ngôn ngữ câu cho Qwen chọn theo bộ CHỈNH: {lang}")

    say("\n2) Gộp model (như lúc thi, chưa cộng gì thêm)")
    _, _, base = run("SigLIP2 + DFN (lúc thi: 0.245)", W(1, 1, 0), lang)
    _, _, swap = run("SigLIP2 + Qwen (thay DFN)", W(1, 0, 1), lang)
    wq = max((0.5, 1.0, 1.5), key=lambda x: tune_mrr(W(1, 1, x), lang))
    run(f"SigLIP2 + DFN + Qwen x{wq} (thêm model thứ 3)", W(1, 1, wq), lang)

    say("\n3) Cấu hình chốt (ô ảnh 0.5 + giờ +2.0 + số người +1.0)")
    _, _, fb = run("SigLIP2 + DFN (đã có: 0.353)", W(1, 1, 0), lang, FINAL)
    _, _, fs = run("SigLIP2 + Qwen (ô ảnh chỉ của SigLIP2)", W(1, 0, 1), lang, FINAL)
    wq2 = max((0.5, 1.0, 1.5), key=lambda x: tune_mrr(W(1, 1, x), lang, FINAL))
    _, _, f3 = run(f"SigLIP2 + DFN + Qwen x{wq2}", W(1, 1, wq2), lang, FINAL)

    def diff(a, b, label):
        better = sum(1 for x, y in zip(a[0], b[0]) if (y or 999) < (x or 999))
        worse = sum(1 for x, y in zip(a[0], b[0]) if (y or 999) > (x or 999))
        say(f"  {label}: {better} truy vấn ảnh đúng lên hạng cao hơn, {worse} truy vấn tụt hạng, "
            f"{len(a[0]) - better - worse} giữ nguyên")

    say("\n4) So từng truy vấn trên đề thi (hạng ảnh đúng, ngoài top-300 tính là 999)")
    diff(base, swap, "Thay DFN bằng Qwen (chưa cộng gì)")
    diff(fb, fs, "Thay DFN bằng Qwen (cấu hình chốt)")
    diff(fb, f3, "Thêm Qwen làm model thứ 3 (cấu hình chốt)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {args.out}")


if __name__ == "__main__":
    main()
