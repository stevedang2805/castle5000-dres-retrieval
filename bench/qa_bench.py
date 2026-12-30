"""Benchmark cho task QA trên bộ câu hỏi có đáp án kiểm bằng mắt (mặc định bench/qa_all.jsonl: 25 câu Batch3
+ 11 câu Batch1/2; mỗi câu chỉ tìm trong batch ghi ở trường `batch`, thiếu thì Batch3).

    python bench/qa_bench.py --config config.colab.yaml            # phần A + B (không cần VLM)
    python bench/qa_bench.py --config config.colab.yaml --vlm      # thêm phần C (Qwen-VL, cần GPU)

A. TÌM BẰNG CHỨNG: ảnh đáp án (± gap frame) đứng thứ mấy khi tìm bằng
     (1) mô tả cảnh viết tay  (2) mô tả tự tách từ câu hỏi (src/qa.scene_query — đúng thứ app điền sẵn)
     (3) dán nguyên câu hỏi.  Chỉ số R@1/5/10/20 + MRR, có gom sự kiện như KIS.
B. ĐẾM NGƯỜI (YOLO, không cần GPU): đếm trên ảnh bằng chứng ở nhiều ngưỡng conf; biến thể "max khung lân cận".
C. VLM (tuỳ chọn): hỏi Qwen-VL với (i) ảnh bằng chứng đúng (trần trên), (ii) top-1, (iii) top-3 ảnh tìm được
   từ mô tả tự tách; chấm 'đúng' (khớp đáp án chấp nhận) và 'nộp được' (đúng + ≤5 từ, nộp nguyên văn).
Giới hạn: 36 câu tự soạn có công cụ AI hỗ trợ, kiểm bằng mắt — KHÔNG phải câu hỏi của ban tổ chức.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import qa  # noqa: E402
from src import translate as tr  # noqa: E402
from src.config import load_config  # noqa: E402
from src.search import SearchEngine  # noqa: E402

KS = (1, 5, 10, 20)


def near(eng, r, targets, gap):
    v, f = str(eng.video[r]), int(eng.frame[r])
    for t in targets:
        tv, tf = t.rsplit("_", 1)
        if tv == v and abs(int(tf) - f) <= gap:
            return True
    return False


def summarize(ranks):
    out = {f"R@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in KS}
    out["MRR"] = float(np.mean([1.0 / r if r else 0.0 for r in ranks]))
    return out


def retrieve(eng, vi, use_translate, mask, gap, k=100, en=""):
    if use_translate and vi and not en:
        en, src = tr.translate(vi)
        en = en if src != "lỗi" else ""
    s = eng.text_scores(vi, en)
    return [r for r, _, _ in eng.topk_events(s, k, mask, gap=gap)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench/qa_all.jsonl")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--vlm", action="store_true", help="chạy phần C (cần GPU + Qwen-VL)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-ret", default=None,
                    help="ghi 10 ảnh tìm được đầu tiên (mô tả tự tách) của từng câu ra .json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr.BACKEND = cfg.get("translate_backend", "auto")
    tr.OFFLINE_MODEL = cfg.get("translate_offline_model") or tr.OFFLINE_MODEL
    eng = SearchEngine(cfg)
    stems = set(eng.meta.stem)
    row_of = {s: i for i, s in enumerate(eng.meta.stem)}
    items = [json.loads(l) for l in open(args.bench, encoding="utf-8") if l.strip()]
    for it in items:
        miss = [e for e in it["evidence"] if e not in stems]
        if miss:
            raise SystemExit(f"{it['id']}: ảnh bằng chứng {miss} không có trong index")
    has_batch = "batch" in eng.meta.columns
    masks = {}

    def mask_of(it):  # mỗi câu chỉ tìm trong batch của nó (thiếu trường batch = Batch3 như bộ cũ)
        b = it.get("batch", "Batch3")
        if has_batch and b not in masks:
            masks[b] = eng.mask("", b)
        return masks.get(b)
    use_tr = bool(cfg.get("translate"))
    if use_tr and tr.translate("người đàn ông mở tủ lạnh")[1] == "lỗi":
        print("[!] Dịch VI->EN đang lỗi -> chỉ dùng câu tiếng Việt (model chỉ-EN sẽ kém). Biến thể 'EN viết tay' "
              "cho biết kết quả nếu dịch tốt.")
        use_tr = False
    rows_out = []

    # ---------------- A. tìm bằng chứng
    print("\n=== A. Tìm ảnh bằng chứng (sự kiện gom, ±%d frame) ===" % args.gap)
    print("Loại câu: đúng %d/%d" % (sum(qa.classify(it["question"])[0] == _coarse(it["type"]) for it in items),
                                    len(items)))
    sc = [it for it in items if it.get("scene")]
    variants = {"EN viết tay (trần trên dịch)": lambda it: ("", it.get("scene_en") or ""),
                "mô tả viết tay": lambda it: it["scene"],
                "tự tách từ câu hỏi": lambda it: qa.scene_query(it["question"]),
                "nguyên câu hỏi": lambda it: it["question"]}
    ret_cache = {}
    for name, fn in variants.items():
        ranks, lat = [], []
        for it in sc:
            t0 = time.time()
            q = fn(it)
            vi, en = q if isinstance(q, tuple) else (q, "")
            ev = retrieve(eng, vi, use_tr, mask_of(it), args.gap, en=en)
            lat.append(time.time() - t0)
            ret_cache[(name, it["id"])] = ev
            ranks.append(next((i + 1 for i, r in enumerate(ev) if near(eng, r, it["evidence"], args.gap)), None))
        m = summarize(ranks)
        rows_out.append({"phần": "A", "biến thể": name, **m, "ms": np.mean(lat) * 1000,
                         "chi tiết": " ".join(f"{it['id']}:{r or '-'}" for it, r in zip(sc, ranks))})
        print(f"{name:<20} R@1 {m['R@1']:.2f} R@5 {m['R@5']:.2f} R@10 {m['R@10']:.2f} R@20 {m['R@20']:.2f} "
              f"MRR {m['MRR']:.3f} | {np.mean(lat) * 1000:.0f} ms | " + rows_out[-1]["chi tiết"])
    print(f"({len(sc)} câu có cảnh cụ thể; {len(items) - len(sc)} câu thuộc tính tĩnh không cần tìm)")
    if args.save_ret:
        stems_all = list(eng.meta.stem)
        Path(args.save_ret).write_text(json.dumps(
            {i: [stems_all[r] for r in ev[:10]] for (n, i), ev in ret_cache.items() if n == "tự tách từ câu hỏi"},
            ensure_ascii=False), encoding="utf-8")
        print("ảnh tìm được ->", args.save_ret)

    # ---------------- B. đếm người bằng YOLO
    pfile = Path(cfg["index_dir"]) / "people" / "people.csv"
    cnt = [it for it in items if it["type"] == "count_people"]
    if pfile.exists() and cnt:
        det = pd.read_csv(pfile).assign(name="person")
        cmin = np.floor(float(det.conf.min()) * 100) / 100  # build_people.py chỉ lưu người có conf >= --conf (mặc định 0.4)
        print("\n=== B. Đếm người bằng YOLO trên ảnh bằng chứng (%d câu) ===" % len(cnt))
        for conf in [c for c in (0.3, 0.4, 0.5, 0.6) if c >= cmin - 1e-6]:
            for mode in ("ảnh đúng", "max ±3 khung"):
                preds, golds = [], []
                for it in cnt:
                    r = row_of[it["evidence"][0]]
                    if mode == "ảnh đúng":
                        c = qa.count_in_row(det, r, "person", conf)
                    else:
                        c = max(n for _, n in qa.neighbor_counts(det, eng, r, "person", conf, 3))
                    preds.append(c)
                    golds.append(int(it["answer"]))
                preds, golds = np.array(preds), np.array(golds)
                acc = float((preds == golds).mean())
                mae = float(np.abs(preds - golds).mean())
                det_s = " ".join(f"{it['id']}:{p}/{g}" for it, p, g in zip(cnt, preds, golds))
                rows_out.append({"phần": "B", "biến thể": f"conf {conf} {mode}", "đúng": acc, "MAE": mae,
                                 "chi tiết": det_s})
                print(f"conf {conf:<4} {mode:<12} đúng {acc:.2f}  sai số TB {mae:.2f} | máy/đúng: {det_s}")
    else:
        print("\n(B bỏ qua: chưa có people.csv — chạy build_people.py)")

    # ---------------- C. VLM
    if args.vlm:
        from src.vlm import VLMAssistant
        vlm = VLMAssistant(cfg.get("vlm", {}))
        print("\n=== C. VLM %s ===" % vlm.name)
        modes = {"ảnh bằng chứng (trần trên)": lambda it: [row_of[it["evidence"][0]]],
                 "top-1 tìm được": lambda it: ret_cache.get(("tự tách từ câu hỏi", it["id"]), [])[:1]
                 or [row_of[it["evidence"][0]]],
                 "top-3 tìm được": lambda it: ret_cache.get(("tự tách từ câu hỏi", it["id"]), [])[:3]
                 or [row_of[it["evidence"][0]]]}
        pdet = pd.read_csv(pfile).assign(name="person") if pfile.exists() else None
        if pdet is None:
            print("(bỏ qua chế độ 'hỏi từng người': chưa có people.csv — chạy cell 4b với --skip-embed)")
        if pdet is not None:  # câu "đang cầm gì": cắt từng người, hỏi riêng, gộp (đúng nút 👥 trong app)
            modes["từng người — ảnh bằng chứng"] = lambda it: ("people", row_of[it["evidence"][0]])
            modes["từng người — top-1 tìm được"] = lambda it: ("people", (ret_cache.get(
                ("tự tách từ câu hỏi", it["id"])) or [row_of[it["evidence"][0]]])[0])
        for name, pick in modes.items():
            ok, strict, by_type, lat, det_s = [], [], {}, [], []
            for it in items:
                rws = pick(it)
                if isinstance(rws, tuple) and it["type"] != "holding":
                    continue  # chế độ từng người chỉ áp dụng cho câu 'đang cầm gì'
                t0 = time.time()
                try:
                    if isinstance(rws, tuple):
                        boxes = qa.person_boxes(pdet, rws[1], 0.3)
                        per = vlm.ask_people(it["question"], eng.path(rws[1]), boxes) if boxes else []
                        ans = qa.aggregate(per)[0]
                    else:
                        ans = vlm.ask(it["question"], [eng.path(r) for r in rws])
                except Exception as e:  # noqa: BLE001
                    ans = f"<lỗi {e}>"
                lat.append(time.time() - t0)
                good = qa.is_match(ans, it["accept"], it["type"])
                ok.append(good)
                strict.append(qa.strict_ok(ans, it["accept"], it["type"]))
                by_type.setdefault(_coarse(it["type"]), []).append(good)
                det_s.append(f"{it['id']}:{'✓' if good else '✗'}[{ans[:30]}]")
            if not ok:
                continue
            bt = " ".join(f"{t} {np.mean(v):.2f}" for t, v in sorted(by_type.items()))
            rows_out.append({"phần": "C", "biến thể": name, "đúng": float(np.mean(ok)),
                             "nộp được": float(np.mean(strict)), "theo loại": bt, "ms": np.mean(lat) * 1000,
                             "chi tiết": " ".join(det_s)})
            print(f"{name:<28} ({len(ok)} câu) đúng {np.mean(ok):.2f}  nộp được nguyên văn {np.mean(strict):.2f} | {bt} | "
                  f"{np.mean(lat):.1f} s/câu")
            for d in det_s:
                print("   ", d)

    out = Path(args.out or f"bench/results_qa_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"\n{len(items)} câu. Kết quả: {out}")


def _coarse(t: str) -> str:
    return {"count_people": "count", "count_object": "count", "brand": "text"}.get(t, t)


if __name__ == "__main__":
    main()
