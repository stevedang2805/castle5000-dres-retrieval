"""Model hỏi đáp nào nên dùng cho tab QA? Đo trên 36 câu của bench/qa_all.jsonl (đáp án kiểm bằng mắt; đa số câu soạn có công cụ AI hỗ trợ).

Ba bước rời nhau, để máy có GPU không cần đáp án và máy chấm không cần GPU:
    python bench/qa_vlm.py viec --out viec.json                                    # câu hỏi + ảnh của từng chế độ (CPU, ~10 giây)
    python bench/qa_vlm.py hoi --viec viec.json --data-root ../data --model Qwen/Qwen3.5-9B --quant 4bit --out tra_loi.json   # GPU
    python bench/qa_vlm.py cham tra_loi*.json                                      # so với đáp án, in bảng và chênh lệch từng cặp

Chế độ: bang_chung = được đưa đúng ảnh (trần trên) | top1, top3 = ảnh tab QA tìm được bằng cách tách câu hiện tại (2 model CLIP,
vector đã lưu ở bench/dot4). Câu không tả cảnh thì dùng ảnh bằng chứng cho cả ba, giống bench/qa_bench.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CHE_DO = {"bang_chung": "ảnh bằng chứng", "top1": "top-1 tìm được", "top3": "top-3 tìm được"}


def cau_hoi() -> list[dict]:
    return [json.loads(x) for x in open(ROOT / "bench" / "qa_all.jsonl", encoding="utf-8") if x.strip()]


def viec(a):
    from bench.opt_eval import Bench, Texts

    items = cau_hoi()
    canh = [it for it in items if it.get("scene")]
    C = json.loads((ROOT / "bench/dot4/qa_cau.json").read_text(encoding="utf-8"))
    T = Texts([ROOT / "bench/dot4/qa_vectors.npz"])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "qa.jsonl"
        p.write_text("\n".join(json.dumps({"id": it["id"], "vi": it["question"], "targets": it["evidence"], "batch": it.get("batch", "Batch3")})
                               for it in canh), encoding="utf-8")
        b = Bench(sets={"qa": p})
    vi = [C["cau"][q["id"]]["moi"] for q in b.q]
    S = 0
    for k, lang in (("siglip2", "both"), ("dfn", "en")):  # đúng bộ model + trọng số của tab QA
        Q = [T.query(k, lang, v, C["dich"].get(v, "")) for v in vi]
        S = S + b.comp(k, Q) + 0.5 * b.comp(k, Q, tiles=True)
    r = b.ev_ranks(S)
    print(f"{len(canh)} câu tả cảnh, MRR {np.mean(np.where(r <= 100, 1 / r, 0)):.3f}, R@1 {np.mean(r <= 1):.2f}, R@3 {np.mean(r <= 3):.2f}")
    tim = {q["id"]: [int(x) for x in b.events(b.order(S[:, j], j, 3000))[:3]] for j, q in enumerate(b.q)}
    rel = b.meta.relpath.tolist()
    out = []
    for it in items:
        dung = [rel[b.pos[it["evidence"][0]]]]
        t = [rel[x] for x in tim[it["id"]]] if it["id"] in tim else dung
        out.append({"id": it["id"], "question": it["question"], "anh": {"bang_chung": dung, "top1": t[:1], "top3": t}})
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.out}: {len(out)} câu, {len({x for o in out for v in o['anh'].values() for x in v})} ảnh")


def hoi(a):
    import torch

    from src.vlm import VLMAssistant

    vlm = VLMAssistant({"model": a.model, "quant": a.quant, "dtype": a.dtype, "max_pixels": a.max_pixels})
    t0 = time.time()
    vlm.load()
    nap = time.time() - t0
    print(f"[nạp] {nap:.0f} s", flush=True)
    da_hoi, tl, giay = {}, {}, []
    for che_do in a.che_do:
        tl[che_do] = {}
        for v in json.loads(Path(a.viec).read_text(encoding="utf-8")):
            anh = v["anh"][che_do]
            k = (v["id"], tuple(anh))
            if k not in da_hoi:
                t = time.time()
                try:
                    da_hoi[k] = vlm.ask(v["question"], [str(Path(a.data_root) / x) for x in anh])
                except Exception as e:  # noqa: BLE001
                    da_hoi[k] = f"<lỗi {type(e).__name__}: {str(e)[:150]}>"
                giay.append((che_do, time.time() - t))
            tl[che_do][v["id"]] = da_hoi[k]
        tg = [x for c, x in giay[1:] if c == che_do]  # câu đầu tiên còn chậm vì khởi động
        print(f"[{che_do}] {len(tl[che_do])} câu, {np.median(tg) if tg else 0:.1f} s/câu", flush=True)
        ket = {"model": a.model, "quant": a.quant, "dtype": str(vlm.model.dtype), "max_pixels": a.max_pixels, "nap_s": round(nap, 1), "tra_loi": tl,
               "giay": {c: round(float(np.median([x for d, x in giay[1:] if d == c] or [0])), 2) for c in tl},
               "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None}
        Path(a.out).write_text(json.dumps(ket, ensure_ascii=False, indent=1), encoding="utf-8")  # ghi dần: bị ngắt vẫn còn phần đã hỏi


def ten(k: dict) -> str:
    return k["model"].split("/")[-1] + (" 4-bit" if k.get("quant") else "") + (" (bf16)" if "bfloat16" in str(k.get("dtype")) else "")


def cham(a):
    from src import qa

    items = {it["id"]: it for it in cau_hoi()}
    ket = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.files]
    D = {}
    for che_do, nhan in CHE_DO.items():
        print(f"\n=== {nhan}")
        for k in ket:
            tl = k["tra_loi"].get(che_do)
            if not tl:
                continue
            ok = {i: bool(qa.is_match(x, items[i]["accept"], items[i]["type"])) for i, x in tl.items()}
            D[che_do, ten(k)] = ok
            loi = sum(x.startswith("<lỗi") or set(x) <= {"!"} for x in tl.values())
            print(f"{ten(k):<34} đúng {sum(ok.values()):>2}/{len(ok)} | nộp nguyên văn được {sum(bool(qa.strict_ok(x, items[i]['accept'], items[i]['type'])) for i, x in tl.items()):>2}"
                  f" | {k['giay'].get(che_do, 0):.1f} s/câu | VRAM {k['vram_gb']} GB" + (f" | HỎNG {loi} câu" if loi else ""))
        if a.goc:
            goc = next((v for (c, t), v in D.items() if c == che_do and t == a.goc), None)
            for (c, t), v in D.items():
                if goc and c == che_do and t != a.goc:
                    len_, xuong = sum(v[i] and not goc[i] for i in goc), sum(goc[i] and not v[i] for i in goc)
                    print(f"   {t} so với {a.goc}: thêm đúng {len_}, mất {xuong} (kiểm định dấu p = {dau(len_, xuong):.3f})")
    if a.chi_tiet:
        for i, it in items.items():
            print(f"\n{i} [{it['type']}] {it['question']} | đáp án: {it['answer']}")
            for k in ket:
                print("   ", f"{ten(k):<34}", " | ".join(f"{c}: {'✓' if D[c, ten(k)][i] else '✗'} {k['tra_loi'][c][i][:60]}" for c in CHE_DO if c in k["tra_loi"]))


def dau(a: int, b: int) -> float:
    """Kiểm định dấu hai phía: trong a + b câu đổi kết quả, lệch nhiều cỡ này do may rủi thì xác suất bao nhiêu."""
    from math import comb

    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="lenh", required=True)
    p = s.add_parser("viec")
    p.add_argument("--out", required=True)
    p.set_defaults(ham=viec)
    p = s.add_parser("hoi")
    p.add_argument("--viec", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--quant", default="")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    p.add_argument("--che-do", nargs="+", default=list(CHE_DO), choices=list(CHE_DO))
    p.add_argument("--out", required=True)
    p.set_defaults(ham=hoi)
    p = s.add_parser("cham")
    p.add_argument("files", nargs="+")
    p.add_argument("--goc", default="Qwen2.5-VL-3B-Instruct", help="model làm mốc so sánh")
    p.add_argument("--chi-tiet", action="store_true")
    p.set_defaults(ham=cham)
    a = ap.parse_args()
    a.ham(a)


if __name__ == "__main__":
    main()
