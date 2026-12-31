"""Đọc file xuất evaluation của DRES (vd 'Thi Chinh Thuc.json') -> benchmark chính thức + phân tích kết quả thi.

    python bench/dres_export.py kis    "Thi Chinh Thuc.json"            # -> bench/kis_official.jsonl
    python bench/dres_export.py report "Thi Chinh Thuc.json" --team RongChoiw   # -> docs/ket_qua_thi.md
    python bench/dres_export.py log    "Thi Chinh Thuc.json" query_log.jsonl    # -> docs/phan_tich_log.md

Benchmark: mỗi câu KIS sinh 1 dòng cho mỗi mốc gợi ý của BTC (h1 = lúc 0 s, h2 = 50 s, … h6 = gợi ý đầy đủ lúc 250 s),
đáp án = mọi ảnh BTC chấp nhận (targets). Không có câu tiếng Anh viết tay -> benchmark.py dùng bản dịch tự động.
Phân tích chỉ ghi tên đội, không ghi tên thành viên.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # Windows: in tiếng Việt ra file/pipe không bị UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8")

PREFIX = "day1_Kitchen_"


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = d["template"]["tasks"]
    runs = collections.defaultdict(list)
    for r in d["tasks"]:
        runs[r["templateId"]].append(r)
    return d, tasks, runs


def stem(name: str) -> str:
    return name[len(PREFIX):] if name.startswith(PREFIX) else name


def hints(t):
    return [h.get("description") or "" for h in t["hints"] if h.get("type", "TEXT") == "TEXT"]


def submissions(t, runs):
    """-> {team: [(giây kể từ lúc bắt đầu, status, đáp án)]} (gộp mọi lần chạy của task)."""
    per = collections.defaultdict(list)
    for r in runs.get(t["id"], []):
        for s in r["submissions"]:
            for a in s["answers"]:
                ans = [stem(x["item"]["name"]) if x.get("item") else str(x.get("text")) for x in a["answers"]]
                per[s["teamName"]].append((round((s["timestamp"] - r["started"]) / 1000), a["status"], ", ".join(ans)))
    for v in per.values():
        v.sort()
    return per


def cmd_kis(args):
    _, tasks, _ = load(args.export)
    out = Path(args.out)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            if t["taskGroup"] != "KIS":
                continue
            tg = sorted({stem(x["item"]["name"]) for x in t["targets"] if x.get("item")})
            hs = hints(t)
            for i, h in enumerate(hs):
                if args.levels != "all" and f"h{i + 1}" not in args.levels.split(","):
                    continue
                f.write(json.dumps({"id": f"{t['name']}_h{i + 1}", "vi": h, "en": "", "targets": tg, "batch": "",
                                    "hint_sec": t["hints"][i].get("start"), "source": "BTC — Thi Chinh Thuc"},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"-> {out}: {n} câu (task KIS x mốc gợi ý {args.levels})")


def cmd_report(args):
    _, tasks, runs = load(args.export)
    me = args.team
    teams = set()
    per_task = []
    for t in tasks:
        sub = submissions(t, runs)
        teams |= set(sub)
        per_task.append((t, sub))

    # --- bảng xếp hạng (đếm đúng / sai — điểm số chính thức nằm trong file scores CSV)
    agg = {tm: collections.Counter() for tm in teams}
    for t, sub in per_task:
        for tm, v in sub.items():
            ok = any(s == "CORRECT" for _, s, _ in v)
            agg[tm][t["taskGroup"] + "_ok"] += ok
            agg[tm]["wrong"] += sum(s == "WRONG" for _, s, _ in v)
            if ok:
                agg[tm]["t_ok"] += next(sec for sec, s, _ in v if s == "CORRECT")
    L = ["# Kết quả thi chính thức — tự sinh bởi bench/dres_export.py", "",
         "## Bảng đúng/sai theo đội", "", "| Đội | KIS đúng | QA đúng | Lần nộp sai | TG trung bình tới đáp án đúng (s) |",
         "|---|---|---|---|---|"]
    for tm in sorted(teams, key=lambda x: (-(agg[x]["KIS_ok"] + agg[x]["QA_ok"]), agg[x]["wrong"])):
        c = agg[tm]
        nok = c["KIS_ok"] + c["QA_ok"]
        L.append(f"| {'**' + tm + '**' if tm == me else tm} | {c['KIS_ok']} | {c['QA_ok']} | {c['wrong']} | "
                 f"{c['t_ok'] / nok:.0f} |" if nok else f"| {tm} | 0 | 0 | {c['wrong']} | – |")

    # --- từng câu
    L += ["", f"## Từng câu — {me} so với các đội", "",
          "| Câu | Truy vấn gốc (BTC) | Đội đúng | Nhanh nhất | Trung vị | " + me + " | Lần sai |",
          "|---|---|---|---|---|---|---|"]
    detail = []
    for t, sub in per_task:
        oks = sorted((next(sec for sec, s, _ in v if s == "CORRECT"), tm)
                     for tm, v in sub.items() if any(s == "CORRECT" for _, s, _ in v))
        mine = sub.get(me, [])
        my_ok = next((sec for sec, s, _ in mine if s == "CORRECT"), None)
        nw = sum(s == "WRONG" for _, s, _ in mine)
        q = (t.get("comment") or "").split("|")[0].replace("Query:", "").replace("Answer:", "Đáp án:").strip()
        L.append(f"| {t['name']} | {q} | {len(oks)}/{len(teams)} | {oks[0][1] + ' ' + str(oks[0][0]) + 's' if oks else '–'} | "
                 f"{statistics.median(s for s, _ in oks):.0f}s | " if oks else f"| {t['name']} | {q} | 0/{len(teams)} | – | – | ")
        L[-1] += (f"✅ {my_ok}s | {nw} |" if my_ok is not None else ("❌ | " if mine else "— không nộp | ") + f"{nw} |")
        if mine:
            tg = sorted({stem(x["item"]["name"]) for x in t["targets"] if x.get("item")})
            detail.append((t, tg, mine))

    # --- các lần nộp của đội mình, kèm khoảng cách tới đáp án gần nhất (cùng giờ -> lệch bao nhiêu frame)
    L += ["", f"## Các lần nộp của {me}", "",
          "KIS: 'lệch' = cùng giờ với đáp án gần nhất thì lệch bao nhiêu frame (≈ giây); khác giờ thì ghi giờ đáp án.", ""]
    for t, tg, mine in detail:
        L.append(f"- **{t['name']}** (đáp án: {', '.join(tg[:6])}{' …' if len(tg) > 6 else ''}"
                 f"{'' if tg else (t.get('comment') or '').split('|')[0].strip()})")
        for sec, s, ans in mine:
            gap = ""
            if t["taskGroup"] == "KIS" and "_" in ans and tg:
                h, fr = ans.split("_")
                same = [int(x.split("_")[1]) for x in tg if x.split("_")[0] == h]
                gap = (f" — cùng giờ {h}, lệch {min(abs(int(fr) - y) for y in same)} frame" if same
                       else f" — sai giờ (đáp án ở giờ {', '.join(sorted({x.split('_')[0] for x in tg}))})")
            L.append(f"  - {sec}s: `{ans}` → {s}{gap}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}")


def _near(st, tg, gap):
    h, f = st.split("_")
    return any(t.split("_")[0] == h and abs(int(t.split("_")[1]) - int(f)) <= gap for t in tg)


def cmd_log(args):
    """Ghép query_log.jsonl (app) với đáp án BTC theo khung giờ từng task -> lúc thi ảnh đúng có hiện trong top-30 không."""
    import datetime as dt

    d, tasks, runs = load(args.export)
    T = {t["id"]: t for t in tasks}
    win = sorted((r["started"] / 1000, r["ended"] / 1000, T[r["templateId"]]) for r in d["tasks"])
    Q = [json.loads(l) for l in open(args.log, encoding="utf-8") if l.strip()]

    def ts(x):  # app ghi giờ UTC (Colab)
        return dt.datetime.strptime(x["ts"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()

    L = ["# Nhật ký lúc thi so với đáp án BTC — tự sinh bởi bench/dres_export.py log", "",
         f"Ảnh đúng 'cùng sự kiện' = cùng giờ, lệch ≤ {args.gap} frame. Chỉ tính các lần tìm trong tab KIS (top-30 được ghi lại).",
         "", "| Câu | Lần tìm | Ảnh đúng lần đầu vào top-30 | Hạng tốt nhất (ảnh / sự kiện) | Lần nộp (hạng ảnh nộp) | Kết quả | Nhóm lỗi |",
         "|---|---|---|---|---|---|---|"]
    stat = collections.Counter()
    for s, e, t in win:
        if t["taskGroup"] != "KIS":
            continue
        tg = [stem(x["item"]["name"]) for x in t["targets"] if x.get("item")]
        recs = [x for x in Q if s <= ts(x) <= e + 5]
        srch = [x for x in recs if x["kind"] == "search" and x.get("top30") is not None]
        best_ex, best_ev, first = None, None, None
        for x in srch:
            top = x["top30"]
            ex = next((i + 1 for i, st in enumerate(top) if st in tg), None)
            ev = next((i + 1 for i, st in enumerate(top) if _near(st, tg, args.gap)), None)
            if ex and (best_ex is None or ex < best_ex):
                best_ex = ex
            if ev and (best_ev is None or ev < best_ev):
                best_ev = ev
            if ev and first is None:
                first = (round(ts(x) - s), ev)
        subs = [x for x in recs if x["kind"] == "submit_kis" and x.get("sent")]
        ok = any("✅" in x["result"] for x in subs)
        if ok:
            grp = "đúng"
        elif best_ex and best_ex <= 5 or best_ev == 1:
            grp = "A. máy đã đưa ảnh đúng lên top-5 — người chọn sai / không nộp"
        elif best_ev:
            grp = "B. đúng sự kiện nhưng hạng thấp / lệch frame (đầu-cuối sự kiện)"
        else:
            grp = "C. máy không đưa ảnh đúng vào top-30"
        stat[grp.split(".")[0]] += 1
        first_s = f"{first[0]}s (hạng {first[1]})" if first else "–"
        subs_s = ", ".join(f"{x['stem']} ({x.get('rank_in_results') or '–'})" for x in subs) or "— không nộp"
        L.append(f"| {t['name']} | {len(srch)} | {first_s} | {best_ex or '–'} / {best_ev or '–'} | {subs_s} | "
                 f"{'✅' if ok else '❌'} | {grp} |")

    # --- thói quen dùng công cụ
    kis = [x for x in Q if x["kind"] == "search" and x.get("top30") is not None and any(s <= ts(x) <= e for s, e, _ in win)]
    blocked = [x for x in Q if x["kind"].startswith("submit") and not x.get("sent")
               and any(s <= ts(x) <= e for s, e, _ in win)]
    bad_tr = [x for x in kis if x.get("en") and x.get("vi") and
              (len(x["en"]) > 3 * len(x["vi"]) + 40 or x["en"].strip().lower() == x["vi"].strip().lower())]
    L += ["", "## Cách đội dùng hệ thống lúc thi", "",
          f"- Lần tìm tab KIS: {len(kis)}; dùng lọc giờ: {sum(bool((x.get('filter') or {}).get('videos')) for x in kis)}; "
          f"dùng tìm chuỗi 'SAU đó': {sum(bool(x.get('next')) for x in kis)}; "
          f"duyệt theo giờ: {sum(x.get('tab') == 'browse' for x in Q if any(s <= ts(x) <= e for s, e, _ in win))}.",
          f"- Lần bấm nộp bị chặn (chưa tick quyền nộp / chưa chọn evaluation / trùng): {len(blocked)} — "
          + ", ".join(f"{k} {v}" for k, v in collections.Counter(x['result'][:2] for x in blocked).most_common()),
          f"- Bản dịch hỏng (dài bất thường hoặc không dịch): {len(bad_tr)} — "
          + "; ".join(f"'{x['vi'][:30]}' → '{x['en'][:40]}'" for x in bad_tr[:6]),
          "", "Nhóm lỗi: " + ", ".join(f"{k}: {v}" for k, v in sorted(stat.items()))]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}")


def spearman(x, y):
    """Tương quan hạng; các giá trị bằng nhau nhận hạng trung bình."""
    import numpy as np
    import pandas as pd

    return float(np.corrcoef(pd.Series(x, dtype=float).rank(), pd.Series(y, dtype=float).rank())[0, 1])


def cmd_loss(args):
    """Ước lượng đội mất bao nhiêu điểm vì (1) nộp sai trước khi đúng, (2) máy đã đưa ảnh đúng lên top-K mà không nộp.

    Điểm tính bằng công thức của cuộc thi: max(0, 1000 − 500·t/T − 100·w), T = thời lượng câu; có đối chiếu với bảng điểm.
    (2) dùng nhật ký app: thời điểm SỚM NHẤT ảnh đúng (hoặc ảnh cùng sự kiện) đứng hạng ≤ K + độ trễ chọn ảnh trung vị của đội.
    """
    import csv
    import datetime as dt

    d, tasks, runs = load(args.export)
    T = {t["id"]: t for t in tasks}
    dur = {t["name"]: t["duration"] for t in tasks}
    sc = {}
    for r in csv.reader(open(args.scores, encoding="utf-8-sig")):
        try:
            sc[(r[1], r[3])] = float(r[4])
        except (IndexError, ValueError):
            pass
    teams = sorted({k[1] for k in sc})
    names = [t["name"] for t in tasks]

    def pred(name, sec, nw=0):
        return max(0.0, 1000 - 500 * sec / dur[name] - 100 * nw)

    # --- công thức có khớp bảng điểm không + mỗi đội: thời gian tới đáp án đúng, số câu KIS đúng, số lần sai
    gap_max, n_ok = 0.0, 0
    t_ok, kis_ok, wrong = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for t in tasks:
        per = collections.defaultdict(list)
        for r in runs.get(t["id"], []):
            for s in r["submissions"]:
                per[s["teamName"]] += [((s["timestamp"] - r["started"]) / 1000, a["status"]) for a in s["answers"]]
        for tm, v in per.items():
            v.sort()
            wrong[tm] += sum(s == "WRONG" for _, s in v)
            ok = next((sec for sec, s in v if s == "CORRECT"), None)
            if ok is None:
                continue
            t_ok[tm].append(ok)
            kis_ok[tm] += t["taskGroup"] == "KIS"
            if (t["name"], tm) in sc:
                n_ok += 1
                nw = sum(s == "WRONG" and sec < ok for sec, s in v)
                gap_max = max(gap_max, abs(pred(t["name"], ok, nw) - sc[(t["name"], tm)]))
    tb = [sum(sc.get((n, tm), 0) for n in names) for tm in teams]
    L = ["# Ước lượng điểm bị mất — tự sinh bởi bench/dres_export.py loss", "",
         "## Công thức chấm", "",
         "Công thức KIS của VBS (bài giảng Buổi 6) nhân 10: điểm = max(0, 1000 − 500·t/T − 100·w), "
         "t = giây tới đáp án đúng, T = thời lượng câu (KIS 300 s, QA 480 s), w = số lần sai trước khi đúng.", "",
         f"- Đối chiếu với bảng điểm DRES: {n_ok} lần trả lời đúng của {len(teams)} đội, lệch nhiều nhất {gap_max:.2f} điểm",
         "", f"## Thứ hạng phụ thuộc vào gì (tương quan hạng Spearman với điểm trung bình, {len(teams)} đội)", "",
         f"- Số câu KIS đúng: {spearman(tb, [kis_ok[a] for a in teams]):.2f}",
         f"- Số lần nộp sai: {spearman(tb, [wrong[a] for a in teams]):.2f}",
         f"- **Trung vị** thời gian tới đáp án đúng: {spearman(tb, [statistics.median(t_ok[a]) for a in teams]):.2f}"
         f" (nếu dùng trung bình thay cho trung vị: {spearman(tb, [statistics.mean(t_ok[a]) for a in teams]):.2f})"]

    me = args.team
    mine = {n: sc.get((n, me), 0.0) for n in names}
    base = sum(mine.values())
    new = dict(mine)
    rows = []
    # (1) bỏ các lần sai trước khi đúng
    for t in tasks:
        v = submissions(t, runs).get(me, [])
        ok = next((sec for sec, s, _ in v if s == "CORRECT"), None)
        nw = sum(1 for sec, s, _ in v if s == "WRONG" and ok is not None and sec <= ok)
        if ok is not None and nw:
            gain = pred(t["name"], ok) - pred(t["name"], ok, nw)
            new[t["name"]] += gain
            rows.append((t["name"], f"bỏ {nw} lần nộp sai trước khi đúng", gain))
    # (2) câu trượt nhưng nhật ký cho thấy ảnh đúng đã ở top-K
    if args.log:
        Q = [json.loads(l) for l in open(args.log, encoding="utf-8") if l.strip()]

        def ts(x):
            return dt.datetime.strptime(x["ts"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()

        lag = [x["sec_after_search"] for x in Q if x["kind"] == "submit_kis" and "✅" in x.get("result", "")
               and x.get("sec_after_search") is not None]
        lag = statistics.median(lag) if lag else 20.0
        L += ["", f"Độ trễ chọn ảnh của đội (trung vị, từ lúc tìm tới lúc nộp đúng): **{lag:.0f} s**, được cộng vào "
              "thời điểm ảnh đúng xuất hiện ở các mức (2) và (3)."]
        for r in d["tasks"]:
            t = T[r["templateId"]]
            if t["taskGroup"] != "KIS" or mine[t["name"]] > 0:
                continue
            s0, e0 = r["started"] / 1000, r["ended"] / 1000
            tg = [stem(x["item"]["name"]) for x in t["targets"] if x.get("item")]
            for kind, gap in (("exact", 0), ("event", args.gap)):
                hit = None
                for x in Q:
                    if x["kind"] == "search" and x.get("top30") and s0 <= ts(x) <= e0:
                        rk = next((i + 1 for i, st in enumerate(x["top30"]) if _near(st, tg, gap)), None)
                        if rk and rk <= args.k:
                            hit = (ts(x) - s0, rk)
                            break
                if hit and hit[0] + lag <= e0 - s0:
                    gain = pred(t["name"], hit[0] + lag)
                    what = ("ảnh đúng hạng" if kind == "exact" else "ảnh cùng sự kiện (cần tua tới frame BTC nhận) hạng")
                    rows.append((t["name"], f"{what} {hit[1]} lúc {hit[0]:.0f}s — nộp sau {lag:.0f}s chọn ảnh", gain, kind))
                    break
        for n, _, g, kind in [r for r in rows if len(r) == 4]:
            new[n] += g if kind == "exact" else 0

    def rank(total):
        others = sorted((sum(sc.get((n, tm), 0) for n in names) for tm in teams if tm != me), reverse=True)
        return 1 + sum(o > total for o in others)

    L += ["", f"## {me}: điểm có thể đạt nếu …", "", "| Câu | Thay đổi | + điểm |", "|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]:.0f} |" for r in rows]
    gain1 = sum(r[2] for r in rows if r[1].startswith("bỏ"))
    tot2 = sum(new.values())
    tot3 = tot2 + sum(r[2] for r in rows if len(r) == 4 and r[3] == "event")
    L += ["", f"- Thực tế: TB **{base / len(names):.1f}** — hạng **{rank(base)}/{len(teams)}**",
          f"- (1) Không nộp sai trước khi đúng: TB {(base + gain1) / len(names):.1f} — hạng {rank(base + gain1)}",
          f"- (1) + (2) nộp ngay khi đúng ảnh BTC nhận đã ở top-{args.k}: TB **{tot2 / len(names):.1f}** — hạng "
          f"**{rank(tot2)}**",
          f"- (1) + (2) + (3) có công cụ tua frame để từ ảnh cùng sự kiện tới đúng frame: TB {tot3 / len(names):.1f} — "
          f"hạng {rank(tot3)}",
          "", "_Ước lượng: giả sử các đội khác giữ nguyên điểm; 'cùng sự kiện' = cùng giờ, lệch ≤ "
          f"{args.gap} frame (DRES chấp nhận mọi ảnh BTC liệt kê cho sự kiện)._"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("kis")
    a.add_argument("export")
    a.add_argument("--out", default="bench/kis_official.jsonl")
    a.add_argument("--levels", default="all", help="all | vd h1,h3,h6")
    a.set_defaults(fn=cmd_kis)
    b = sp.add_parser("report")
    b.add_argument("export")
    b.add_argument("--team", default="RongChoiw")
    b.add_argument("--out", default="docs/ket_qua_thi.md")
    b.set_defaults(fn=cmd_report)
    c = sp.add_parser("log")
    c.add_argument("export")
    c.add_argument("log", help="query_log.jsonl của app")
    c.add_argument("--gap", type=int, default=40)
    c.add_argument("--out", default="docs/phan_tich_log.md")
    c.set_defaults(fn=cmd_log)
    e = sp.add_parser("loss")
    e.add_argument("export")
    e.add_argument("scores", help="file scores CSV xuất từ DRES")
    e.add_argument("--log", default=None, help="query_log.jsonl (tuỳ chọn) để tính câu 'máy đã tìm ra mà không nộp'")
    e.add_argument("--team", default="RongChoiw")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--gap", type=int, default=40)
    e.add_argument("--out", default="docs/diem_bi_mat.md")
    e.set_defaults(fn=cmd_loss)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
