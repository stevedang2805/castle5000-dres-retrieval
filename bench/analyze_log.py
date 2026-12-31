"""Phân tích sau buổi luyện tập / thi: ghép nhật ký truy vấn (query_log.jsonl) với sổ ghi nộp bài
(submissions.jsonl) -> mỗi task: đã tìm gì, nộp ảnh nào, ảnh đó đứng thứ mấy, mất bao lâu, DRES chấm gì.
Bài KIS được DRES chấm CORRECT là đáp án THẬT (không do team tự đoán) -> xuất thành câu benchmark.

    python bench/analyze_log.py --log /content/drive/MyDrive/dres/query_log.jsonl \
                                --ledger /content/drive/MyDrive/dres/submissions.jsonl \
                                --export bench/from_dres.jsonl

Lưu ý: sổ ghi chỉ lưu kết quả lúc nộp. QA thường là INDETERMINATE (chờ trọng tài) và không tự cập nhật,
nên câu QA không được xuất tự động — xem Viewer rồi tự thêm vào bench/qa_set.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # Windows: in tiếng Việt ra file/pipe không bị UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8")

PREFIX = "day1_Kitchen_"


def _read(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def analyze(log: list[dict], ledger: list[dict]) -> tuple[list[dict], list[dict]]:
    """-> (một dòng cho mỗi lần nộp đã tới DRES, câu benchmark từ các bài KIS CORRECT)."""
    searches = sorted((r for r in log if r.get("kind") == "search"), key=lambda r: r["ts"])
    submits = [r for r in log if r.get("kind") in ("submit_kis", "submit_qa")]
    rows, bench = [], []
    for led in sorted(ledger, key=lambda r: r["ts"]):
        try:
            ans = json.loads(led["key"])
        except (ValueError, KeyError):
            continue
        stem = ans.get("mediaItemName", "")
        stem = stem[len(PREFIX):] if stem.startswith(PREFIX) else stem
        # nhật ký của chính lần nộp này: cùng evaluation, cùng ảnh / đáp án, gần thời điểm nhất
        same = [s for s in submits if s.get("eval") == led["eval"]
                and (s.get("stem") == stem if led["kind"] == "kis" else s.get("answer") == ans.get("text"))]
        sub = min(same, key=lambda s: abs((_t(s["ts"]) - _t(led["ts"])).total_seconds()), default=None)
        before = [s for s in searches if _t(s["ts"]) <= _t(led["ts"])]
        q = before[-1] if before else None
        rows.append({"ts": led["ts"], "task": led.get("task", ""), "loại": led["kind"],
                     "đáp án": stem or ans.get("text", ""), "kết quả": led.get("verdict") or led.get("outcome"),
                     "hạng ảnh": sub.get("rank_in_results") if sub else None,
                     "hạng sự kiện": sub.get("event_rank") if sub else None,
                     "giây từ lần tìm": sub.get("sec_after_search") if sub else None,
                     "câu tìm cuối": (q or {}).get("vi", "")})
        if led["kind"] == "kis" and led.get("verdict") == "CORRECT" and q and q.get("vi"):
            bench.append({"id": f"dres_{led.get('task', '')}_{stem}", "vi": q["vi"], "en": q.get("en", ""),
                          "targets": [stem], "batch": "", "labeled": f"DRES CORRECT {led['ts']}"})
    return rows, bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="query_log.jsonl")
    ap.add_argument("--ledger", required=True, help="submissions.jsonl")
    ap.add_argument("--export", default=None, help="ghi câu KIS đã được DRES chấm CORRECT ra file .jsonl")
    a = ap.parse_args()
    rows, bench = analyze(_read(a.log), _read(a.ledger))
    if not rows:
        sys.exit("Sổ ghi chưa có bài nào đã gửi.")
    for r in rows:
        print(" | ".join(f"{k}: {'-' if v is None else v}" for k, v in r.items()))
    kis = [r for r in rows if r["loại"] == "kis"]
    print(f"\n{len(rows)} lần nộp ({len(kis)} KIS). Kết quả: "
          + ", ".join(f"{v} {sum(1 for r in rows if r['kết quả'] == v)}" for v in sorted({str(r['kết quả']) for r in rows})))
    ranks = [r["hạng sự kiện"] for r in kis if r["hạng sự kiện"]]
    if ranks:
        print(f"KIS: ảnh nộp nằm ở hạng sự kiện trung vị {sorted(ranks)[len(ranks) // 2]} "
              f"({sum(x <= 10 for x in ranks)}/{len(ranks)} trong top-10)")
    if a.export:
        Path(a.export).write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bench), encoding="utf-8")
        print(f"Đã xuất {len(bench)} câu KIS có đáp án DRES xác nhận -> {a.export} "
              f"(câu tìm cuối trước lần nộp; nên đọc lại cho rõ nghĩa trước khi dùng làm benchmark)")


if __name__ == "__main__":
    main()
