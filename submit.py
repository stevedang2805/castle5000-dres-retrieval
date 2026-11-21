"""Nộp bài DRES từ dòng lệnh (hữu ích để thử định dạng trên evaluation test).

    python submit.py evals                                   # liệt kê evaluation + id
    python submit.py task  <eval_id>                         # task đang chạy
    python submit.py kis   <eval_id> 19_1394                 # nộp theo định dạng trong config
    python submit.py qa    <eval_id> "câu trả lời" [--frame 19_1394]
    python submit.py item  <eval_id> 19 1394000              # mediaItemName=19, start=end=1394000 ms
    python submit.py item  <eval_id> 19_1394                 # chỉ mediaItemName
    python submit.py raw   <eval_id> '{"mediaItemName":"19","start":1394000,"end":1394000}'
"""
from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.data import parse_name
from pathlib import Path

from src.dres import DRESClient, Formatter
from src.guard import SubmitGuard


def row_from_stem(stem: str) -> dict:
    video, frame = parse_name(stem)
    return {"stem": stem, "video": video, "frame": frame, "batch": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evals", "task", "kis", "qa", "item", "raw"])
    ap.add_argument("eval_id", nargs="?")
    ap.add_argument("value", nargs="*")
    ap.add_argument("--frame", default=None, help="frame kèm theo câu trả lời QA (vd 19_1394)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true",
                    help="bỏ qua cảnh báo (nộp lại bài lỗi mạng / đáp án dài) — vẫn chặn trùng, sai loại, task đã đúng")
    a = ap.parse_args()

    cfg = load_config(a.config)
    d = cfg["dres"]
    c = DRESClient(d["base_url"], d.get("session_id", ""), d.get("username", ""), d.get("password", ""),
                   d.get("verify_ssl", True))
    fmt = Formatter(cfg["submission"])

    if a.cmd == "evals":
        for e in c.evaluations():
            print(f"{e['id']}  {e['name']:<20} {e.get('status', '')}")
        return
    if not a.eval_id:
        raise SystemExit("Thiếu eval_id")
    if a.cmd == "task":
        print(json.dumps(c.current_task(a.eval_id), ensure_ascii=False, indent=2))
        return
    if not a.value:
        raise SystemExit("Thiếu giá trị cần nộp")
    v = a.value
    if a.cmd == "kis":
        ans = fmt.kis_answer(row_from_stem(v[0]))
    elif a.cmd == "qa":
        ans = fmt.qa_answer(" ".join(v), row_from_stem(a.frame) if a.frame else None)
    elif a.cmd == "item":
        ans = {"mediaItemName": v[0]}
        if len(v) > 1:
            ans["start"] = ans["end"] = int(v[1])
    else:
        ans = json.loads(" ".join(v))
    print("Gửi:", json.dumps(ans, ensure_ascii=False))
    guard = SubmitGuard(c, cfg["submission"].get("ledger") or Path(cfg["index_dir"]) / "submissions.jsonl",
                        int(cfg["submission"].get("max_qa_words", 5)))
    kind = "qa" if "text" in ans else "kis"
    print(guard.submit(a.eval_id, ans, kind, allowed=True, override=a.force)[1])


if __name__ == "__main__":
    main()
