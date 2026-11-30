"""Giao diện tìm kiếm + nộp bài DRES.

    python app.py                      # mở http://127.0.0.1:7860
    python app.py --config config.yaml --port 7860 --share
"""
from __future__ import annotations

import argparse

import pandas as pd
import json
import re
import threading
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from src import chain
from src import translate as tr
from src.config import load_config
from src.dres import DRESClient, Formatter
from src.search import SearchEngine, add_person_scores

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--share", action="store_true", help="tạo link public của Gradio (dùng khi chạy trên Colab)")
args = ap.parse_args()

CFG = load_config(args.config)
tr.BACKEND = CFG.get("translate_backend", "auto")
ENGINE = SearchEngine(CFG)
FMT = Formatter(CFG["submission"])
D = CFG["dres"]
DRES = DRESClient(D.get("base_url", ""), D.get("session_id", ""), D.get("username", ""),
                  D.get("password", ""), D.get("verify_ssl", True))
VLM_CFG = CFG.get("vlm", {}) or {}
VLM = None
if VLM_CFG.get("enabled", False):
    from src.vlm import VLMAssistant

    VLM = VLMAssistant(VLM_CFG)
OBJECTS = None
if (Path(CFG["index_dir"]) / "people" / "people.csv").exists():
    from src.objects import ObjectIndex

    OBJECTS = ObjectIndex(CFG, ENGINE)
PEOPLE = None
if (Path(CFG["index_dir"]) / "people" / "people.csv").exists():
    try:
        from src.people import PeopleIndex

        PEOPLE = PeopleIndex(CFG, ENGINE)
    except Exception as e:
        print("[people] không nạp được chỉ mục người:", e)
THUMB_DIR = Path(CFG["index_dir"]) / "thumbs"
LOG_PATH = Path(CFG["index_dir"]) / "submissions.log"
from src.guard import SubmitGuard  # noqa: E402

# sổ ghi nộp bài: nên đặt trên Drive (notebook làm sẵn) để còn nguyên sau khi khởi động lại Colab
GUARD = SubmitGuard(DRES, CFG["submission"].get("ledger") or Path(CFG["index_dir"]) / "submissions.jsonl",
                    int(CFG["submission"].get("max_qa_words", 5)))
# nhật ký truy vấn (cạnh sổ ghi nộp bài, trên Drive): mỗi lần tìm + mỗi lần nộp, kèm hạng của ảnh đã nộp
# trong kết quả -> đối chiếu với CORRECT/WRONG của DRES = dữ liệu benchmark thật từ mỗi buổi luyện tập/thi
QLOG = Path(CFG["submission"].get("query_log") or GUARD.path.parent / "query_log.jsonl")
_LAST_SEARCH = {"ts": None}


def _qlog(rec: dict):
    """Ghi 1 dòng nhật ký; lỗi ghi file không bao giờ được làm hỏng việc tìm / nộp."""
    try:
        QLOG.parent.mkdir(parents=True, exist_ok=True)
        with open(QLOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}, ensure_ascii=False) + "\n")
    except Exception as e:
        print("[query_log]", e)


# ----------------------------------------------------------------- helpers
def thumb(row: int) -> str:
    rel = ENGINE.meta.relpath.iat[row]
    out = THUMB_DIR / (rel.rsplit(".", 1)[0] + ".jpg")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.jpg")
        with Image.open(ENGINE.path(row)) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384))
            im.save(tmp, quality=85)
        tmp.replace(out)  # ghi nguyên tử: 2 luồng cùng tạo 1 thumbnail không làm hỏng file
    return str(out)


def _pregen_thumbs():
    t0 = time.time()
    for r in range(ENGINE.N):
        try:
            thumb(r)
        except Exception as e:
            print("[thumb]", ENGINE.meta.relpath.iat[r], e)
    print(f"[thumb] xong {ENGINE.N} thumbnail ({time.time() - t0:.0f}s)")


def caption(row: int, score: float | None = None, extra: str = "") -> str:
    r = ENGINE.meta.iloc[row]
    s = f"{r.stem}" + (f" | {score:.2f}" if score is not None else "")
    return s + extra


def gallery_items(rows_scores):
    return [(thumb(r), caption(r, s)) for r, s in rows_scores]


def info_md(row: int) -> str:
    r = ENGINE.row_info(row)
    kis = FMT.kis_answer(r)
    return (f"**{r['stem']}** — giờ/video `{r['video']}`, frame `{r['frame']}`, batch `{r['batch']}`\n\n"
            f"Payload KIS: `{json.dumps(kis, ensure_ascii=False)}`")


def log_line(msg: str, log: str) -> str:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return line + "\n" + (log or "")


# ------------------------------------------------------------------ search
def _prep(vi: str, en: str, retranslate: bool) -> tuple[str, str, str]:
    """-> (vi, en hiển thị, en dùng cho model). Dịch hỏng thì model chỉ-tiếng-Anh bị bỏ qua."""
    if not CFG["translate"]:
        return vi, en or vi, en or vi
    if vi and (retranslate or not en):
        en, src = tr.translate(vi)
        if src == "lỗi":
            return vi, en, ""  # đừng đưa câu tiếng Việt cho model chỉ hiểu tiếng Anh
        return vi, en, en
    return vi, en, en


def _ranked(scores, k, mask, dedup, gap):
    """-> (rows, items). dedup: gom ảnh cùng sự kiện (±gap frame) — chỉ hiện ảnh điểm cao nhất, '+n' = số ảnh gộp."""
    if dedup:
        ev = ENGINE.topk_events(scores, int(k), mask, int(gap))
        return [r for r, _, _ in ev], [(thumb(r), caption(r, s, f" (+{n - 1})" if n > 1 else "")) for r, s, n in ev]
    rows = ENGINE.topk(scores, int(k), mask)
    return [r for r, _ in rows], gallery_items(rows)


def _is_chain(vi, next_vi) -> bool:
    """Tìm chuỗi nhiều sự kiện khi có ô 'SAU đó' hoặc ô truy vấn đánh số E1/E2…"""
    return bool((next_vi or "").strip()) or bool(re.search(r"^\s*E\s*2\b", vi or "", re.IGNORECASE | re.MULTILINE))


def _events(vi: str, next_vi: str) -> tuple[list[str], list[str]]:
    """-> (câu từng sự kiện, k-1 cụm từ nối). Ô truy vấn có E1/E2… thì đọc cả đề từ đó; ô 'SAU đó':
    mỗi dòng 1 sự kiện, cụm từ nối ở đầu dòng ('ngay sau đó, …', 'một lúc sau …') = khoảng cách."""
    first = [vi]
    if re.search(r"^\s*E\s*2\b", vi, re.IGNORECASE | re.MULTILINE):
        first, gaps = chain.parse_events(vi)
    else:
        gaps = []
    if next_vi:
        nxt, nxt_gaps = chain.parse_events(next_vi)
        p0, nxt[0] = chain.split_leading_gap_phrase(nxt[0])
        first, gaps = first + nxt, gaps + [p0] + nxt_gaps
    return first, gaps


def do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, retranslate):
    out = _do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, retranslate)
    en_out, _, rows, status = out
    if rows:
        _LAST_SEARCH["ts"] = time.time()
        _qlog({"kind": "search", "vi": (vi or "").strip(), "en": en_out, "next": (next_vi or "").strip(),
               "filter": {"videos": videos or "", "batches": batches or ""}, "dedup": bool(dedup),
               "retranslate": bool(retranslate), "top30": [ENGINE.meta.stem.iat[r] for r in rows[:30]],
               "status": status[:300]})
    return out


def _do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, retranslate):
    t0 = time.time()
    vi, en, next_vi = (vi or "").strip(), (en or "").strip(), (next_vi or "").strip()
    if not (vi or en):
        return en, [], [], "Nhập truy vấn trước đã."
    mask = ENGINE.mask(videos or "", batches or "")
    fallback = ""
    if _is_chain(vi, next_vi):
        try:
            return _chain_search(vi, en, next_vi, max_gap, mask, k, split, dedup, gap, retranslate, t0)
        except Exception as e:  # lưới an toàn: tìm chuỗi lỗi thì vẫn tìm được như 1 câu, app không đứng
            import traceback

            traceback.print_exc()
            fallback = f" ⚠️ Tìm chuỗi bị lỗi ({type(e).__name__}: {e}) → đã tìm như 1 câu, bỏ qua ô 'SAU đó'."
    vi, en_show, en_use = _prep(vi, en, retranslate)
    note = "" if (en_use or not CFG["translate"]) else " ⚠️ Dịch lỗi → chỉ dùng SigLIP2 với câu tiếng Việt; hãy tự gõ câu EN."
    sA = ENGINE.text_scores(vi, en_use, split)
    pw = float(CFG.get("search", {}).get("person_weight", 0) or 0)
    if pw and PEOPLE is not None:  # mặc định tắt (0); bật khi benchmark cho thấy có lợi
        try:
            sA = add_person_scores(sA, PEOPLE.frame_scores(vi, en_use, ENGINE.N), pw)
        except Exception as e:
            print("[person_weight]", e)
    rows, items = _ranked(sA, k, mask, dedup, gap)
    status = f"{len(rows)} {'sự kiện' if dedup else 'kết quả'} ({time.time() - t0:.2f}s)"
    return en_show, items, rows, status + note + fallback


def _chain_search(vi, en, next_vi, max_gap, mask, k, split, dedup, gap, retranslate, t0):
    try:
        texts, phrases = _events(vi, next_vi)
    except ValueError as e:  # đánh số E1/E2… sai -> báo để người dùng sửa, không tìm bừa
        return en, [], [], f"⚠️ {e}"
    scores, ens = [], []
    for i, t in enumerate(texts):
        # sự kiện 1 gõ bình thường (không đánh số) -> tôn trọng câu EN người dùng đã sửa
        single_first = i == 0 and texts[0] == vi
        _, e_show, e_use = _prep(t, en if single_first else "", retranslate if single_first else True)
        scores.append(ENGINE.text_scores(t, e_use, split))
        ens.append(e_show)
    bounds = [chain.translate_gap_phrase(p) if p else (0.0, float(max_gap)) for p in phrases]
    res = ENGINE.chain(scores, bounds, int(k), mask, dedup_gap=int(gap) if dedup else None)
    rows, items = [], []
    for ci, (rs, sc) in enumerate(res):
        for j, r in enumerate(rs):
            rows.append(r)
            items.append((thumb(r), f"#{ci + 1} E{j + 1} · {ENGINE.meta.stem.iat[r]}"
                                    + (f" | {sc:.2f}" if j == 0 else "")))
    gaps_txt = ", ".join(f"E{i + 1}→E{i + 2}: {int(lo)}–{int(hi)}" + (f" ('{p}')" if p else "")
                         for i, ((lo, hi), p) in enumerate(zip(bounds, phrases)))
    ev_txt = " | ".join(f"E{i + 1}: {e}" for i, e in enumerate(ens))
    status = (f"{len(res)} chuỗi {len(texts)} sự kiện ({time.time() - t0:.2f}s) — mỗi chuỗi hiện "
              f"{len(texts)} ảnh liền nhau, click ảnh nào cũng xem/nộp được. Khoảng cách (frame): {gaps_txt}. "
              f"{ev_txt}" + ("" if res else " — không có chuỗi nào: thử bỏ lọc giờ/batch, nới khoảng cách "
                                         "hoặc bớt 1 sự kiện."))
    return ens[0] if texts[0] == vi else en, items, rows, status


def do_similar(sel, videos, batches, k, dedup, gap):
    if sel is None:
        return [], [], "Chọn 1 ảnh trước."
    mask = ENGINE.mask(videos or "", batches or "")
    if dedup:  # bỏ chính sự kiện của ảnh đang chọn để thấy những lần xuất hiện KHÁC
        v, f = ENGINE.video[sel], ENGINE.frame[sel]
        far = ~((ENGINE.video == v) & (abs(ENGINE.frame - f) <= int(gap)))
        mask = far if mask is None else (mask & far)
    rows, items = _ranked(ENGINE.image_scores(sel), k, mask, dedup, gap)
    return items, rows, f"Ảnh giống {ENGINE.meta.stem.iat[sel]}" + (" (đã bỏ chính sự kiện đó)" if dedup else "")


def do_rerank(rows, vi, en, n, items_old, next_vi=""):
    """Kiểm chứng top-N bằng VLM (Yes/No từng ảnh) rồi xếp lại; phần sau top-N giữ nguyên."""
    if VLM is None:
        return gr.update(), rows, "VLM đang tắt (vlm.enabled: false)"
    if _is_chain(vi, next_vi):  # xếp lại từng ảnh sẽ phá thứ tự E1→E2… của chuỗi
        return gr.update(), rows, "Kiểm chứng VLM chưa hỗ trợ tìm chuỗi nhiều sự kiện — xoá ô 'SAU đó' để dùng."
    desc = (vi or "").strip() or (en or "").strip()
    if not rows or not desc:
        return gr.update(), rows, "Chưa có kết quả / truy vấn để kiểm chứng"
    n = min(int(n), len(rows))
    top = rows[:n]
    t0 = time.time()
    try:
        p = VLM.verify(desc, [ENGINE.path(r) for r in top])
    except Exception as e:
        return gr.update(), rows, f"⚠️ Lỗi VLM: {type(e).__name__}: {e}"
    order = sorted(range(n), key=lambda i: (-round(p[i], 2), i))  # hoà điểm -> giữ thứ tự tìm kiếm
    new_rows = [top[i] for i in order] + rows[n:]
    items = [(thumb(top[i]), f"VLM {p[i]:.2f} | {ENGINE.meta.stem.iat[top[i]]}") for i in order]
    items += [(thumb(r), caption(r)) for r in rows[n:]]
    n_yes = sum(x >= 0.5 for x in p)
    return items, new_rows, (f"✅ Đã kiểm chứng top-{n} bằng VLM ({time.time() - t0:.1f}s): {n_yes} ảnh VLM cho là khớp, "
                             f"xếp lên đầu. VLM có thể sai — vẫn tự xem ảnh trước khi nộp.")


def maybe_rerank(auto, rows, vi, en, n, items, next_vi=""):
    if not auto or VLM is None or _is_chain(vi, next_vi):
        return gr.update(), rows, gr.update()
    return do_rerank(rows, vi, en, n, items, next_vi)


def count_objects(sel, only, conf):
    if OBJECTS is None:
        return gr.update(), "Chưa có chỉ mục vật thể — chạy build_people.py (cell 4b) bản mới."
    if sel is None:
        return gr.update(), "Chọn 1 ảnh trước."
    path, counts = OBJECTS.annotate(int(sel), float(conf), only or "")
    if not counts:
        return path, "Không phát hiện được gì ở ngưỡng này."
    lines = " · ".join(f"**{n}** × {k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    warn = "" if OBJECTS.has_objects else " (chỉ có người — chạy lại cell 4b để có vật thể)"
    return path, (f"YOLO đếm được: {lines}{warn}. Đối chiếu từng khung trên ảnh: vật bị che có thể bị sót, "
                  f"vật nhỏ có thể bị nhầm.")


def select_row(row: int):
    nb = ENGINE.neighbors(row, 12)
    items = [(thumb(r), caption(r) + (" ◀" if r == row else "")) for r in nb]
    return row, ENGINE.path(row), info_md(row), items, nb


def on_select(rows, evt: gr.SelectData):
    if not rows or evt.index is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    return select_row(rows[evt.index])


# -------------------------------------------------------------------- DRES
def refresh_evals():
    try:
        evs = DRES.evaluations()
        choices = [(f"{e['name']} [{e.get('status', '')}] — {e['id'][:8]}", e["id"]) for e in evs]
        active = [c for c, e in zip(choices, evs) if e.get("status") == "ACTIVE"]
        val = (active or choices)[0][1] if choices else None
        return gr.update(choices=choices, value=val), f"Đã kết nối DRES: {len(choices)} evaluation"
    except Exception as e:
        return gr.update(), f"⚠️ Lỗi DRES: {e}"


def task_info(eval_id):
    if not eval_id:
        return "Chưa chọn evaluation"
    try:
        t = DRES.current_task(eval_id)
    except Exception as e:
        return f"⚠️ {e}"
    if not t:
        return "Không có task đang chạy"
    return f"Task hiện tại: **{t.get('name')}** — nhóm `{t.get('taskGroup')}`, loại `{t.get('taskType')}`"


def fetch_question(eval_id, cur_vi, cur_q):
    """Lấy câu hỏi đang hiện trên Viewer -> điền vào ô truy vấn + ô câu hỏi VLM."""
    if not eval_id:
        return cur_vi, cur_q, "Chưa chọn evaluation"
    try:
        text, t, why = DRES.task_text(eval_id)
    except Exception as e:
        return cur_vi, cur_q, f"⚠️ {e}"
    info = task_info(eval_id)
    if not text:
        return cur_vi, cur_q, info + f" — không lấy được câu hỏi ({why}), chép tay từ Viewer"
    return text, text, info


def _since_search():
    t = _LAST_SEARCH["ts"]
    return None if t is None else round(time.time() - t, 1)


def submit_kis(eval_id, sel, allowed, override, log, rows=None):
    if sel is None:
        return log_line("⚠️ Chọn 1 ảnh trước khi nộp", log)
    ans = FMT.kis_answer(ENGINE.row_info(sel))
    sent, msg = GUARD.submit(eval_id, ans, "kis", allowed=allowed, override=override)
    rows = list(rows or [])
    rank = (rows.index(sel) + 1) if sel in rows else None  # None = không nằm trong kết quả tìm
    # ảnh chọn từ dải frame lân cận: hạng của kết quả đầu tiên cùng sự kiện (cùng giờ, cách <= 30 frame)
    near = next((i + 1 for i, r in enumerate(rows) if ENGINE.video[r] == ENGINE.video[sel]
                 and abs(int(ENGINE.frame[r]) - int(ENGINE.frame[sel])) <= 30), None)
    _qlog({"kind": "submit_kis", "eval": eval_id, "stem": ENGINE.meta.stem.iat[sel], "sent": sent,
           "rank_in_results": rank, "event_rank": near, "sec_after_search": _since_search(),
           "result": msg[:300]})
    return log_line(msg, log)


def submit_qa(eval_id, answer, sel, allowed, override, log):
    if not (answer or "").strip():
        return log_line("⚠️ Nhập câu trả lời QA", log)
    ans = FMT.qa_answer(answer, ENGINE.row_info(sel) if sel is not None else None)
    sent, msg = GUARD.submit(eval_id, ans, "qa", allowed=allowed, override=override)
    _qlog({"kind": "submit_qa", "eval": eval_id, "answer": ans["text"], "sent": sent,
           "frame": None if sel is None else ENGINE.meta.stem.iat[sel], "sec_after_search": _since_search(),
           "result": msg[:300]})
    return log_line(msg, log)


# --------------------------------------------------------------------- VLM
def ask_vlm(question, sel, with_nb):
    if VLM is None:
        return "VLM đang tắt (vlm.enabled: false trong config)"
    if sel is None:
        return "Chọn 1 ảnh trước"
    rows = [sel]
    if with_nb:
        nb = ENGINE.neighbors(sel, 2)
        rows = nb  # ảnh đang chọn + 2 frame trước + 2 frame sau
    t0 = time.time()
    try:
        ans = VLM.ask(question, [ENGINE.path(r) for r in rows])
    except Exception as e:
        return f"⚠️ Lỗi VLM: {type(e).__name__}: {e}"
    print(f"[vlm] {time.time() - t0:.1f}s")
    return ans


# ------------------------------------------------------------------ PEOPLE
def _attr(attr_text):
    """Điểm thuộc tính (z) cho mọi người theo chữ người dùng gõ; None nếu để trống."""
    t = (attr_text or "").strip()
    if not t:
        return None, ""
    from src.vlm import _is_vietnamese

    if _is_vietnamese(t):
        vi = t if t.lower().startswith(("người", "nguoi")) else f"người {t}"
    else:  # gõ tiếng Anh
        vi = t if t.lower().startswith(("a person", "person", "a man", "a woman")) else f"a person {t}"
    vi, en_show, en_use = _prep(vi, "", True)
    return PEOPLE.attr_z(vi, en_use), en_show


def _p_select(pid: int, attr=None):
    """Chọn 1 người -> ảnh gốc khoanh đỏ ở tab Người + đặt làm ảnh đang chọn ở tab Tìm ảnh."""
    row = PEOPLE.row_of(pid)
    extra = f" · thuộc tính z = {attr[pid]:+.1f}" if attr is not None else ""
    return (pid, PEOPLE.boxed(pid), info_md(row) + f"\n\n🟥 Người được khoanh đỏ{extra}", *select_row(row))


def _cap(pid, attr, extra=""):
    return PEOPLE.caption(pid, (f" · {attr[pid]:+.1f}" if attr is not None else "") + extra)


def p_search(q):
    if PEOPLE is None:
        return [], "crops", [], "Chưa có chỉ mục người"
    vi, en_show, en_use = _prep((q or "").strip(), "", True)
    res = PEOPLE.text_search(vi, en_use, 96)
    return ([(PEOPLE.thumb(i), PEOPLE.caption(i)) for i, _ in res], "crops", [i for i, _ in res],
            f"{len(res)} người khớp nhất (EN: {en_show})")


def p_similar(pid):
    if PEOPLE is None or pid is None:
        return [], "crops", [], "Chọn 1 người trước"
    res = PEOPLE.similar(pid, 96)
    return ([(PEOPLE.thumb(i), PEOPLE.caption(i, f" · {s:.2f}")) for i, s in res], "crops", [i for i, _ in res],
            f"Những người trông giống người #{pid} (điểm càng cao càng giống — kiểm tra bằng mắt)")


def p_cluster(attr_text, thr, only_attr, auto, dist, min_size):
    if PEOPLE is None:
        return [], "clusters", [], "Chưa có chỉ mục người", None
    t0 = time.time()
    attr, attr_en = _attr(attr_text)
    groups, used, conflict = PEOPLE.cluster(0.0 if auto else float(dist), int(min_size), attr, float(thr),
                                            bool(only_attr))
    items = [(PEOPLE.thumb(g["rep"]), f"#{i + 1} · {g['size']} ảnh") for i, g in enumerate(groups)]
    flt = f", lọc theo thuộc tính \"{attr_en}\"" if attr is not None and only_attr else ""
    md = (f"**{len(groups)} nhóm**{flt} — ngưỡng {used:.3f}{' (tự chọn)' if auto else ''}, "
          f"{conflict:.1%} cặp người cùng khung hình bị gộp chung"
          f"{' ⚠️ cao → nhóm đang lẫn nhiều người, giảm ngưỡng' if conflict > 0.05 else ''} "
          f"({time.time() - t0:.1f}s). Số nhóm ≠ số người: điền bảng bên dưới để đếm.")
    table = pd.DataFrame({"Nhóm": [f"#{i + 1}" for i in range(len(groups))],
                          "Số ảnh": [g["size"] for g in groups],
                          "% có thuộc tính": [("" if g["attr_frac"] is None else f"{g['attr_frac']:.0%}")
                                              for g in groups],
                          "Người": ["" for _ in groups]})
    return items, "clusters", [g["members"] for g in groups], md, table


def p_count(table):
    """Đếm số nhãn người khác nhau trong cột 'Người' (bỏ trống và 'x')."""
    if table is None or len(table) == 0:
        return "Chưa có bảng — bấm 👥 Gom nhóm trước."
    labels = [str(v).strip().upper() for v in table["Người"].tolist()]
    done = sum(1 for v in labels if v)
    people = sorted({v for v in labels if v and v not in ("X", "NAN", "NONE")})
    return (f"### 👉 Đếm được **{len(people)} người** khác nhau: {', '.join(people) or '—'}\n"
            f"Đã điền {done}/{len(labels)} nhóm" + ("" if done == len(labels) else " — còn nhóm chưa điền!"))


def p_maxframes(attr_text, thr):
    if PEOPLE is None:
        return [], "frames", [], "Chưa có chỉ mục người"
    attr, attr_en = _attr(attr_text)
    res = PEOPLE.max_per_frame(attr, float(thr))
    what = f"người thấy rõ \"{attr_en}\"" if attr is not None else "người"
    items = [(thumb(r), f"{ENGINE.meta.stem.iat[r]} · {n} {'người' if attr is None else 'khớp'}") for r, n in res]
    md = (f"Khung hình có nhiều {what} nhất: **{res[0][1] if res else 0}** → số người ít nhất là chừng đó "
          f"(người quay lưng / bị che có thể không được tính — đếm lại bằng mắt trên ảnh lớn).")
    return items, "frames", [r for r, _ in res], md


def _members_view(mem, attr):
    mem = PEOPLE.order_members(mem)  # điển hình nhất trước, gom nhầm ở cuối
    gal = [(PEOPLE.thumb(i), _cap(i, attr)) for i in mem[:150]]
    return [gal, mem, *_p_select(mem[0], attr)]


def p_gallery_select(mode, items, attr_text, evt: gr.SelectData):
    keep = [gr.update()] * 2
    if not items or evt.index is None:
        return keep + [gr.update()] * 8
    it = items[evt.index]
    attr = _attr(attr_text)[0] if (attr_text or "").strip() else None
    if mode == "clusters":
        return _members_view(it, attr)
    if mode == "frames":
        row = int(it)
        return keep + [None, ENGINE.path(row), info_md(row), *select_row(row)]
    return keep + list(_p_select(int(it), attr))


def p_table_select(mode, items, attr_text, evt: gr.SelectData):
    if mode != "clusters" or not items or evt.index is None:
        return [gr.update()] * 10
    i = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    attr = _attr(attr_text)[0] if (attr_text or "").strip() else None
    return _members_view(items[i], attr)


def p_member_select(mem, evt: gr.SelectData):
    if not mem or evt.index is None:
        return [gr.update()] * 8
    return list(_p_select(int(mem[evt.index])))


# ---------------------------------------------------------------------- UI
with gr.Blocks(title="DRES Search") as demo:
    rows_state = gr.State([])
    nb_state = gr.State([])
    sel_state = gr.State(None)
    p_mode = gr.State("crops")
    p_items = gr.State([])
    p_mem = gr.State([])
    p_sel = gr.State(None)

    with gr.Row():
        eval_dd = gr.Dropdown(label="Evaluation", choices=[], scale=3)
        with gr.Column(scale=1):
            btn_refresh = gr.Button("🔄 Kết nối / làm mới")
            btn_fetch = gr.Button("📥 Lấy câu hỏi + Tìm", variant="primary")
        with gr.Column(scale=2):
            task_md = gr.Markdown("…")
            with gr.Row():
                allow_sub = gr.Checkbox(label="🔓 Tôi là người nộp bài của team",
                                        value=bool(CFG["submission"].get("allow_submit_default", False)))
                override = gr.Checkbox(label="Bỏ qua cảnh báo (nộp lại bài lỗi mạng / đáp án dài)", value=False)

    with gr.Tabs():
        with gr.Tab("🔎 Tìm ảnh"):
            with gr.Row():
                with gr.Column(scale=3):
                    q_vi = gr.Textbox(label="Truy vấn (tiếng Việt)", lines=3)
                    q_en = gr.Textbox(label="Câu tiếng Anh (tự dịch — sửa lại rồi bấm 'Tìm bằng câu EN')", lines=2)
                    with gr.Accordion("Nâng cao", open=False):
                        q_next = gr.Textbox(
                            label="Sự kiện xảy ra SAU đó (tuỳ chọn) — mỗi dòng 1 sự kiện, theo thứ tự thời gian",
                            placeholder="vd:\nngay sau đó, người đàn ông mở tủ lạnh\nmột lúc sau, hai người ngồi ăn ở bàn",
                            lines=3)
                        max_gap = gr.Number(label="Khoảng cách tối đa giữa 2 sự kiện khi dòng không mở đầu bằng "
                                                  "cụm từ nối (frame ≈ giây). Cụm từ: 'ngay sau đó' 0–10, "
                                                  "'rồi'/'sau đó' 0–60, 'một lúc sau'/'lát sau' 30–300", value=60)
                        with gr.Row():
                            f_video = gr.Textbox(label="Chỉ tìm trong giờ/video (vd: 10,13)")
                            f_batch = gr.Textbox(label="Chỉ tìm trong batch (vd: Batch3)")
                        split = gr.Checkbox(label="Tách câu dài thành nhiều câu rồi gộp", value=True)
                        with gr.Row():
                            dedup = gr.Checkbox(label="Gom ảnh cùng sự kiện (chỉ hiện ảnh tốt nhất mỗi sự kiện)",
                                                value=bool(CFG.get("search", {}).get("dedup", True)))
                            gap = gr.Number(label="Cửa sổ sự kiện (frame index ≈ giây)",
                                            value=int(CFG.get("search", {}).get("event_gap", 30)))
                    topk = gr.Slider(12, 300, value=96, step=12, label="Số kết quả")
                    with gr.Row():
                        btn_search = gr.Button("🔎 Tìm (dịch lại)", variant="primary")
                        btn_search_en = gr.Button("🔎 Tìm bằng câu EN hiện tại")
                    with gr.Row():
                        rr_n = gr.Slider(5, 60, value=20, step=5, label="Kiểm chứng top-N bằng VLM", scale=2)
                        btn_rr = gr.Button("✅ Kiểm chứng bằng VLM", scale=1)
                        rr_auto = gr.Checkbox(label="Tự kiểm chứng sau mỗi lần tìm", value=False, scale=1)
                    status = gr.Markdown()
                    gallery = gr.Gallery(label="Kết quả", columns=6, height=720, allow_preview=False)
                with gr.Column(scale=2):
                    big = gr.Image(label="Ảnh đang chọn", type="filepath", height=360)
                    info = gr.Markdown()
                    with gr.Row():
                        btn_sim = gr.Button("🧲 Tìm ảnh giống")
                        btn_kis = gr.Button("📤 Nộp KIS (ảnh này)", variant="stop")
                    with gr.Accordion("🔢 Đếm người & vật thể trong ảnh đang chọn (YOLO, có khung bằng chứng)", open=False):
                        with gr.Row():
                            obj_only = gr.Textbox(label="Chỉ đếm (tuỳ chọn, tên tiếng Anh, vd: person, cup, chair)",
                                                  scale=3)
                            obj_conf = gr.Slider(0.2, 0.8, value=0.35, step=0.05, label="Ngưỡng tin cậy", scale=2)
                        btn_obj = gr.Button("🔢 Đếm")
                        obj_md = gr.Markdown()
                    with gr.Accordion("🤖 Trợ lý QA (VLM gợi ý — tự kiểm tra trước khi nộp)", open=VLM is not None):
                        vlm_q = gr.Textbox(label="Câu hỏi cho VLM", lines=2)
                        with gr.Row():
                            vlm_nb = gr.Checkbox(label="Kèm 2 frame trước + 2 frame sau", value=False)
                            btn_vlm = gr.Button("🤖 Hỏi VLM về ảnh đang chọn")
                        with gr.Row():
                            vlm_out = gr.Textbox(label="Gợi ý của VLM", scale=3)
                            btn_use = gr.Button("⬇️ Dùng làm đáp án", scale=1)
                    with gr.Row():
                        qa_ans = gr.Textbox(label="Câu trả lời QA", scale=3)
                        btn_qa = gr.Button("📤 Nộp QA", variant="stop", scale=1)
                    nb_gallery = gr.Gallery(label="Các frame lân cận cùng video", columns=5, height=330,
                                            allow_preview=False)
                    log = gr.Textbox(label="Nhật ký nộp bài", lines=8)

        with gr.Tab("👥 Người (đếm / tìm theo người)"):
            if PEOPLE is None:
                gr.Markdown("Chưa có chỉ mục người. Chạy `python build_people.py` (Colab: cell 4b) rồi khởi động lại app.")
            with gr.Row():
                with gr.Column(scale=3):
                    with gr.Row():
                        p_q = gr.Textbox(label="Tìm 1 người theo mô tả (vd: đàn ông mặc áo sơ mi caro đỏ)", scale=4)
                        btn_ps = gr.Button("🔎 Tìm người", scale=1)
                    with gr.Accordion("Đếm số người khác nhau trong toàn bộ dữ liệu", open=True):
                        with gr.Row():
                            p_attr = gr.Textbox(label="Chỉ đếm người có thuộc tính (tuỳ chọn — để trống = mọi người)",
                                                placeholder="vd: đeo camera trên đầu · đeo kính · mặc tạp dề · đội mũ",
                                                scale=3)
                            p_only = gr.Checkbox(label="Bỏ nhóm không có thuộc tính", value=True, scale=1)
                        p_thr = gr.Slider(0.0, 3.0, value=1.0, step=0.1,
                                          label="Mức 'thấy rõ thuộc tính' (z) — cao = khắt khe hơn")
                        with gr.Row():
                            p_auto = gr.Checkbox(label="Tự chọn ngưỡng gom (khuyên dùng)", value=True)
                            p_dist = gr.Slider(0.01, 0.5, value=0.1, step=0.005,
                                               label="Ngưỡng gom thủ công (nhỏ = tách kỹ, lớn = gộp nhiều)")
                            p_min = gr.Slider(1, 50, value=20, step=1, label="Bỏ nhóm ít hơn N ảnh")
                        with gr.Row():
                            btn_pc = gr.Button("👥 Gom nhóm", variant="primary")
                            btn_pm = gr.Button("🖼️ Khung hình có nhiều người (khớp thuộc tính) nhất")
                    p_status = gr.Markdown()
                    with gr.Accordion("📝 Bảng đếm người — click 1 dòng để xem nhóm, gõ nhãn vào cột 'Người'",
                                      open=True):
                        gr.Markdown("Gõ **cùng 1 chữ** cho các nhóm là **cùng 1 người** (A, B, C…). "
                                    "Gõ **x** nếu nhóm lẫn lộn / không thuộc diện cần đếm. App tự đếm số chữ khác nhau.")
                        p_table = gr.Dataframe(headers=["Nhóm", "Số ảnh", "% có thuộc tính", "Người"],
                                               datatype=["str", "number", "str", "str"], interactive=True,
                                               max_height=420)
                        p_count_md = gr.Markdown()
                    p_gallery = gr.Gallery(label="Người / nhóm / khung hình", columns=8, height=560,
                                           allow_preview=False, object_fit="contain")
                with gr.Column(scale=2):
                    p_big = gr.Image(label="Ảnh gốc (người đang chọn được khoanh đỏ)", type="filepath",
                                     height=360)
                    p_info = gr.Markdown()
                    with gr.Row():
                        btn_psim = gr.Button("🧲 Người giống người này")
                        btn_pkis = gr.Button("📤 Nộp KIS (ảnh này)", variant="stop")
                    p_log = gr.Markdown()
                    p_members = gr.Gallery(label="Mọi ảnh của nhóm — giống đa số nhất ở đầu, ảnh gom nhầm ở cuối · click để xem ảnh gốc",
                                           columns=6, height=520, allow_preview=False, object_fit="contain")

    sel_outputs = [sel_state, big, info, nb_gallery, nb_state]
    search_inputs = [q_vi, q_en, q_next, max_gap, f_video, f_batch, topk, split, dedup, gap]
    search_outputs = [q_en, gallery, rows_state, status]
    rr_inputs = [rows_state, q_vi, q_en, rr_n, gallery, q_next]
    rr_outputs = [gallery, rows_state, status]
    btn_search.click(lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, [rr_auto] + rr_inputs, rr_outputs)
    q_vi.submit(lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, [rr_auto] + rr_inputs, rr_outputs)
    btn_search_en.click(lambda *a: do_search(*a, False), search_inputs, search_outputs).then(
        maybe_rerank, [rr_auto] + rr_inputs, rr_outputs)
    btn_rr.click(do_rerank, rr_inputs, rr_outputs)
    btn_obj.click(count_objects, [sel_state, obj_only, obj_conf], [big, obj_md])
    gallery.select(on_select, [rows_state], sel_outputs)
    nb_gallery.select(on_select, [nb_state], sel_outputs)
    btn_sim.click(do_similar, [sel_state, f_video, f_batch, topk, dedup, gap], [gallery, rows_state, status])
    btn_kis.click(submit_kis, [eval_dd, sel_state, allow_sub, override, log, rows_state], [log]).then(
        lambda: False, None, [override])
    btn_qa.click(submit_qa, [eval_dd, qa_ans, sel_state, allow_sub, override, log], [log]).then(
        lambda: False, None, [override])
    btn_vlm.click(ask_vlm, [vlm_q, sel_state, vlm_nb], [vlm_out])
    btn_use.click(lambda s: s, [vlm_out], [qa_ans])
    btn_refresh.click(refresh_evals, None, [eval_dd, task_md]).then(task_info, [eval_dd], [task_md])
    eval_dd.change(task_info, [eval_dd], [task_md])
    btn_fetch.click(fetch_question, [eval_dd, q_vi, vlm_q], [q_vi, vlm_q, task_md]).then(
        lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, [rr_auto] + rr_inputs, rr_outputs)

    p_list_out = [p_gallery, p_mode, p_items, p_status]
    p_sel_out = [p_sel, p_big, p_info] + sel_outputs
    btn_ps.click(p_search, [p_q], p_list_out)
    p_q.submit(p_search, [p_q], p_list_out)
    btn_psim.click(p_similar, [p_sel], p_list_out)
    btn_pc.click(p_cluster, [p_attr, p_thr, p_only, p_auto, p_dist, p_min], p_list_out + [p_table]).then(
        p_count, [p_table], [p_count_md])
    p_table.change(p_count, [p_table], [p_count_md])
    p_table.select(p_table_select, [p_mode, p_items, p_attr], [p_members, p_mem] + p_sel_out)
    btn_pm.click(p_maxframes, [p_attr, p_thr], p_list_out)
    p_gallery.select(p_gallery_select, [p_mode, p_items, p_attr], [p_members, p_mem] + p_sel_out)
    p_members.select(p_member_select, [p_mem], p_sel_out)
    btn_pkis.click(submit_kis, [eval_dd, sel_state, allow_sub, override, log], [log]).then(
        lambda l: (l or "").split("\n")[0], [log], [p_log])

if __name__ == "__main__":
    threading.Thread(target=_pregen_thumbs, daemon=True).start()
    if CFG["translate"] and tr.BACKEND in ("auto", "offline"):
        threading.Thread(target=tr.preload_offline, daemon=True).start()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                allowed_paths=[CFG["data_root"], CFG["index_dir"]])
