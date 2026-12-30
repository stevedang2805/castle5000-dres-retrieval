"""Giao diện tìm kiếm + nộp bài DRES.

    python app.py                      # mở http://127.0.0.1:7860
    python app.py --config config.yaml --port 7860 --share
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import gradio as gr
from PIL import Image

from src import chain
from src import timeline as TL
from src import router as rt
from src import translate as tr
from src.config import load_config
from src.dres import DRESClient, Formatter
from src.qwen_vl import reorder
from src.search import SearchEngine, add_count_prior, add_person_scores
from src.timehint import day_part_choices, hour_label, hours_from_parts, mentioned_count, parse_count_range, parse_hours
from src.vlm import _is_vietnamese as _is_vi

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--share", action="store_true", help="tạo link public của Gradio (dùng khi chạy trên Colab)")
args = ap.parse_args()

CFG = load_config(args.config)
tr.BACKEND = CFG.get("translate_backend", "auto")
tr.OFFLINE_MODEL = CFG.get("translate_offline_model") or tr.OFFLINE_MODEL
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
RR_CFG = CFG.get("rerank", {}) or {}
RERANKER = None
if RR_CFG.get("enabled", False):  # xếp lại top-K bằng Qwen3-VL-Reranker (tuỳ chọn, cần GPU; nạp ở lần dùng đầu tiên)
    from src.qwen_vl import QwenReranker

    RERANKER = QwenReranker(RR_CFG)

    def _warm_reranker():  # nạp sẵn ở luồng phụ, để lần tìm đầu tiên lúc thi không phải chờ
        try:
            RERANKER.load()
        except Exception as e:
            print(f"[rerank] chưa nạp được ({type(e).__name__}: {e}) -> tìm kiếm vẫn chạy, chỉ không xếp lại")

    threading.Thread(target=_warm_reranker, daemon=True).start()
OBJECTS = None
try:  # có index/people (cell 4b) -> đọc sẵn; chưa có -> chế độ live (YOLO trên ảnh đang xem)
    from src.objects import ObjectIndex

    OBJECTS = ObjectIndex(CFG, ENGINE)
except Exception as e:
    print("[objects] không dùng được đếm YOLO:", e)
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
_SCORES: OrderedDict[tuple, list[float]] = OrderedDict()  # điểm của vài danh sách kết quả gần nhất (cho reranker trộn điểm)
# ảnh hạng 1 giữ nguyên qua 2 lần tìm liên tiếp -> gợi ý "nên nộp" (KIS02 lúc thi: hạng 1 từ giây 15 mà
# không ai nộp, mất ~950 điểm). Theo dõi toàn app (như _LAST_SEARCH) — đổi hẳn sang truy vấn khác vẫn có thể
# trùng ngẫu nhiên top-1, nhưng ảnh hưởng không lớn vì chỉ là một dòng gợi ý, không chặn gì.
_STABLE = {"row": None, "streak": 0}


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
        tmp = out.with_suffix(f".{threading.get_ident()}.tmp.jpg")  # mỗi luồng 1 file tạm riêng
        with Image.open(ENGINE.path(row)) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384))
            im.save(tmp, quality=85)
        try:
            tmp.replace(out)  # ghi nguyên tử: 2 luồng cùng tạo 1 thumbnail không làm hỏng file
        except PermissionError:  # Windows: luồng khác vừa tạo xong đúng file này và đang mở nó -> dùng luôn file đó
            tmp.unlink(missing_ok=True)
            if not out.exists():
                raise
    return str(out)


def _pregen_thumbs():
    t0 = time.time()
    for r in range(ENGINE.N):
        try:
            thumb(r)
        except Exception as e:
            print("[thumb]", ENGINE.meta.relpath.iat[r], e)
    print(f"[thumb] xong {ENGINE.N} thumbnail ({time.time() - t0:.0f}s)")


_PCNT = {"arr": None, "tried": False}


_RULES = {"tried": False, "obj": None}


def rule_boost():
    """Bộ chấm theo luật (src/rules.py RuleBoost) — chỉ nạp khi config search.rule_weights có trọng số khác 0."""
    if not _RULES["tried"]:
        _RULES["tried"] = True
        try:
            from src.rules import RuleBoost

            _RULES["obj"] = RuleBoost(CFG["index_dir"], ENGINE.N)
        except Exception as e:
            print("[rule_weights]", e)
    return _RULES["obj"]


def person_counts():
    """Số người YOLO đếm được trên mỗi ảnh (mảng N, conf 0.3) — None nếu chưa có chỉ mục người (cell 4b)."""
    if not _PCNT["tried"]:
        _PCNT["tried"] = True
        try:
            if OBJECTS is not None and not OBJECTS.live:
                arr = np.zeros(ENGINE.N, dtype=np.int16)
                t = QA.counts_table(OBJECTS.det, "person", 0.3)
                arr[t.index.to_numpy(dtype=int)] = t.to_numpy()
                _PCNT["arr"] = arr
        except Exception as e:
            print("[person_counts]", e)
    return _PCNT["arr"]


def caption(row: int, score: float | None = None, extra: str = "") -> str:
    r = ENGINE.meta.iloc[row]
    s = f"{r.stem}" + (f" | {score:.2f}" if score is not None else "")
    pc = person_counts()
    if pc is not None:  # số người máy đếm được — nhìn thumbnail là biết ngay ảnh 'đông người' (KIS02 '10 người')
        s += f" · {int(pc[row])}👤"
    return s + extra


def people_mask(text: str):
    """Ô 'Số người trong ảnh' -> mask các ảnh có số người máy đếm nằm trong khoảng; (mask|None, thông báo)."""
    rng = parse_count_range(text)
    if not (text or "").strip():
        return None, ""
    if rng is None:
        return None, f" ⚠️ Không hiểu '{text}' ở ô số người (vd: 10 · 8-12 · ≥8)."
    pc = person_counts()
    if pc is None:
        return None, " ⚠️ Chưa có chỉ mục người (cell 4b) nên chưa lọc được theo số người."
    return (pc >= rng[0]) & (pc <= rng[1]), f" 👤 Chỉ ảnh máy đếm {text.strip()} người."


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
    vi, en = QA.nfc(vi), QA.nfc(en)
    if not CFG["translate"]:
        return vi, en or vi, en or vi
    if vi and (retranslate or not en) and not _is_vi(vi):  # gõ thẳng tiếng Anh -> không cần dịch
        return vi, vi, vi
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


def _hour_hint(vi: str, next_vi: str, use: bool, day_parts=None):
    """Giờ đọc được từ câu (src/timehint.py) -> (danh sách giờ, cách dùng, ghi chú hiển thị).
    search.hour_hint trong config: số = cộng thêm bấy nhiêu điểm cho ảnh trong các giờ đó (mặc định 1.0),
    'filter' = chỉ tìm trong các giờ đó, 0 = tắt. Lúc thi 16/25 lần nộp KIS sai là sai giờ và không ai dùng ô lọc giờ.
    day_parts: buổi người dùng tự chọn (Sáng/Trưa/Chiều/Tối, chọn nhiều được) -> CHỈ tìm trong các giờ đó,
    và thay cho giờ tự đọc từ câu (người đã chọn thì tin người)."""
    picked = hours_from_parts(day_parts)
    if picked:
        names = ", ".join(str(p).split(" (")[0] for p in day_parts)
        return picked, "filter", f" 🕒 Chỉ tìm trong buổi **{names}** (giờ {hour_label(picked)})."
    mode = CFG.get("search", {}).get("hour_hint", 1.0)
    if not use or not mode:
        return [], None, ""
    hrs, found = parse_hours(f"{vi} {next_vi}")
    if not hrs:
        return [], None, ""
    how = "chỉ tìm trong" if mode == "filter" else "ưu tiên"
    return hrs, mode, (f" 🕒 Đọc được giờ **{hour_label(hrs)}** (từ '{found[0]}') → {how} các giờ đó "
                       f"(bỏ tick '🕒 Tự đọc giờ' để tắt).")


def do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, use_hours, people, fb_pos, fb_neg,
              day_parts, retranslate):
    out = _do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, use_hours, people, fb_pos,
                     fb_neg, retranslate, day_parts)
    en_out, items, rows, status = out
    if rows:
        _LAST_SEARCH["ts"] = time.time()
        if rows[0] == _STABLE["row"]:
            _STABLE["streak"] += 1
        else:
            _STABLE["row"], _STABLE["streak"] = rows[0], 1
        if _STABLE["streak"] >= 2:
            status += (f"\n\n⭐ **Ổn định** — ảnh hạng 1 ({ENGINE.meta.stem.iat[rows[0]]}) giữ nguyên qua "
                       f"{_STABLE['streak']} lần tìm liên tiếp → có thể đã đúng, cân nhắc nộp sớm.")
        _qlog({"kind": "search", "vi": (vi or "").strip(), "en": en_out, "next": (next_vi or "").strip(),
               "filter": {"videos": videos or "", "batches": batches or ""}, "dedup": bool(dedup),
               "retranslate": bool(retranslate), "top30": [ENGINE.meta.stem.iat[r] for r in rows[:30]],
               "hours": _hour_hint((vi or en or "").strip(), (next_vi or "").strip(), use_hours, day_parts)[0],
               "day_parts": list(day_parts or []),
               "router": rt.plan((vi or en or "").strip()).summary(),
               "people": (people or "").strip(),
               "feedback": {"pos": len(fb_pos or []), "neg": len(fb_neg or [])}, "status": status[:300]})
    else:
        _STABLE["row"], _STABLE["streak"] = None, 0
    return en_out, items, rows, status


def _do_search(vi, en, next_vi, max_gap, videos, batches, k, split, dedup, gap, use_hours, people, fb_pos, fb_neg,
               retranslate, day_parts=None):
    t0 = time.time()
    vi, en, next_vi = (vi or "").strip(), (en or "").strip(), (next_vi or "").strip()
    if not (vi or en):
        return en, [], [], "Nhập truy vấn trước đã."
    mask = ENGINE.mask(videos or "", batches or "")
    pm, pnote = people_mask(people)
    if pm is not None:
        mask = pm if mask is None else (mask & pm)
    hrs, hmode, hnote = _hour_hint(vi or en, next_vi, use_hours, day_parts)  # chỉ gõ câu EN thì đọc giờ từ câu EN
    n_say = mentioned_count(vi)
    if n_say and not (people or "").strip() and person_counts() is not None:
        pnote += (f" 💡 Câu nhắc {n_say} người → thử ô '👤 Số người' = {max(n_say - 3, 1)}-{n_say + 1} "
                  f"(máy đếm thường thiếu 1–3 người).")
    chaining = _is_chain(vi, next_vi)
    pnote += rt.plan(vi or en).notes(skip_chain=chaining)  # bộ điều phối mức 0: chỉ GỢI Ý (chuỗi / ảnh đầu-cuối / phủ định)
    fallback = ""
    if chaining:
        try:
            res = _chain_search(vi, en, next_vi, max_gap, mask, k, split, dedup, gap, retranslate, t0, hrs, hmode)
            return res[0], res[1], res[2], res[3] + hnote + pnote
        except Exception as e:  # lưới an toàn: tìm chuỗi lỗi thì vẫn tìm được như 1 câu, app không đứng
            import traceback

            traceback.print_exc()
            fallback = f" ⚠️ Tìm chuỗi bị lỗi ({type(e).__name__}: {e}) → đã tìm như 1 câu, bỏ qua ô 'SAU đó'."
    vi, en_show, en_use = _prep(vi, en, retranslate)
    note = "" if (en_use or not CFG["translate"]) else " ⚠️ Dịch lỗi → chỉ dùng SigLIP2 với câu tiếng Việt; hãy tự gõ câu EN."
    sA = ENGINE.text_scores(vi, en_use, split)
    sA, mask = ENGINE.apply_hours(sA, mask, hrs, hmode)
    pw = float(CFG.get("search", {}).get("person_weight", 0) or 0)
    if pw and PEOPLE is not None:  # mặc định tắt (0); bật khi benchmark cho thấy có lợi
        try:
            sA = add_person_scores(sA, PEOPLE.frame_scores(vi, en_use, ENGINE.N), pw)
        except Exception as e:
            print("[person_weight]", e)
    cw = float(CFG.get("search", {}).get("count_prior", 0) or 0)
    if cw and not (people or "").strip():  # câu nói 'n người' (n lớn) -> ưu tiên ảnh máy đếm gần n; mặc định tắt (0)
        lo, hi = (CFG.get("search", {}).get("count_window") or [3, 1])[:2]
        sA = add_count_prior(sA, person_counts(), n_say, cw, lo=int(lo), hi=int(hi))
    rw = {k: v for k, v in (CFG.get("search", {}).get("rule_weights") or {}).items() if v}
    rnote = ""
    if rw and rule_boost() is not None:  # luật: nam/nữ, màu áo, vật (COCO + YOLOE) — mặc định tắt ({})
        try:
            add, understood = rule_boost().scores(vi or "", rw)
            sA = sA + add
            rnote = f" 🧩 Luật hiểu được: {understood}." if understood else ""
        except Exception as e:
            print("[rule_weights]", e)
    sA = ENGINE.refine(sA, mask, gap=int(gap))  # PRF + làm mượt thời gian theo config (search.prf_weight / smooth_gamma), mặc định tắt
    fbw = float(CFG.get("search", {}).get("feedback_weight", 0) or 0)
    fnote = ""
    if fbw and (fb_pos or fb_neg):  # ảnh đã 👍/👎 (tab tìm KIS) -> cộng độ giống vào điểm chữ
        sA = sA + fbw * ENGINE.feedback_scores(fb_pos, fb_neg)
        fnote = f" 👍 Đã tính {len(fb_pos or [])} ảnh thích" + (f", 👎 {len(fb_neg or [])} ảnh loại" if fb_neg else "") + "."
    rows, items = _ranked(sA, k, mask, dedup, gap)
    _remember(rows, [float(sA[r]) for r in rows])
    status = f"{len(rows)} {'sự kiện' if dedup else 'kết quả'} ({time.time() - t0:.2f}s)"
    return en_show, items, rows, status + note + fallback + hnote + pnote + fnote + rnote


def _chain_search(vi, en, next_vi, max_gap, mask, k, split, dedup, gap, retranslate, t0, hrs=(), hmode=None):
    try:
        texts, phrases = _events(vi, next_vi)
    except ValueError as e:  # đánh số E1/E2… sai -> báo để người dùng sửa, không tìm bừa
        return en, [], [], f"⚠️ {e}"
    scores, ens = [], []
    for i, t in enumerate(texts):
        # sự kiện 1 gõ bình thường (không đánh số) -> tôn trọng câu EN người dùng đã sửa
        single_first = i == 0 and texts[0] == vi
        _, e_show, e_use = _prep(t, en if single_first else "", retranslate if single_first else True)
        sc_i = ENGINE.text_scores(t, e_use, split)
        sc_i, mask = ENGINE.apply_hours(sc_i, mask, hrs, hmode)  # giờ trong câu (thường ở sự kiện cuối) áp cho cả chuỗi
        scores.append(sc_i)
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


def browse_hour(hour, step, only_people):
    """Duyệt theo giờ: theo thứ tự thời gian, cứ `step` frame (≈ giây) lấy 1 ảnh — đường lui khi tìm bằng chữ không ra
    (không phụ thuộc model). Bấm ảnh -> frame lân cận / nộp KIS như kết quả tìm kiếm thường."""
    hour = str(hour or "").strip()
    if hour not in ENGINE.by_video:
        return [], [], "Chọn giờ: " + ", ".join(sorted(ENGINE.by_video))
    step = max(1, int(step or 30))
    cnt = None
    if only_people and OBJECTS is not None and not OBJECTS.live:
        cnt = QA.counts_table(OBJECTS.det, "person", 0.3)
    rows, last = [], None
    for r, f in zip(ENGINE.by_video[hour], ENGINE.frames_sorted[hour]):
        if cnt is not None and int(cnt.get(int(r), 0)) == 0:
            continue
        if last is None or f - last >= step:
            rows.append(int(r))
            last = f
    items = [(thumb(r), caption(r) + (f" · {int(cnt.get(r, 0))} người" if cnt is not None else "")) for r in rows]
    n_all = len(ENGINE.by_video[hour])
    note = "" if cnt is not None or not only_people else " (chưa có chỉ mục người — cell 4b — nên chưa bỏ được ảnh trống)"
    _LAST_SEARCH["ts"] = time.time()
    _qlog({"kind": "search", "tab": "browse", "vi": f"[duyệt giờ {hour}]", "en": "", "step": step,
           "only_people": bool(only_people)})
    return items, rows, (f"🕒 Giờ **{hour}**: {len(rows)} ảnh theo thứ tự thời gian, cách nhau ≥ {step} frame "
                         f"(giờ này có {n_all} ảnh){note}. Thấy cảnh gần đúng → bấm ảnh, xem frame lân cận.")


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


def _remember(rows, scores):
    """Giữ điểm tìm kiếm của 16 danh sách gần nhất, để reranker trộn điểm."""
    _SCORES[tuple(rows)] = scores
    while len(_SCORES) > 16:
        _SCORES.popitem(last=False)


def rerank_rows(rows, desc, n):
    """Xếp lại top-n: trộn điểm tìm kiếm với điểm reranker (src/qwen_vl.reorder). -> (rows mới, điểm reranker theo thứ tự mới).
    Không còn điểm tìm kiếm (danh sách quá cũ) thì dùng hạng thay điểm."""
    old = _SCORES.get(tuple(rows)) or [float(-i) for i in range(len(rows))]
    p = RERANKER.score(desc, [ENGINE.path(r) for r in rows[:n]])
    rows, old, p = reorder(list(rows), list(old), p, RERANKER.beta, RERANKER.logit)
    _remember(rows, old)
    return rows, p


def do_rerank(rows, vi, en, n, items_old, next_vi=""):
    """Xếp lại top-N: có reranker (rerank.enabled) thì dùng reranker, không thì kiểm chứng Yes/No bằng VLM."""
    if RERANKER is not None:
        desc = (vi or "").strip() or (en or "").strip()
        if _is_chain(vi, next_vi):  # xếp lại từng ảnh sẽ phá thứ tự E1→E2… của chuỗi
            return gr.update(), rows, "Reranker chưa hỗ trợ tìm chuỗi nhiều sự kiện — xoá ô 'SAU đó' để dùng."
        if not rows or not desc:
            return gr.update(), rows, "Chưa có kết quả / truy vấn để xếp lại"
        t0, n = time.time(), min(int(n), len(rows))
        try:
            new_rows, p = rerank_rows(rows, desc, n)
        except Exception as e:  # lỗi thì giữ nguyên kết quả tìm kiếm, app vẫn dùng được
            return gr.update(), rows, f"⚠️ Reranker lỗi, giữ thứ tự cũ: {type(e).__name__}: {e}"
        items = [(thumb(r), f"xếp lại {s:.2f} | {ENGINE.meta.stem.iat[r]}") for r, s in zip(new_rows, p)]
        items += [(thumb(r), caption(r)) for r in new_rows[n:]]
        moved = "" if new_rows[0] == rows[0] else f" Hạng 1 đổi: {ENGINE.meta.stem.iat[rows[0]]} → **{ENGINE.meta.stem.iat[new_rows[0]]}**."
        return items, new_rows, f"🔁 Đã xếp lại top-{n} bằng reranker ({time.time() - t0:.1f}s).{moved}"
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


def maybe_rerank(auto, rows, vi, en, n, items, next_vi="", prev="", fb_pos=None):
    if not auto or (VLM is None and RERANKER is None) or not rows or _is_chain(vi, next_vi):
        return gr.update(), rows, gr.update()
    if RERANKER is not None and fb_pos:  # reranker không biết ảnh 👍, xếp lại tiếp thì MRR tụt 0,67 -> 0,37 (bench/final_table.py)
        return gr.update(), rows, f"{prev}\n\n👍 Đang ưu tiên ảnh giống ảnh bạn đã 👍 nên không tự xếp lại (muốn thì bấm '🔁 Xếp lại')."
    items, rows, msg = do_rerank(rows, vi, en, n, items, next_vi)
    return items, rows, f"{prev}\n\n{msg}" if prev else msg  # giữ lại ghi chú của lần tìm (giờ đọc được, số người…)


N_SEL = 6  # số output của select_row: sel_state, big, info, nb_gallery, nb_state, scrub


def select_row(row: int):
    nb = ENGINE.neighbors(row, 12)
    items = [(thumb(r), caption(r) + (" ◀" if r == row else "")) for r in nb]
    n = len(ENGINE.by_video[ENGINE.video[row]])
    scrub = gr.update(minimum=0, maximum=max(n - 1, 1), value=int(ENGINE.pos_in_video[row]),
                      label=f"Tua trong giờ {ENGINE.video[row]} — ảnh {int(ENGINE.pos_in_video[row]) + 1}/{n} "
                            f"(kéo rồi thả)")
    return row, ENGINE.path(row), info_md(row), items, nb, scrub


def update_timeline(rows):
    """Dải thời gian top-60 kết quả theo giờ (src/timeline.py) — chỉ hiển thị, không đổi xếp hạng."""
    try:
        return TL.timeline_svg(ENGINE.video, ENGINE.frame, ENGINE.meta.stem.to_numpy(), ENGINE.frames_sorted, rows or [])
    except Exception as e:  # không để lỗi vẽ làm hỏng lượt tìm
        return f"<small>(không vẽ được dải thời gian: {e})</small>"


def on_select(rows, evt: gr.SelectData):
    if not rows or evt.index is None:
        return [gr.update()] * N_SEL
    return select_row(rows[evt.index])


# ---- tua frame: lúc thi chỉ có dải ±12 ảnh quanh ảnh đang chọn -> không với tới ảnh trước/sau xa hơn (KIS13, 15)
def nav(sel, delta):
    """Dịch `delta` ảnh trong cùng giờ (ảnh liền kề theo thứ tự thời gian)."""
    if sel is None:
        return [gr.update()] * N_SEL
    ids = ENGINE.by_video[ENGINE.video[sel]]
    p = min(max(int(ENGINE.pos_in_video[sel]) + int(delta), 0), len(ids) - 1)
    return select_row(int(ids[p]))


def scrub_to(sel, pos):
    """Kéo thanh tua tới vị trí `pos` (thứ tự ảnh trong giờ)."""
    if sel is None or pos is None:
        return [gr.update()] * N_SEL
    ids = ENGINE.by_video[ENGINE.video[sel]]
    p = min(max(int(pos), 0), len(ids) - 1)
    if int(ids[p]) == sel:
        return [gr.update()] * N_SEL
    return select_row(int(ids[p]))


# ---- phản hồi 👍/👎 (relevance feedback DO NGƯỜI chọn, ENGINE.feedback_scores)
# Mô phỏng trên đề thi thật (docs/ket_qua_ablation.md): 1 lần 👍 ảnh cùng cảnh -> top-5 36% → 52%, số câu KIS
# vào top-5 ở 1 mốc gợi ý 8 → 11/16. Khác nút 'Tìm ảnh giống' (bỏ hẳn câu chữ) ở chỗ GIỮ câu chữ + cộng dồn
# nhiều lần 👍/👎 + xoá được từng ảnh nếu bấm nhầm.
def fb_items(pos, neg):
    return [(thumb(r), f"👍 {ENGINE.meta.stem.iat[r]}") for r in (pos or [])] + \
           [(thumb(r), f"👎 {ENGINE.meta.stem.iat[r]}") for r in (neg or [])]


def fb_note(pos, neg):
    if not pos and not neg:
        return "Chưa có ảnh nào — chọn 1 ảnh (gallery/frame lân cận) rồi bấm 👍/👎."
    return f"👍 {len(pos or [])} ảnh thích · 👎 {len(neg or [])} ảnh loại — lần 🔎 Tìm tiếp theo sẽ tự tính các ảnh này."


def fb_toggle(sel, pos, neg, like: bool):
    """Bấm 👍/👎 ảnh đang chọn: thêm vào danh sách tương ứng (gỡ khỏi danh sách kia nếu có); bấm lại = gỡ ra."""
    if sel is None:
        return gr.update(), pos, neg, "Chọn 1 ảnh trước (gallery hoặc frame lân cận)."
    pos, neg = list(pos or []), list(neg or [])
    tgt, other = (pos, neg) if like else (neg, pos)
    if sel in other:
        other.remove(sel)
    if sel in tgt:
        tgt.remove(sel)
    else:
        tgt.append(sel)
    pos, neg = (tgt, other) if like else (other, tgt)
    return fb_items(pos, neg), pos, neg, fb_note(pos, neg)


def fb_gallery_select(pos, neg, evt: gr.SelectData):
    """Bấm vào 1 ảnh trong hàng 👍/👎 -> gỡ ảnh đó ra (sửa lỗi bấm nhầm)."""
    if evt.index is None:
        return gr.update(), pos, neg, fb_note(pos, neg)
    pos, neg = list(pos or []), list(neg or [])
    i = evt.index
    if i < len(pos):
        pos.pop(i)
    elif i - len(pos) < len(neg):
        neg.pop(i - len(pos))
    return fb_items(pos, neg), pos, neg, fb_note(pos, neg)


def fb_clear():
    return [], [], [], fb_note([], [])


def append_hint(vi, hint):
    """Ô '➕ Gợi ý mới': dán câu BTC vừa lộ thêm -> nối vào câu đang gõ (đề thi lộ dần qua 6 mốc, 0/50/…/250s)."""
    hint = (hint or "").strip()
    if not hint:
        return gr.update(), ""
    vi = (vi or "").strip()
    return (f"{vi} {hint}".strip() if vi else hint), ""


def apply_chain_plan(vi, next_vi):
    """Nút '🔗 Tìm chuỗi theo gợi ý': tách câu đang gõ thành chuỗi sự kiện (src/router.py, luật mức 0) và điền sẵn 2 ô
    (sự kiện 1 vào ô truy vấn, các sự kiện sau vào ô 'SAU đó'); rồi app tìm luôn. Không phải chuỗi / ô 'SAU đó' đã có
    nội dung (người dùng tự chia) thì giữ nguyên."""
    if (next_vi or "").strip():
        return gr.update(), gr.update()
    pl = rt.plan(vi or "")
    if not pl.is_chain:
        return gr.update(), gr.update()
    first, rest = pl.chain_boxes()
    return first, rest


def jump_extent(sel, vi, en, margin, which):
    """Nhảy tới ảnh ĐẦU / CUỐI của đoạn liền kề còn khớp truy vấn (hoặc còn giống ảnh đang chọn nếu chưa gõ gì):
    'ảnh đầu tiên trên bàn trà', 'tấm cuối cùng còn đĩa cheese'."""
    if sel is None:
        return [gr.update()] * N_SEL
    vi, en = (vi or "").strip(), (en or "").strip()
    if vi or en:
        _, _, en_use = _prep(vi, en, False)
        sc, basis = ENGINE.text_scores(vi, en_use, True), "truy vấn"
    else:
        sc, basis = ENGINE.image_scores(sel), "ảnh đang chọn"
    first, last = ENGINE.extent(sc, sel, float(margin or 1.0))
    row = first if which == "start" else last
    out = list(select_row(row))
    n_run = int(ENGINE.pos_in_video[last] - ENGINE.pos_in_video[first]) + 1
    out[2] = (info_md(row) + f"\n\n↔ Đoạn còn khớp {basis} (độ rộng {float(margin or 1.0):g}): "
              f"**{ENGINE.meta.stem.iat[first]} → {ENGINE.meta.stem.iat[last]}** ({n_run} ảnh) — "
              f"đang ở {'ĐẦU' if which == 'start' else 'CUỐI'} đoạn. Không khớp ý? Chỉnh 'Độ rộng đoạn khớp' rồi bấm lại.")
    return tuple(out)


# phím ← → (Shift = ±10) bấm hộ các nút tua, L/K bấm hộ 👍/👎 — chỉ khi con trỏ không nằm trong ô nhập chữ
NAV_KEYS_JS = """() => {
  if (window.__navKeys) return; window.__navKeys = true;
  document.addEventListener('keydown', (e) => {
    const t = e.target, tag = (t && t.tagName || '').toLowerCase();
    if (tag === 'textarea' || (tag === 'input' && t.type !== 'checkbox') || (t && t.isContentEditable)) return;
    let id = null;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      const d = (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1);
      id = 'nav_' + (d > 0 ? 'p' : 'm') + Math.abs(d);
    } else if (e.key === 'l' || e.key === 'L') { id = 'fb_like'; }
    else if (e.key === 'k' || e.key === 'K') { id = 'fb_dislike'; }
    else { return; }
    const b = document.getElementById(id);
    if (b && b.offsetParent !== null) { e.preventDefault(); b.click(); }
  });
}"""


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


def perm_banner(allowed):
    return ("" if allowed else "🔒 **Máy này CHỈ XEM** — chưa bật quyền nộp. Chỉ máy của người nộp bài tick "
            "'🔓 Tôi là người nộp bài' (các nút 📤 sẽ không gửi gì).")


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
        return keep + [gr.update()] * (3 + N_SEL)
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
        return [gr.update()] * (5 + N_SEL)
    i = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    attr = _attr(attr_text)[0] if (attr_text or "").strip() else None
    return _members_view(items[i], attr)


def p_member_select(mem, evt: gr.SelectData):
    if not mem or evt.index is None:
        return [gr.update()] * (3 + N_SEL)
    return list(_p_select(int(mem[evt.index])))


# ---------------------------------------------------------------------- QA
from src import qa as QA  # noqa: E402
from src.guard import normalize_qa  # noqa: E402

QA_CLASSES = ["person"]
if OBJECTS is not None and OBJECTS.live:
    from src.objects import COCO

    QA_CLASSES += COCO[1:]
elif OBJECTS is not None and len(OBJECTS.det):
    QA_CLASSES += [n for n in OBJECTS.det.name.value_counts().index if n != "person"]
LIVE_NOTE = ("Chưa chạy cell 4b nên YOLO chỉ chạy trên ảnh bạn bấm vào (+ khung lân cận). "
             "Muốn xếp hạng toàn bộ dữ liệu thì chạy cell 4b (có thể thêm --skip-embed cho nhanh).")


def _det():
    return OBJECTS.det if OBJECTS is not None else None


# model cần GPU (Qwen embedding) chỉ dùng cho KIS: tab QA đã đo bằng 2 model CLIP, và để dành VRAM cho VLM (src/gpu.py)
GPU_KEYS = {m["key"] for m in ENGINE.models if m.get("pretrained") == "hf"}


def qa_prepare(question):
    """Câu hỏi -> (loại + mẹo, mô tả cảnh tự tách để tìm ảnh)."""
    q = (question or "").strip()
    if not q:
        return "", ""
    t, hint = QA.classify(q)
    return f"**Loại câu hỏi:** {QA.LABEL[t]} — {hint}", QA.scene_query(q)


def _qa_caption(row, cls, conf, score=None, extra=""):
    if cls and _det() is not None and OBJECTS.known(row):  # số lượng đặt ĐẦU chú thích để không bị cắt
        return f"{QA.count_in_row(_det(), row, cls, conf)} {cls} · " + caption(row, score, extra)
    return caption(row, score, extra)


def qa_search(scene, hours, cls, conf, dedup, gap):
    t0 = time.time()
    scene = (scene or "").strip()
    if not scene:
        return [], [], "Nhập mô tả cảnh (hoặc bấm 📈 để xếp ảnh theo số lượng)."
    vi, en_show, en_use = _prep(scene, "", True)
    mask = ENGINE.mask(hours or "", "")
    s = ENGINE.text_scores(vi, en_use, True, skip=GPU_KEYS)
    if dedup:
        ev = ENGINE.topk_events(s, 60, mask, int(gap))
        rows = [r for r, _, _ in ev]
        items = [(thumb(r), _qa_caption(r, cls, conf, sc, f" (+{n - 1})" if n > 1 else "")) for r, sc, n in ev]
    else:
        res = ENGINE.topk(s, 60, mask)
        rows = [r for r, _ in res]
        items = [(thumb(r), _qa_caption(r, cls, conf, sc)) for r, sc in res]
    note = "" if (en_use or not CFG["translate"]) else " ⚠️ dịch lỗi"
    return items, rows, f"{len(rows)} cảnh khớp nhất ({time.time() - t0:.2f}s) · EN: {en_show}{note}"


def qa_crowded(cls, conf, scope, hours, rows, dedup, gap):
    """Xếp ảnh theo số lượng 'cls' (YOLO) — toàn bộ dữ liệu / trong kết quả tìm cảnh / trong giờ đã lọc."""
    if _det() is None:
        return [], [], "Chưa có chỉ mục YOLO — chạy build_people.py (Colab: cell 4b)."
    cls = (cls or "person").strip()
    allowed = None
    t0, n_new = time.time(), 0
    if scope == "Trong kết quả tìm cảnh":
        if not rows:
            return [], [], "Chưa có kết quả tìm cảnh — bấm 🔎 Tìm cảnh trước, hoặc chọn phạm vi khác."
        allowed = list(rows)
    elif scope == "Trong giờ đã lọc" and (hours or "").strip():
        m = ENGINE.mask(hours, "")
        allowed = [i for i in range(ENGINE.N) if m[i]]
    if OBJECTS.live:
        if allowed is None:
            return [], [], "📈 trên TOÀN BỘ dữ liệu cần cell 4b. Hiện chỉ xếp được *Trong kết quả tìm cảnh* hoặc " \
                           "*Trong giờ đã lọc* (máy chạy YOLO ngay trên các ảnh đó; cả 1 giờ ~370 ảnh sẽ mất một lúc). " + LIVE_NOTE
        n_new = sum(1 for r in allowed if not OBJECTS.known(r))
        OBJECTS.ensure(allowed)
    ranked = QA.most_crowded(_det(), cls, float(conf), allowed, top=2000)
    if not ranked:
        return [], [], f"Không có ảnh nào có '{cls}' ở ngưỡng {conf:.2f}."
    if dedup:  # mỗi sự kiện chỉ giữ ảnh có số lượng cao nhất -> thấy các KHOẢNH KHẮC khác nhau
        kept = []
        for r, n in ranked:
            if all(not (ENGINE.video[r] == ENGINE.video[k] and abs(ENGINE.frame[r] - ENGINE.frame[k]) <= int(gap))
                   for k, _ in kept):
                kept.append((r, n))
            if len(kept) >= 60:
                break
        ranked = kept
    ranked = ranked[:60]
    top = ranked[0][1]
    n_top = sum(1 for _, n in ranked if n == top)
    items = [(thumb(r), f"{n} {cls} · {ENGINE.meta.stem.iat[r]}") for r, n in ranked]
    where = {"Toàn bộ dữ liệu": "toàn bộ dữ liệu", "Trong kết quả tìm cảnh": "các cảnh vừa tìm"}.get(
        scope, f"giờ {hours}" if (hours or "").strip() else "toàn bộ dữ liệu")
    md = (f"📈 Nhiều **{cls}** nhất trong {where}: **{top}** ({n_top} khoảnh khắc đạt mức này, "
          f"{time.time() - t0:.1f}s{f', YOLO vừa chạy trên {n_new} ảnh' if OBJECTS.live and n_new else ''}). "
          f"YOLO hay **đếm thiếu** người bị che/quay lưng và có thể đếm nhầm vật nhỏ → bấm vào ảnh để xem khung "
          f"và số đếm ở các khung lân cận, đếm lại bằng mắt trước khi nộp.")
    if cls not in QA_CLASSES:
        md += f"\n\n⚠️ '{cls}' không có trong dữ liệu YOLO (80 lớp COCO, tên tiếng Anh). Vật ngoài COCO phải đếm bằng mắt."
    return items, [r for r, _ in ranked], md


def qa_view(row, cls, conf):
    """Ảnh có khung + số đếm ảnh này và ±3 khung lân cận + gợi ý số để điền."""
    cls = (cls or "").strip()
    if OBJECTS is not None:
        OBJECTS.ensure(ENGINE.neighbors(row, 3))
    nb = ENGINE.neighbors(row, 12)
    nb_items = [(thumb(r), _qa_caption(r, cls, conf) + (" ◀" if r == row else "")) for r in nb]
    head = f"**{ENGINE.meta.stem.iat[row]}** — giờ `{ENGINE.video[row]}`, frame `{ENGINE.frame[row]}`"
    if OBJECTS is None:
        return row, ENGINE.path(row), head + "\n\n(chưa có chỉ mục YOLO)", nb_items, nb, ""
    path, counts = OBJECTS.annotate(int(row), float(conf), cls if cls in QA_CLASSES else "")
    if cls not in QA_CLASSES:  # không chọn vật / vật YOLO không biết -> ảnh gốc, không vẽ khung vật khác
        path = ENGINE.path(row)
    n_here = QA.count_in_row(_det(), row, cls, conf) if cls else 0
    md = head
    if cls:
        around = QA.neighbor_counts(_det(), ENGINE, row, cls, conf, 3)
        seq = " ".join(f"**{n}**" if r == row else str(n) for r, n in around)
        vals = [n for _, n in around]
        md += (f"\n\n🔢 **{n_here} {cls}** trong ảnh này · ±3 khung: {seq} (cao nhất {max(vals)}). "
               f"Số khác nhau giữa các khung → có người bị che: đếm bằng mắt trên khung rõ nhất.")
    others = " · ".join(f"{v} {k}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if k != cls)
    if others and not cls:
        md += f"\n\nYOLO thấy: {others}"
    return row, path, md, nb_items, nb, (str(n_here) if cls else "")


def qa_select(rows, cls, conf, evt: gr.SelectData):
    if not rows or evt.index is None:
        return [gr.update()] * 6
    return qa_view(rows[evt.index], cls, conf)


def qa_preview(answer):
    a = normalize_qa(answer)
    if not a:
        return ""
    n = len(a.split())
    lim = int(CFG["submission"].get("max_qa_words", 5))
    warn = f" ⚠️ dài hơn {lim} từ — rút gọn (hệ thống sẽ chặn)" if n > lim else ""
    return f"Sẽ nộp: `{json.dumps(FMT.qa_answer(a, None), ensure_ascii=False)}` · {n} từ{warn}"


def qa_ask(question, sel, mode):
    if VLM is None:
        return "VLM đang tắt (vlm.enabled: false trong config)"
    if sel is None:
        return "Chọn 1 ảnh trước"
    rows = [sel] if mode == "1 ảnh" else ENGINE.neighbors(sel, 1 if mode == "3 khung liên tiếp" else 2)
    t0 = time.time()
    try:
        ans = VLM.ask(question, [ENGINE.path(r) for r in rows])
    except Exception as e:
        return f"⚠️ Lỗi VLM: {type(e).__name__}: {e}"
    print(f"[vlm] {len(rows)} ảnh, {time.time() - t0:.1f}s")
    return ans


def qa_people(question, sel, conf, only_ids):
    """Cắt từng người (khung YOLO) -> hỏi VLM riêng từng người -> gộp câu trả lời. Số người = số trên ảnh có khung."""
    if OBJECTS is None:
        return gr.update(), [], gr.update(), "Chưa có chỉ mục YOLO — chạy build_people.py (cell 4b)."
    if sel is None:
        return gr.update(), [], gr.update(), "Chọn 1 ảnh trước."
    from src.vlm import person_crop

    boxes = QA.person_boxes(_det(), int(sel), float(conf))
    path, _ = OBJECTS.annotate(int(sel), float(conf), "person")
    if not boxes:
        return path, [], gr.update(), "YOLO không thấy người nào ở ngưỡng này — hạ ngưỡng tin cậy."
    ids = list(range(1, len(boxes) + 1))
    want = {int(x) for x in re.findall(r"\d+", only_ids or "")}
    if want:
        ids = [i for i in ids if i in want]
    out_dir = Path(CFG["index_dir"]) / "person_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops = []
    with Image.open(ENGINE.path(int(sel))) as im:
        im = im.convert("RGB")
        for i in ids:
            p = out_dir / f"{sel}_{i}.jpg"
            person_crop(im, boxes[i - 1]).save(p, quality=90)
            crops.append(str(p))
    if VLM is None:
        return path, [(c, f"#{i}") for c, i in zip(crops, ids)], gr.update(), (
            "VLM đang tắt — xem ảnh cắt từng người bằng mắt (vlm.enabled: true để máy trả lời).")
    t0 = time.time()
    try:
        ans = VLM.ask_people(question, ENGINE.path(int(sel)), [boxes[i - 1] for i in ids])
    except Exception as e:
        return path, [(c, f"#{i}") for c, i in zip(crops, ids)], gr.update(), f"⚠️ Lỗi VLM: {type(e).__name__}: {e}"
    best, ranked = QA.aggregate(ans)
    summary = " · ".join(f"**{a}** ×{n}" for a, n in ranked)
    md = (f"👥 Hỏi {len(ids)} người ({time.time() - t0:.1f}s): {summary}. Gợi ý: **{best}** (bỏ 'không cầm gì'). "
          f"Ảnh cắt nhỏ/mờ hay bị VLM đoán bừa — đối chiếu từng ảnh cắt và 2–3 khung lân cận.")
    return path, [(c, f"#{i}: {a}") for c, i, a in zip(crops, ids, ans)], best, md


def qa_distinct(question, attr_text, min_size):
    """Đếm số người KHÁC NHAU trong toàn bộ dữ liệu (có/không thuộc tính), tự động:
    1) gom mọi khung người thành nhóm = 1 người (ngưỡng tự chọn, cùng khung hình thì tách);
    2) có thuộc tính: VLM kiểm tra 3 ảnh điển hình của mỗi nhóm (không có VLM -> điểm thuộc tính CLIP);
    3) số nhóm đạt = ước lượng; chặn dưới = số nhóm đạt cùng xuất hiện nhiều nhất trong 1 ảnh."""
    if PEOPLE is None:
        return [], "Chưa có chỉ mục người đầy đủ — chạy cell 4b **không** có `--skip-embed` rồi mở lại app.", "", {}
    from src.vlm import person_crop

    t0 = time.time()
    attr_t = (attr_text or "").strip() or QA.people_attr(question)
    groups, used, conflict = PEOPLE.cluster(0.0, int(min_size), None, 1.0, False)
    if not groups:
        return [], "Không gom được nhóm nào — giảm 'Bỏ nhóm ít hơn N ảnh'.", "", {}
    how = ""
    if attr_t:
        if VLM is not None:
            out_dir = Path(CFG["index_dir"]) / "person_crops"
            out_dir.mkdir(parents=True, exist_ok=True)
            desc = f"người trong khung đỏ {attr_t}" if _is_vi(attr_t) else f"the person in the red box {attr_t}"
            for g in groups:
                paths = []
                for pid in PEOPLE.order_members(g["members"])[:2]:
                    r = PEOPLE.p.iloc[pid]
                    p = out_dir / f"p{pid}.jpg"
                    if not p.exists():
                        with Image.open(ENGINE.path(int(r.row))) as im:
                            person_crop(im.convert("RGB"), (r.x1, r.y1, r.x2, r.y2)).save(p, quality=90)
                    paths.append(str(p))
                g["score"] = float(sum(VLM.verify(desc, paths)) / len(paths))
            keep = [g for g in groups if g["score"] >= 0.5]
            how = "VLM kiểm tra 2 ảnh điển hình mỗi nhóm"
        else:
            attr, _ = _attr(attr_t)
            gz = PEOPLE.cluster(used, int(min_size), attr, 1.0, False)[0]  # cùng ngưỡng -> cùng nhóm, có attr_frac
            groups = gz
            for g in groups:
                g["score"] = g["attr_frac"]
            keep = [g for g in groups if g["score"] >= 0.5]
            how = "điểm thuộc tính CLIP (VLM đang tắt — kém tin cậy hơn)"
    else:
        keep = groups
        for g in keep:
            g["score"] = None
    # chặn dưới: số nhóm đạt cùng có mặt trong 1 ảnh
    from collections import defaultdict

    per_row = defaultdict(set)
    for gi, g in enumerate(keep):
        for pid in g["members"]:
            per_row[int(PEOPLE.p.row.iat[pid])].add(gi)
    lb_row, lb = max(per_row.items(), key=lambda kv: len(kv[1]), default=(None, set()))
    what = f"người **{attr_t}**" if attr_t else "người"
    st = {"reps": [g["rep"] for g in keep], "sizes": [g["size"] for g in keep],
          "scores": [g["score"] for g in keep], "parent": list(range(len(keep))), "removed": [], "sel": [],
          "head": (f"Gom {len(groups)} nhóm từ {len(PEOPLE.p)} khung người{', ' + how if how else ''} "
                   f"({time.time() - t0:.0f}s). Máy đếm ban đầu: **{len(keep)}**; ít nhất **{len(lb)}** (cùng có mặt "
                   f"trong ảnh {ENGINE.meta.stem.iat[lb_row] if lb_row is not None else '—'})."), "what": what}
    return (*_dview(st), st)


def _droot(st, i):
    while st["parent"][i] != i:
        i = st["parent"][i]
    return i


def _dview(st):
    """-> (ảnh gallery, markdown, đáp án). Đếm = số nhóm gốc còn lại sau khi gộp / bỏ."""
    items = []
    for i, pid in enumerate(st["reps"]):
        r = _droot(st, i)
        tag = " ✗ bỏ" if r in st["removed"] else (f" = #{r + 1}" if r != i else "")
        sc = st["scores"][i]
        items.append((PEOPLE.thumb(pid), ("☑ " if i in st["sel"] else "") + f"#{i + 1}{tag} · {st['sizes'][i]} ảnh"
                      + (f" · {sc:.2f}" if sc is not None else "")))
    roots = {_droot(st, i) for i in range(len(st["reps"]))} - set(st["removed"])
    sel = ", ".join(f"#{i + 1}" for i in st["sel"]) or "—"
    md = (f"### 👉 Số người: **{len(roots)}** {st['what']} khác nhau\n{st['head']}\n\n"
          f"**Sửa cho đúng** (máy hay tách 1 người thành nhiều nhóm): bấm các ảnh là CÙNG 1 người → **🔗 Cùng 1 "
          f"người**. Bấm ảnh sai thuộc tính / không phải người → **🗑️ Bỏ**. Số ở trên tự cập nhật và tự điền vào ô "
          f"đáp án. Đang chọn: {sel}")
    return items, md, str(len(roots))


def qa_dpick(st, evt: gr.SelectData):
    if not st or evt.index is None:
        return gr.update(), gr.update(), gr.update(), st, gr.update(), gr.update(), gr.update()
    i = int(evt.index)
    st["sel"] = [x for x in st["sel"] if x != i] if i in st["sel"] else st["sel"] + [i]
    pid = int(st["reps"][i])
    return (*_dview(st), st, PEOPLE.boxed(pid), info_md(PEOPLE.row_of(pid)) + "\n\n🟥 Người được khoanh đỏ",
            PEOPLE.row_of(pid))


def qa_dmerge(st):
    if not st or len(st["sel"]) < 2:
        return gr.update(), gr.update(), gr.update(), st
    r0 = _droot(st, st["sel"][0])
    for i in st["sel"][1:]:
        st["parent"][_droot(st, i)] = r0
    st["sel"] = []
    return (*_dview(st), st)


def qa_dremove(st):
    if not st or not st["sel"]:
        return gr.update(), gr.update(), gr.update(), st
    st["removed"] = sorted(set(st["removed"]) | {_droot(st, i) for i in st["sel"]})
    st["sel"] = []
    return (*_dview(st), st)


def qa_dreset(st):
    if not st:
        return gr.update(), gr.update(), gr.update(), st
    st.update(parent=list(range(len(st["reps"]))), removed=[], sel=[])
    return (*_dview(st), st)


# ---------------------------------------------------------- QA tự động (1 nút)
_DIST_CACHE = {}


def _vlm_or_none(question, rows):
    if VLM is None:
        return None
    try:
        return VLM.ask(question, [ENGINE.path(r) for r in rows])
    except Exception as e:
        return f"⚠️ {e}"


def _answer_on(question, t, row, conf):
    """Trả lời câu hỏi trên 1 ảnh đã chọn -> (đáp án gợi ý, giải thích markdown, cập nhật thêm)."""
    extra = {}
    if t == "time":
        return str(ENGINE.video[row]), f"Giờ = phần đầu tên ảnh **{ENGINE.meta.stem.iat[row]}** → **{ENGINE.video[row]}**.", extra
    if t in ("count", "max_count"):
        cls = QA.count_target(question)
        n = vn = None
        if cls and OBJECTS is not None:
            OBJECTS.ensure(ENGINE.neighbors(row, 3))
            n = QA.count_in_row(_det(), row, cls, conf)
        v = _vlm_or_none(question, [row])
        if v is not None:
            vn = QA.to_number(v)
        nums = [x for x in (n, vn) if x is not None]
        ans = str(max(nums)) if nums else ""
        parts = []
        if n is not None:
            parts.append(f"YOLO thấy **{n}** (khung đỏ trên ảnh)")
        elif not cls:
            parts.append("YOLO không đếm được vật này (ngoài 80 loại nó biết)")
        if v is not None:
            parts.append(f"VLM nói **{v}**")
        why = " — lấy số lớn hơn vì cả hai hay đếm **thiếu**" if len(nums) == 2 and n != vn else ""
        return ans, " · ".join(parts) + f" → điền **{ans or '?'}**{why}.", extra
    if t == "holding" and VLM is not None and PEOPLE is not None and not QA.is_multi(question):
        # câu về 1 người: chọn người trong ảnh khớp mô tả nhất (chỉ mục người), hỏi riêng người đó
        pids = PEOPLE.p.index[PEOPLE.p.row == row].to_numpy()
        scene = QA.scene_query(question)
        if len(pids) and scene:
            vi, _, en_use = _prep(scene, "", True)
            s = PEOPLE.X[pids] @ PEOPLE._text_vec(vi, en_use)
            pid = int(pids[int(s.argmax())])
            r = PEOPLE.p.loc[pid]
            v = VLM.ask_people(question, ENGINE.path(row), [(r.x1, r.y1, r.x2, r.y2)])[0]
            extra.update({qa_boxed: PEOPLE.boxed(pid)})
            return v, (f"Người khớp mô tả nhất trong ảnh được **khoanh đỏ** (ảnh bên phải) — kiểm tra đúng người chưa. "
                       f"VLM (ảnh cắt phóng to người đó): **{v}**."), extra
    if t == "holding" and VLM is not None and OBJECTS is not None:
        path, gal, best, md = qa_people(question, row, conf, "")
        extra.update({qa_pgal: gal, qa_boxed: path})
        return best, md + " (Xem từng người trong *🔧 Công cụ thủ công*.)", extra
    if VLM is None:
        return "", "VLM đang tắt — xem ảnh và tự trả lời.", extra
    rows = ENGINE.neighbors(row, 1) if t == "action" else [row]
    v = _vlm_or_none(question, rows)
    return v, f"VLM trả lời (dựa trên {'3 khung liên tiếp' if len(rows) > 1 else '1 ảnh'}): **{v}**.", extra


def _view_updates(row, question, t, conf):
    cls = QA.count_target(question) if t in ("count", "max_count") else None
    sel, path, md, nb_items, nb, cnt = qa_view(row, cls or "", conf)
    if not cls:
        path = ENGINE.path(row)  # câu không phải đếm: ảnh gốc, không vẽ khung
    return {qa_sel: sel, qa_boxed: path, qa_info: md, qa_nb_gallery: nb_items, qa_nb: nb, qa_cnt: cnt}


def qa_auto(question, conf):
    """1 nút: nhận loại câu -> tìm cảnh / đếm / hỏi VLM -> điền gợi ý đáp án. Trả từng bước để người dùng thấy tiến độ."""
    q = QA.nfc(question).strip()
    if not q:
        yield {qa_out: "Nhập câu hỏi trước."}
        return
    t0 = time.time()
    t, hint = QA.classify(q)
    scene = QA.scene_query(q)
    _LAST_SEARCH["ts"] = time.time()
    _qlog({"kind": "search", "tab": "qa", "vi": q, "en": "", "qa_type": t, "scene": scene})
    head = f"**Loại câu:** {QA.LABEL[t]}"
    base = {qa_type: f"{head} — {hint}", qa_scene: scene, qa_dattr: QA.people_attr(q),
            qa_dacc: gr.Accordion(open=t == "people_distinct")}
    if t == "people_distinct":
        attr, key = QA.people_attr(q), (QA.people_attr(q), VLM is not None)
        yield {**base, qa_gallery: [], qa_rows: [], qa_status: "", qa_boxed: None, qa_info: "", qa_nb_gallery: [],
               qa_out: f"{head} — ⏳ đang gom người trong toàn bộ dữ liệu"
                               f"{' và cho VLM kiểm tra thuộc tính' if attr and VLM else ''}… (lần đầu ~1 phút)"}
        if key not in _DIST_CACHE:
            _DIST_CACHE[key] = qa_distinct(q, attr, 20)
        items, md, ans, st = _DIST_CACHE[key]
        st = {**st, "parent": list(st.get("parent", [])), "removed": [], "sel": []}
        yield {qa_out: f"{head} — máy đếm **{ans}** ({time.time() - t0:.0f}s). Máy hay tách 1 người thành 2 nhóm → "
                       f"mở mục **👥 Đếm người khác nhau** bên dưới, gộp các ảnh cùng 1 người, số sẽ tự giảm.",
               qa_dgal: items, qa_dmd: md, qa_ans: ans, qa_dst: st}
        return
    cls = QA.count_target(q) if t in ("count", "max_count") else None
    base[qa_cls] = cls or ""  # bấm ảnh khác vẫn đếm đúng loại vật này; vật YOLO không biết -> không vẽ khung
    no_scene = t == "count" and cls and cls != "person" and len(scene.split()) <= 3
    if t == "max_count" or no_scene:
        cls = cls or "person"
        name = scene if no_scene else cls
        yield {**base, qa_out: f"{head} — ⏳ đang xếp mọi ảnh theo số *{name}*…"}
        items, rows, md = qa_crowded(cls, conf, "Toàn bộ dữ liệu", "", [], True, 30)
        if not rows:
            yield {qa_out: f"{head} — {md}", qa_gallery: [], qa_rows: []}
            return
        row = rows[0]
        yield {qa_gallery: items, qa_rows: rows, **_view_updates(row, q, "count", conf),
               qa_status: f"Ảnh xếp theo số **{cls}** YOLO đếm được, nhiều nhất trước (mỗi sự kiện 1 ảnh).",
               qa_out: f"{head} — ⏳ đang kiểm tra ảnh nhiều nhất {ENGINE.meta.stem.iat[row]}…"}
        ans, md2, extra = _answer_on(q, "count", row, conf)
        if re.search(r"lúc nào|khi nào|mấy giờ|giờ nào|thời điểm|when|what time", q.lower()):
            ans = str(ENGINE.video[row])
            md2 += f" Câu hỏi hỏi **thời điểm** → điền giờ của ảnh đó: **{ans}**."
        why = ("Câu hỏi không nói cảnh nào → máy lấy **ảnh có nhiều nhất**" if no_scene
               else "Máy lấy **ảnh có nhiều nhất**")
        yield {qa_ans: ans, **extra,
               qa_out: (f"{head}  \n**Máy đã làm:** {why} *{name}* trong toàn bộ dữ liệu (lưới bên dưới, nhiều → ít): "
                        f"ảnh **{ENGINE.meta.stem.iat[row]}**.  \n**Kết quả:** {md2}  \n**Bạn cần:** nhìn ảnh bên "
                        f"phải đếm lại; xem 2–3 ảnh đầu lưới (YOLO có thể xếp sai thứ tự). ({time.time() - t0:.0f}s)")}
        return
    yield {**base, qa_out: f"{head} — ⏳ đang tìm cảnh: *{scene}*…"}
    items, rows, st = qa_search(scene, "", cls or "", conf, True, 30)
    if not rows:
        yield {qa_out: f"{head} — {st}", qa_gallery: [], qa_rows: []}
        return
    row = rows[0]
    yield {qa_gallery: items, qa_rows: rows, qa_status: st, **_view_updates(row, q, t, conf),
           qa_out: f"{head} — ⏳ đang trả lời trên ảnh {ENGINE.meta.stem.iat[row]}…"}
    ans, md, extra = _answer_on(q, t, row, conf)
    yield {qa_ans: ans or "", **extra,
           qa_out: (f"{head}  \n**Máy đã làm:** tìm cảnh *{scene}* → dùng ảnh khớp nhất **{ENGINE.meta.stem.iat[row]}** "
                    f"(ảnh đầu lưới).  \n**Kết quả:** {md}  \n**Bạn cần:** xem ảnh bên phải có đúng cảnh không; sai "
                    f"thì bấm ảnh đúng trong lưới rồi bấm 🔁. ({time.time() - t0:.0f}s)")}


def qa_auto_if(is_qa_task, question, conf):
    """Sau 'Lấy câu hỏi': chỉ tự trả lời khi task là QA."""
    if not is_qa_task:
        yield {qa_out: gr.update()}
        return
    yield from qa_auto(question, conf)


def qa_reanswer(question, sel, conf):
    q = QA.nfc(question).strip()
    if sel is None or not q:
        yield {qa_out: "Chọn 1 ảnh và nhập câu hỏi trước."}
        return
    t, _ = QA.classify(q)
    if t == "people_distinct":
        t = "count"
    yield {qa_out: f"⏳ đang trả lời lại trên ảnh {ENGINE.meta.stem.iat[sel]}…"}
    ans, md, extra = _answer_on(q, t, sel, conf)
    yield {qa_ans: ans or "", **extra, **{k: v for k, v in _view_updates(sel, q, t, conf).items() if k not in extra},
           qa_out: f"**Loại câu:** {QA.LABEL[t]} — dùng ảnh **{ENGINE.meta.stem.iat[sel]}**. {md}"}


def _show_img(show, boxed, sel):
    """Ảnh hiển thị: bản có khung (qa_boxed) hoặc ảnh gốc khi tắt '🟥 Hiện khung đỏ'."""
    if boxed is None or show or sel is None:
        return boxed
    return ENGINE.path(int(sel))

def fetch_all(eval_id, cur_vi, cur_q):
    """Lấy câu hỏi đang chiếu -> điền cả tab KIS lẫn tab QA; đoán loại task để chọn tab."""
    if not eval_id:
        return cur_vi, cur_q, "Chưa chọn evaluation", False, gr.update()
    try:
        text, t, why = DRES.task_text(eval_id)
    except Exception as e:
        return cur_vi, cur_q, f"⚠️ {e}", False, gr.update()
    info = task_info(eval_id)
    kind = " ".join(str((t or {}).get(k, "")) for k in ("taskType", "taskGroup", "name")).lower()
    is_qa = "qa" in kind or "question" in kind
    if not text:
        return cur_vi, cur_q, info + f" — không lấy được câu hỏi ({why}), chép tay từ Viewer", is_qa, gr.update()
    return text, text, info, is_qa, gr.Tabs(selected="qa" if is_qa else "kis")


def submit_qa(eval_id, answer, allowed, override, log, sel=None, question=""):
    if not (answer or "").strip():
        return log_line("⚠️ Nhập câu trả lời QA", log)
    ans = FMT.qa_answer(answer, None)
    sent, msg = GUARD.submit(eval_id, ans, "qa", allowed=allowed, override=override)
    _qlog({"kind": "submit_qa", "eval": eval_id, "answer": ans["text"], "sent": sent, "question": QA.nfc(question or ""),
           "frame": None if sel is None else ENGINE.meta.stem.iat[sel], "sec_after_search": _since_search(),
           "result": msg[:300]})
    return log_line(msg, log)


# ---------------------------------------------------------------------- UI
with gr.Blocks(title="DRES Search") as demo:
    rows_state = gr.State([])
    nb_state = gr.State([])
    sel_state = gr.State(None)
    qa_rows = gr.State([])
    qa_nb = gr.State([])
    qa_sel = gr.State(None)
    is_qa = gr.State(False)
    p_mode = gr.State("crops")
    p_items = gr.State([])
    p_mem = gr.State([])
    p_sel = gr.State(None)
    fb_pos = gr.State([])
    fb_neg = gr.State([])

    # ---- thanh trên: kết nối + lấy câu hỏi + quyền nộp
    with gr.Row(equal_height=True):
        eval_dd = gr.Dropdown(label="Evaluation", choices=[], scale=3)
        btn_refresh = gr.Button("🔄 Kết nối", scale=1)
        btn_fetch = gr.Button("📥 Lấy câu hỏi + Tìm", variant="primary", scale=1)
        allow_sub = gr.Checkbox(label="🔓 Tôi là người nộp bài của team", scale=1,
                                value=bool(CFG["submission"].get("allow_submit_default", False)))
    perm_md = gr.Markdown()
    task_md = gr.Markdown("…")

    with gr.Tabs() as tabs:
        # ============================================================ KIS
        with gr.Tab("🔎 KIS — tìm ảnh", id="kis"):
            with gr.Row():
                with gr.Column(scale=3):
                    q_vi = gr.Textbox(label="Mô tả (tiếng Việt) — Shift+Enter hoặc bấm 🔎 Tìm", lines=2)
                    q_en = gr.Textbox(label="Câu tiếng Anh (tự dịch — sửa rồi bấm 'Tìm bằng câu EN')", lines=1)
                    with gr.Row(equal_height=True):
                        q_hint_new = gr.Textbox(label="➕ Gợi ý MỚI vừa lộ (dán rồi Enter — tự nối vào câu trên và tìm lại)",
                                               scale=4)
                        btn_append_hint = gr.Button("➕ Nối & Tìm", scale=1)
                    day_parts = gr.CheckboxGroup(choices=day_part_choices(), value=[],
                                                 label="🕒 Buổi trong ngày — chọn nhiều được; chọn thì CHỈ tìm trong "
                                                       "các buổi đó, để trống = tự đọc giờ từ câu")
                    with gr.Row(equal_height=True):
                        use_hours = gr.Checkbox(label="🕒 Tự đọc giờ từ câu (vd 'buổi tối', '3h chiều')", value=True,
                                                scale=2)
                        f_people = gr.Textbox(label="👤 Số người trong ảnh (vd 10 · 8-12 · ≥8)", scale=2,
                                              placeholder="để trống = không lọc")
                    f_video = gr.Dropdown(choices=sorted(ENGINE.by_video), multiselect=True,
                                          label="🕒 Chỉ tìm trong giờ (chọn nhiều được · để trống = mọi giờ)")
                    with gr.Row():
                        btn_search = gr.Button("🔎 Tìm", variant="primary")
                        btn_search_en = gr.Button("🔎 Tìm bằng câu EN")
                        btn_plan_chain = gr.Button("🔗 Tìm chuỗi theo gợi ý")
                    with gr.Accordion("🕒 Duyệt theo giờ — khi tìm bằng chữ không ra", open=False):
                        with gr.Row(equal_height=True):
                            b_hour = gr.Dropdown(choices=sorted(ENGINE.by_video), label="Giờ", scale=1)
                            b_step = gr.Number(label="Mỗi ảnh cách nhau (frame ≈ giây)", value=30, scale=1)
                            b_people = gr.Checkbox(label="Bỏ ảnh không có người", value=True, scale=1)
                            btn_browse = gr.Button("🕒 Xem cả giờ", scale=1)
                    with gr.Accordion("Nâng cao: sự kiện nối tiếp · lọc giờ · gom sự kiện · " +
                                      ("xếp lại bằng reranker" if RERANKER is not None else "kiểm chứng VLM"),
                                      open=False):
                        q_next = gr.Textbox(
                            label="Sự kiện xảy ra SAU đó (tuỳ chọn) — mỗi dòng 1 sự kiện, theo thứ tự thời gian",
                            placeholder="vd:\nngay sau đó, người đàn ông mở tủ lạnh\nmột lúc sau, hai người ngồi ăn ở bàn",
                            lines=2)
                        with gr.Row():
                            max_gap = gr.Number(label="Cách nhau tối đa (frame ≈ giây) khi dòng không mở đầu bằng "
                                                      "'ngay sau đó' (0–10) / 'rồi', 'sau đó' (0–60) / "
                                                      "'một lúc sau' (30–300)", value=60)
                            f_batch = gr.Textbox(label="Chỉ tìm trong batch (vd: Batch3)")
                        with gr.Row():
                            split = gr.Checkbox(label="Tách câu dài rồi gộp", value=True)
                            dedup = gr.Checkbox(label="Gom ảnh cùng sự kiện",
                                                value=bool(CFG.get("search", {}).get("dedup", True)))
                            gap = gr.Number(label="Cửa sổ sự kiện (frame ≈ giây)",
                                            value=int(CFG.get("search", {}).get("event_gap", 30)))
                        topk = gr.Slider(12, 300, value=96, step=12, label="Số kết quả")
                        with gr.Row():
                            _rr = RERANKER is not None
                            rr_n = gr.Slider(5, 60, value=RERANKER.top_k if _rr else 20, step=5, scale=2,
                                             label="Xếp lại top-N bằng reranker" if _rr else "Kiểm chứng top-N bằng VLM")
                            btn_rr = gr.Button("🔁 Xếp lại" if _rr else "✅ Kiểm chứng", scale=1)
                            rr_auto = gr.Checkbox(label="Tự xếp lại sau mỗi lần tìm" if _rr else "Tự kiểm chứng sau mỗi lần tìm",
                                                  value=_rr and bool(RR_CFG.get("auto", True)), scale=1)
                    status = gr.Markdown()
                    gallery = gr.Gallery(label="Kết quả", columns=6, height=720, allow_preview=False, interactive=False)
                    with gr.Accordion("🕒 Kết quả nằm ở giờ nào (dải thời gian)", open=True):
                        timeline_html = gr.HTML()
                with gr.Column(scale=2):
                    big = gr.Image(label="Ảnh đang chọn", type="filepath", height=360)
                    scrub = gr.Slider(0, 1, value=0, step=1, label="Tua trong giờ (chọn ảnh trước) · phím ← → = ±1 ảnh, "
                                                                   "Shift+← → = ±10 · L = 👍 · K = 👎")
                    with gr.Row(equal_height=False):
                        btn_like = gr.Button("👍 Đúng cảnh (L)", size="sm", elem_id="fb_like")
                        btn_dislike = gr.Button("👎 Không phải (K)", size="sm", elem_id="fb_dislike")
                        btn_fb_clear = gr.Button("🗑️ Xoá hết", size="sm", min_width=80)
                    fb_note_md = gr.Markdown(fb_note([], []))
                    fb_gallery = gr.Gallery(label="Đã 👍/👎 (bấm ảnh để gỡ ra) — cộng vào lần 🔎 Tìm tiếp theo",
                                            columns=6, height=110, allow_preview=False, visible=True)
                    with gr.Row(equal_height=False):
                        nav_btns = [(gr.Button(t, size="sm", min_width=40,
                                               elem_id=f"nav_{'p' if d > 0 else 'm'}{abs(d)}"), d) for t, d in
                                    (("−30", -30), ("−10", -10), ("−3", -3), ("−1", -1),
                                     ("+1", 1), ("+3", 3), ("+10", 10), ("+30", 30))]
                    with gr.Row(equal_height=False):
                        btn_start = gr.Button("↤ Đầu đoạn khớp", size="sm", min_width=120)
                        btn_end = gr.Button("Cuối đoạn khớp ↦", size="sm", min_width=120)
                    ext_margin = gr.Slider(0.3, 3.0, value=1.0, step=0.1,
                                           label="Độ rộng đoạn khớp (nhỏ = chỉ các ảnh rất giống, lớn = đoạn dài hơn)")
                    info = gr.Markdown()
                    with gr.Row():
                        btn_sim = gr.Button("🧲 Tìm ảnh giống")
                        btn_kis = gr.Button("📤 Nộp KIS (ảnh này)", variant="stop")
                    kis_res = gr.Markdown()
                    nb_gallery = gr.Gallery(label="Frame lân cận cùng video (click để chọn)", columns=5,
                                            height=330, allow_preview=False)

        # ============================================================= QA
        with gr.Tab("❓ QA — hỏi đáp", id="qa"):
            with gr.Row(equal_height=True):
                qa_q = gr.Textbox(label="Câu hỏi (Enter = Trả lời)", lines=1, max_lines=3, scale=5)
                btn_auto = gr.Button("✨ Trả lời", variant="primary", scale=1)
            qa_out = gr.Markdown("Gõ câu hỏi rồi bấm **✨ Trả lời** — máy tự tìm cảnh, tự đếm / hỏi VLM, điền "
                                 "gợi ý vào ô đáp án. Bạn chỉ cần nhìn ảnh bằng chứng, sửa đáp án nếu sai, rồi nộp.")
            with gr.Row(equal_height=True):
                qa_ans = gr.Textbox(label="Đáp án sẽ nộp (≤ 5 từ — sửa được)", scale=4)
                btn_qa = gr.Button("📤 Nộp QA", variant="stop", scale=1)
            qa_prev = gr.Markdown()
            qa_res = gr.Markdown()
            with gr.Row():
                with gr.Column(scale=3):
                    qa_status = gr.Markdown()
                    qa_gallery = gr.Gallery(label="Cảnh máy tìm được — ảnh đầu là ảnh máy dùng để trả lời. Sai cảnh? "
                                                  "Bấm ảnh đúng rồi bấm 🔁", columns=6, height=520,
                                            allow_preview=False)
                with gr.Column(scale=2):
                    qa_show = gr.Checkbox(label="🟥 Hiện khung đỏ trên ảnh", value=True)
                    qa_big = gr.Image(label="Ảnh đang dùng (khung = vật máy đếm được)", type="filepath", height=340)
                    qa_boxed = gr.State(None)
                    qa_info = gr.Markdown()
                    btn_re = gr.Button("🔁 Trả lời lại với ảnh đang chọn")
                    qa_nb_gallery = gr.Gallery(label="Khung lân cận (bấm để chọn)", columns=5, height=260,
                                               allow_preview=False)
            with gr.Accordion("👥 Đếm người khác nhau — sửa kết quả (bấm các ảnh CÙNG 1 người rồi bấm 🔗)",
                              open=False) as qa_dacc:
                qa_dmd = gr.Markdown()
                with gr.Row():
                    btn_dmerge = gr.Button("🔗 Cùng 1 người (gộp ảnh đã chọn)")
                    btn_drem = gr.Button("🗑️ Bỏ ảnh đã chọn")
                    btn_dreset = gr.Button("↩️ Làm lại")
                qa_dgal = gr.Gallery(label="Mỗi ảnh = 1 người theo máy · bấm để chọn (☑) và xem ảnh gốc bên phải",
                                     columns=8, height=360, allow_preview=False, object_fit="contain")
                with gr.Row(equal_height=True):
                    qa_dattr = gr.Textbox(label="Thuộc tính (tự tách từ câu hỏi — để trống = mọi người)", scale=3)
                    qa_dmin = gr.Slider(1, 50, value=20, step=1, label="Bỏ nhóm ít hơn N ảnh", scale=2)
                    btn_dist = gr.Button("👥 Đếm lại", scale=1)
                qa_dst = gr.State({})
            with gr.Accordion("🔧 Công cụ thủ công (khi máy trả lời sai)", open=False):
                qa_type = gr.Markdown()
                with gr.Row(equal_height=True):
                    qa_scene = gr.Textbox(label="Mô tả cảnh để tìm", scale=4)
                    btn_qs = gr.Button("🔎 Tìm cảnh", scale=1)
                with gr.Row(equal_height=True):
                    qa_cls = gr.Dropdown(QA_CLASSES, value="person", allow_custom_value=True, scale=2,
                                         label="Đếm gì (YOLO, tên lớp COCO tiếng Anh)")
                    qa_conf = gr.Slider(0.3, 0.8, value=0.3, step=0.05, label="Ngưỡng tin cậy", scale=2)
                    qa_scope = gr.Radio(["Toàn bộ dữ liệu", "Trong kết quả tìm cảnh", "Trong giờ đã lọc"],
                                        value="Toàn bộ dữ liệu", label="Phạm vi xếp hạng 📈", scale=3)
                with gr.Row(equal_height=True):
                    qa_hours = gr.Textbox(label="Lọc giờ/video (vd: 19)", scale=2)
                    qa_dedup = gr.Checkbox(label="Mỗi sự kiện 1 ảnh", value=True, scale=1)
                    btn_crowd = gr.Button("📈 Ảnh có nhiều … nhất", scale=2)
                with gr.Row(equal_height=True):
                    qa_vlm_mode = gr.Radio(["1 ảnh", "3 khung liên tiếp", "5 khung liên tiếp"], value="1 ảnh",
                                           label="Hỏi VLM với", scale=3)
                    btn_qask = gr.Button("🤖 Hỏi VLM", scale=1)
                    btn_qpeople = gr.Button("👥 Hỏi VLM từng người (câu 'đang cầm gì')", scale=2)
                qa_vlm = gr.Textbox(label="Gợi ý của VLM", lines=1)
                qa_pmd = gr.Markdown()
                qa_pgal = gr.Gallery(label="Từng người · câu trả lời của VLM", columns=6, height=240,
                                     allow_preview=True, object_fit="contain")
                with gr.Row():
                    btn_use_cnt = gr.Button("⬇️ Dùng số đếm")
                    btn_use_vlm = gr.Button("⬇️ Dùng gợi ý VLM")
                qa_cnt = gr.State("")
                qa_pids = gr.State("")
            with gr.Accordion("🧰 Nâng cao: tìm 1 người · người giống · gom nhóm thủ công", open=False):
                if PEOPLE is None:
                    gr.Markdown("Chưa có chỉ mục người. Chạy `python build_people.py` (Colab: cell 4b, bản đầy đủ — KHÔNG có `--skip-embed`) rồi khởi động lại app.")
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

    with gr.Accordion("📜 Nhật ký nộp bài · tuỳ chọn nộp", open=False):
        override = gr.Checkbox(label="Bỏ qua cảnh báo cho lần nộp kế tiếp (nộp lại sau lỗi mạng / đáp án dài)",
                               value=False)
        log = gr.Textbox(label="Nhật ký nộp bài", lines=8)

    first_line = lambda l: (l or "").split("\n")[0]  # noqa: E731
    sel_outputs = [sel_state, big, info, nb_gallery, nb_state, scrub]
    search_inputs = [q_vi, q_en, q_next, max_gap, f_video, f_batch, topk, split, dedup, gap, use_hours, f_people,
                     fb_pos, fb_neg, day_parts]
    search_outputs = [q_en, gallery, rows_state, status]
    rr_inputs = [rows_state, q_vi, q_en, rr_n, gallery, q_next]
    rr_outputs = [gallery, rows_state, status]
    rr_auto_inputs = [rr_auto] + rr_inputs + [status, fb_pos]
    btn_search.click(lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    q_vi.submit(lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    btn_search_en.click(lambda *a: do_search(*a, False), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    btn_plan_chain.click(apply_chain_plan, [q_vi, q_next], [q_vi, q_next]).then(
        lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    btn_rr.click(do_rerank, rr_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    gallery.select(on_select, [rows_state], sel_outputs)
    nb_gallery.select(on_select, [nb_state], sel_outputs)
    for b, d in nav_btns:
        b.click(lambda sel, d=d: nav(sel, d), [sel_state], sel_outputs)
    scrub.release(scrub_to, [sel_state, scrub], sel_outputs)
    btn_start.click(lambda *a: jump_extent(*a, "start"), [sel_state, q_vi, q_en, ext_margin], sel_outputs)
    btn_end.click(lambda *a: jump_extent(*a, "end"), [sel_state, q_vi, q_en, ext_margin], sel_outputs)
    btn_sim.click(do_similar, [sel_state, f_video, f_batch, topk, dedup, gap], [gallery, rows_state, status]).then(
        update_timeline, [rows_state], [timeline_html])
    btn_browse.click(browse_hour, [b_hour, b_step, b_people], [gallery, rows_state, status])
    b_hour.change(browse_hour, [b_hour, b_step, b_people], [gallery, rows_state, status])
    # ---- phản hồi 👍/👎 + ô "➕ Gợi ý mới"
    fb_outputs = [fb_gallery, fb_pos, fb_neg, fb_note_md]
    btn_like.click(lambda *a: fb_toggle(*a, True), [sel_state, fb_pos, fb_neg], fb_outputs)
    btn_dislike.click(lambda *a: fb_toggle(*a, False), [sel_state, fb_pos, fb_neg], fb_outputs)
    fb_gallery.select(fb_gallery_select, [fb_pos, fb_neg], fb_outputs)
    btn_fb_clear.click(fb_clear, None, fb_outputs)
    btn_append_hint.click(append_hint, [q_vi, q_hint_new], [q_vi, q_hint_new]).then(
        lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    q_hint_new.submit(append_hint, [q_vi, q_hint_new], [q_vi, q_hint_new]).then(
        lambda *a: do_search(*a, True), search_inputs, search_outputs).then(
        maybe_rerank, rr_auto_inputs, rr_outputs).then(
        update_timeline, [rows_state], [timeline_html])
    btn_kis.click(submit_kis, [eval_dd, sel_state, allow_sub, override, log, rows_state], [log]).then(
        lambda l: (False, first_line(l)), [log], [override, kis_res])
    demo.load(None, None, None, js=NAV_KEYS_JS)
    allow_sub.change(perm_banner, [allow_sub], [perm_md])
    demo.load(perm_banner, [allow_sub], [perm_md])
    demo.load(refresh_evals, None, [eval_dd, task_md]).then(task_info, [eval_dd], [task_md])
    btn_refresh.click(refresh_evals, None, [eval_dd, task_md]).then(task_info, [eval_dd], [task_md])
    eval_dd.change(task_info, [eval_dd], [task_md])

    # ---- QA
    qa_sel_out = [qa_sel, qa_boxed, qa_info, qa_nb_gallery, qa_nb, qa_cnt]
    BOX = (_show_img, [qa_show, qa_boxed, qa_sel], [qa_big])
    qa_show.change(*BOX)
    qa_search_in = [qa_scene, qa_hours, qa_cls, qa_conf, qa_dedup, gap]
    AUTO_OUT = [qa_out, qa_ans, qa_gallery, qa_rows, qa_status, qa_sel, qa_boxed, qa_info, qa_nb_gallery, qa_nb,
                qa_cnt, qa_dacc, qa_dgal, qa_dmd, qa_dst, qa_scene, qa_type, qa_dattr, qa_pgal, qa_cls]
    btn_auto.click(qa_auto, [qa_q, qa_conf], AUTO_OUT).then(*BOX)
    qa_q.submit(qa_auto, [qa_q, qa_conf], AUTO_OUT).then(*BOX)
    btn_re.click(qa_reanswer, [qa_q, qa_sel, qa_conf], AUTO_OUT).then(*BOX)
    d_out = [qa_dgal, qa_dmd, qa_ans, qa_dst]
    btn_dist.click(qa_distinct, [qa_q, qa_dattr, qa_dmin], d_out)
    qa_dgal.select(qa_dpick, [qa_dst], d_out + [qa_boxed, qa_info, qa_sel]).then(*BOX)
    btn_dmerge.click(qa_dmerge, [qa_dst], d_out)
    btn_drem.click(qa_dremove, [qa_dst], d_out)
    btn_dreset.click(qa_dreset, [qa_dst], d_out)
    btn_qs.click(qa_search, qa_search_in, [qa_gallery, qa_rows, qa_status])
    qa_scene.submit(qa_search, qa_search_in, [qa_gallery, qa_rows, qa_status])
    btn_crowd.click(qa_crowded, [qa_cls, qa_conf, qa_scope, qa_hours, qa_rows, qa_dedup, gap],
                    [qa_gallery, qa_rows, qa_status])
    qa_gallery.select(qa_select, [qa_rows, qa_cls, qa_conf], qa_sel_out).then(*BOX)
    qa_nb_gallery.select(qa_select, [qa_nb, qa_cls, qa_conf], qa_sel_out).then(*BOX)
    qa_cls.input(lambda r, c, f: qa_view(r, c, f) if r is not None else [gr.update()] * 6,
                  [qa_sel, qa_cls, qa_conf], qa_sel_out).then(*BOX)
    btn_qask.click(qa_ask, [qa_q, qa_sel, qa_vlm_mode], [qa_vlm])
    btn_qpeople.click(qa_people, [qa_q, qa_sel, qa_conf, qa_pids], [qa_boxed, qa_pgal, qa_vlm, qa_pmd]).then(*BOX)
    btn_use_cnt.click(lambda c: c, [qa_cnt], [qa_ans])
    btn_use_vlm.click(lambda s: s, [qa_vlm], [qa_ans])
    qa_ans.change(qa_preview, [qa_ans], [qa_prev])
    btn_qa.click(submit_qa, [eval_dd, qa_ans, allow_sub, override, log, qa_sel, qa_q], [log]).then(
        lambda l: (False, first_line(l)), [log], [override, qa_res])

    # ---- lấy câu hỏi: điền cả 2 tab, tự chuyển tab theo loại task, chỉ chạy tìm kiếm của tab đó
    btn_fetch.click(fetch_all, [eval_dd, q_vi, qa_q], [q_vi, qa_q, task_md, is_qa, tabs]).then(
        lambda f, *a: do_search(*a, True) if not f else (gr.update(),) * 4, [is_qa] + search_inputs,
        search_outputs).then(
        qa_auto_if, [is_qa, qa_q, qa_conf], AUTO_OUT).then(*BOX)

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
        lambda l: (False, first_line(l)), [log], [override, p_log])

if __name__ == "__main__":
    threading.Thread(target=_pregen_thumbs, daemon=True).start()
    if CFG["translate"] and tr.BACKEND in ("auto", "offline"):
        threading.Thread(target=tr.preload_offline, daemon=True).start()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                allowed_paths=[CFG["data_root"], CFG["index_dir"]])
