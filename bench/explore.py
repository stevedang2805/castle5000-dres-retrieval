"""Khảo sát dữ liệu (EDA) -> báo cáo HTML một file, chạy được cho cả 5000 ảnh.

    python bench/explore.py --config config.colab.yaml --out /content/drive/MyDrive/dres/eda_report.html

Cần: index/meta.csv (build_index.py), index/people/people.csv + objects.csv (build_people.py),
embedding của model đầu tiên (để đo ảnh gần trùng / số sự kiện).
Mục tiêu: biết dữ liệu có gì để đoán dạng câu hỏi QA và chọn công cụ trả lời.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.search import load_embeddings  # noqa: E402

BLUE = "#257de0"
CSS = """
body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#191919;background:#fff}
h1{font-size:24px}h2{font-size:19px;margin-top:32px;border-bottom:1px solid #e5e5e5;padding-bottom:4px}
table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}td,th{border:1px solid #e0e0e0;padding:4px 8px;text-align:right}
th{background:#f5f5f5}td:first-child,th:first-child{text-align:left}.note{color:#666;font-size:13px}
.lead{font-size:15px;background:#f5f8fd;border-left:3px solid #257de0;padding:8px 12px}
svg text{font-size:11px;fill:#444}.thumbs img{height:110px;margin:2px;border-radius:4px}
@media (prefers-color-scheme: dark){body{background:#191919;color:#efefef}th{background:#2a2a2a}
td,th{border-color:#3a3a3a}.note{color:#9c9c9c}.lead{background:#1f2633}svg text{fill:#bbb}}
"""


def tbl(df: pd.DataFrame, floatfmt="{:.2f}") -> str:
    def f(v):
        if isinstance(v, float):
            return floatfmt.format(v)
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{f(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><tr>{head}</tr>{rows}</table>"


def vbar(labels, values, unit="", w=900, h=200) -> str:
    """Biểu đồ cột 1 chuỗi (SVG thuần), có tooltip khi rê chuột (title)."""
    n = len(values)
    if n == 0:
        return ""
    vmax = max(values) or 1
    pad_l, pad_b, pad_t = 40, 28, 12
    bw = (w - pad_l - 10) / n
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for t in np.linspace(0, vmax, 4):
        y = h - pad_b - (h - pad_b - pad_t) * t / vmax
        out.append(f'<line x1="{pad_l}" x2="{w - 10}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd" stroke-width="1"/>'
                   f'<text x="{pad_l - 4}" y="{y + 4:.1f}" text-anchor="end">{t:.0f}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        bh = (h - pad_b - pad_t) * v / vmax
        x = pad_l + i * bw
        out.append(f'<rect x="{x + 1:.1f}" y="{h - pad_b - bh:.1f}" width="{max(bw - 2, 1):.1f}" height="{bh:.1f}" '
                   f'rx="2" fill="{BLUE}"><title>{html.escape(str(lab))}: {v:g}{unit}</title></rect>')
        if n <= 30 or i % max(1, n // 20) == 0:
            out.append(f'<text x="{x + bw / 2:.1f}" y="{h - 10}" text-anchor="middle">{html.escape(str(lab))}</text>')
    out.append("</svg>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="eda_report.html")
    ap.add_argument("--gap", type=int, default=30, help="cửa sổ sự kiện (frame index)")
    ap.add_argument("--person-conf", type=float, default=0.5)
    ap.add_argument("--obj-conf", type=float, default=0.35)
    args = ap.parse_args()

    cfg = load_config(args.config)
    idx = Path(cfg["index_dir"])
    meta = pd.read_csv(idx / "meta.csv", dtype={"video": str, "batch": str, "stem": str})
    meta["row"] = np.arange(len(meta))
    P = idx / "people"
    people = pd.read_csv(P / "people.csv") if (P / "people.csv").exists() else pd.DataFrame(columns=["row", "conf"])
    objs = pd.read_csv(P / "objects.csv") if (P / "objects.csv").exists() else pd.DataFrame(columns=["row", "name", "conf"])
    people = people[people.conf >= args.person_conf]
    objs = objs[objs.conf >= args.obj_conf]
    S = []  # các phần HTML
    find = []  # phát hiện chính (đưa lên đầu báo cáo)

    # ---------------------------------------------------------- 1. tổng quan
    per_h = meta.groupby("video").agg(ảnh=("stem", "size"), frame_min=("frame", "min"), frame_max=("frame", "max"),
                                      batch=("batch", lambda s: ",".join(sorted(set(s))))).reset_index()
    per_h = per_h.rename(columns={"video": "giờ"})
    gaps = []
    for v, g in meta.groupby("video"):
        d = np.diff(np.sort(g.frame.to_numpy()))
        gaps.append({"giờ": v, "khoảng cách trung vị": float(np.median(d)) if len(d) else 0.0,
                     "nhỏ nhất": int(d.min()) if len(d) else 0, "lớn nhất": int(d.max()) if len(d) else 0})
    gaps = pd.DataFrame(gaps)
    per_h = per_h.merge(gaps, on="giờ")
    find.append(f"{len(meta)} ảnh, {meta.batch.nunique()} batch, {meta.video.nunique()} giờ "
                f"({', '.join(sorted(meta.video.unique()))}); mỗi giờ ~{per_h['ảnh'].median():.0f} ảnh, "
                f"2 ảnh liền nhau cách trung vị {gaps['khoảng cách trung vị'].median():.0f} frame (≈ giây).")
    S.append("<h2>1. Tổng quan theo giờ</h2>" + vbar(per_h["giờ"], per_h["ảnh"].tolist(), " ảnh") + tbl(per_h))
    S.append('<p class="note">Tên file HH_frame: HH = giờ, frame ≈ giây trong giờ (max ~3600). Câu hỏi về thời điểm '
             '("lúc mấy giờ…") trả lời bằng HH của ảnh bằng chứng.</p>')

    # --------------------------------------------------------- 2. độ sáng
    bright = []
    for r in meta.iloc[:: max(1, len(meta) // 600)].itertuples():  # lấy mẫu ~600 ảnh cho nhanh
        with Image.open(Path(cfg["data_root"]) / r.relpath) as im:
            bright.append((r.video, float(np.asarray(im.convert("L").resize((64, 36))).mean())))
    bright = pd.DataFrame(bright, columns=["giờ", "độ sáng"]).groupby("giờ")["độ sáng"].mean().reset_index()
    S.append("<h2>2. Độ sáng trung bình theo giờ</h2>" + vbar(bright["giờ"], bright["độ sáng"].round(1).tolist())
             + '<p class="note">Ánh sáng ngoài cửa sổ phân biệt ngày / tối — hữu ích cho câu hỏi "buổi tối…".</p>')

    # --------------------------------------------------------- 3. người
    if not (P / "people.csv").exists():
        find.append("Chưa có dữ liệu YOLO (cell 4b chưa chạy) → bỏ qua phần người & vật thể.")
        S.append('<h2>3–4. Người & vật thể</h2><p class="note">Chưa có index/people — chạy cell 4b (có thể với --skip-embed) để có phần này.</p>')
    else:
        cnt = people.groupby("row").size().reindex(meta.row, fill_value=0).to_numpy()
        meta["người"] = cnt
        ph = meta.groupby("video")["người"].agg(["mean", "max", lambda s: (s == 0).mean() * 100]).reset_index()
        ph.columns = ["giờ", "TB người/ảnh", "nhiều nhất", "% ảnh trống"]
        dist = pd.Series(cnt).value_counts().sort_index()
        top = meta.sort_values("người", ascending=False).head(12)
        find.append(f"Trung bình {cnt.mean():.1f} người/ảnh (YOLO, conf ≥ {args.person_conf}); đông nhất "
                    f"{cnt.max()} người ({', '.join(top.stem.head(3))}); {(cnt == 0).mean() * 100:.0f}% ảnh không có ai.")
        S.append("<h2>3. Người trong ảnh</h2>"
                 "<p>Phân bố số người / ảnh:</p>" + vbar([str(i) for i in dist.index], dist.tolist(), " ảnh")
                 + tbl(ph) + "<p>12 ảnh đông người nhất:</p>"
                 + tbl(top[["stem", "người"]].rename(columns={"stem": "ảnh"}))
                 + '<p class="note">YOLO bỏ sót người bị che / ở rìa ảnh mắt cá → con số là chặn dưới; '
                   'luôn đếm lại bằng mắt trên ảnh có khung.</p>')

    # --------------------------------------------------------- 4. vật thể
    if len(objs):
        o_frames = objs.groupby(["name", "row"]).size().reset_index(name="n")
        per_cls = o_frames.groupby("name").agg(lần_phát_hiện=("n", "sum"), số_ảnh=("row", "nunique"),
                                               nhiều_nhất_1_ảnh=("n", "max")).reset_index()
        best = o_frames.loc[o_frames.groupby("name").n.idxmax(), ["name", "row"]]
        best["ảnh nhiều nhất"] = meta.stem.to_numpy()[best.row.to_numpy()]
        per_cls = per_cls.merge(best[["name", "ảnh nhiều nhất"]], on="name")
        per_cls["% ảnh có"] = per_cls["số_ảnh"] / len(meta) * 100
        per_cls = per_cls.sort_values("lần_phát_hiện", ascending=False).rename(columns={"name": "lớp (COCO)"})
        S.append("<h2>4. Vật thể (YOLO, 80 lớp COCO)</h2>"
                 + vbar(per_cls["lớp (COCO)"].head(20), per_cls["lần_phát_hiện"].head(20).tolist(), " lần")
                 + tbl(per_cls, "{:.1f}")
                 + '<p class="note">Lớp hay gặp nhất là đồ cố định trong bếp (ghế, chai, tô, bàn, lò, sofa) — đếm chúng '
                   'qua nhiều ảnh không có nghĩa (cùng 1 vật lặp lại). Câu hỏi đếm vật nên được trả lời trên ĐÚNG ảnh '
                   'của sự kiện được hỏi. COCO không có: dao thớt lớn, khăn, tủ bếp, áo… → dùng VLM hoặc đếm bằng mắt.</p>')
        top_cls = per_cls["lớp (COCO)"].head(8).tolist()
        pres = (o_frames[o_frames.name.isin(top_cls)].merge(meta[["row", "video"]], on="row")
                .groupby(["video", "name"]).row.nunique().unstack(fill_value=0))
        pres = (pres.div(meta.groupby("video").size(), axis=0) * 100).round(0).reset_index().rename(columns={"video": "giờ"})
        S.append("<p>% ảnh mỗi giờ có từng loại vật:</p>" + tbl(pres, "{:.0f}"))
        find.append(f"{len(objs)} vật thể / {per_cls.shape[0]} lớp; phổ biến nhất: "
                    + ", ".join(f"{r['lớp (COCO)']} ({r['% ảnh có']:.0f}% ảnh)" for _, r in per_cls.head(5).iterrows()) + ".")

    # --------------------------------------------------------- 5. sự kiện, ảnh gần trùng
    m0 = cfg["models"][0]["key"]
    try:
        E = load_embeddings(idx / "emb" / m0)
        sims, ev = [], []
        for v, g in meta.groupby("video"):
            g = g.sort_values("frame")
            rows, fr = g.row.to_numpy(), g.frame.to_numpy()
            if len(rows) > 1:
                sims += list(np.sum(E[rows[1:]] * E[rows[:-1]], 1))
            n_ev, start = 0, None
            for f in fr:
                if start is None or f - start > args.gap:
                    n_ev, start = n_ev + 1, f
            ev.append({"giờ": v, "ảnh": len(rows), "sự kiện (cửa sổ %d)" % args.gap: n_ev})
        ev = pd.DataFrame(ev)
        sims = np.array(sims)
        S.append("<h2>5. Ảnh gần trùng và số sự kiện</h2>" + tbl(ev)
                 + f"<p>Độ giống (cosine, {m0}) giữa 2 ảnh liền nhau: trung vị {np.median(sims):.3f}, "
                   f"{(sims > 0.95).mean() * 100:.0f}% cặp &gt; 0.95.</p>"
                 + '<p class="note">Nhiều ảnh liền nhau gần như giống hệt → gom sự kiện trong kết quả tìm kiếm '
                   'giúp top-K đa dạng hơn; câu hỏi QA về 1 sự kiện thường có nhiều ảnh bằng chứng.</p>')
        find.append(f"{int(ev.iloc[:, 2].sum())} sự kiện (cửa sổ {args.gap} frame) trên {len(meta)} ảnh.")
    except FileNotFoundError:
        pass

    # --------------------------------------------------------- 6. gợi ý cho QA
    S.append("""<h2>6. Hệ quả cho câu hỏi QA</h2><table><tr><th>Dạng câu hỏi có thể gặp</th><th>Công cụ trong app</th></tr>
<tr><td>Đếm người / vật trong 1 cảnh ("có bao nhiêu người đang…")</td><td>Tab QA: 🔎 Tìm cảnh → bấm ảnh → số YOLO + khung + ±3 khung lân cận → đếm lại bằng mắt</td></tr>
<tr><td>Đếm trên toàn bộ dữ liệu ("bao nhiêu người đeo camera")</td><td>Tab Người: ảnh đông nhất (chặn dưới) + gom nhóm + bảng đếm</td></tr>
<tr><td>Nhiều nhất cùng lúc ("lúc đông nhất có mấy người / mấy chai")</td><td>Tab QA: 📈 Ảnh có nhiều X nhất (toàn bộ dữ liệu hoặc trong kết quả tìm)</td></tr>
<tr><td>Màu sắc / quần áo / đồ vật ("áo của người … màu gì")</td><td>Tìm ảnh → VLM kèm frame lân cận → nhìn lại</td></tr>
<tr><td>Đang cầm gì — 1 hoặc nhiều người ("mấy ông này đang cầm gì")</td><td>Tab QA: chọn ảnh → 👥 Hỏi VLM từng người (cắt + phóng to từng người, khoanh đỏ) → gộp câu trả lời</td></tr>
<tr><td>Vị trí ("… được đặt ở đâu")</td><td>Tìm ảnh → đáp án là vật mốc: đảo bếp, bồn rửa, bếp nấu, tủ lạnh, bàn ăn, sofa</td></tr>
<tr><td>Món ăn / đồ uống ("họ đang nấu món gì")</td><td>Tìm cảnh nồi/chảo/đĩa → VLM 3 khung liên tiếp (+ từng người nếu đồ trên tay)</td></tr>
<tr><td>Ai ("ai đang rửa bát")</td><td>Tab Người: tìm người → đáp án là đặc điểm nhìn thấy (áo, tóc, kính)</td></tr>
<tr><td>Chữ / nhãn hiệu ("tạp dề có chữ gì")</td><td>Chọn ảnh chữ to nhất, phóng to; VLM 3B đọc chữ nhỏ kém → tự đọc</td></tr>
<tr><td>Hành động ("người áo đỏ đang làm gì")</td><td>Tìm ảnh + frame lân cận → VLM</td></tr>
<tr><td>Thời điểm ("lúc mấy giờ …")</td><td>Giờ = HH trong tên ảnh bằng chứng</td></tr>
<tr><td>Có / không ("có ai … không")</td><td>Tìm ảnh; không thấy ≠ không có → xem thêm vài giờ</td></tr></table>""")

    head = ("<h1>Khảo sát dữ liệu Castle5000</h1><div class='lead'><b>Phát hiện chính</b><ul>"
            + "".join(f"<li>{html.escape(x)}</li>" for x in find) + "</ul></div>")
    out = Path(args.out)
    out.write_text(f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>EDA Castle5000</title>"
                   f"<style>{CSS}</style></head><body>{head}{''.join(S)}</body></html>", encoding="utf-8")
    print("Đã ghi", out)
    for x in find:
        print("-", x)


if __name__ == "__main__":
    main()
