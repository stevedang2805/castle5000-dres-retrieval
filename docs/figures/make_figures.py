"""Sinh hình cho slide/báo cáo: sơ đồ pipeline (SVG -> PNG qua Chrome/Edge headless) + 2 biểu đồ MRR (matplotlib).

    python docs/figures/make_figures.py            # ghi vào docs/figures/: pipeline.{svg,png}, mrr_steps.{svg,png}, mrr_hints.{svg,png}

Số liệu biểu đồ đọc thẳng từ bench/colab_20261203_v2/ablation_v2_people.csv (không gõ tay). Sửa chữ/vị trí sơ đồ ở phần
PIPELINE bên dưới rồi chạy lại. SVG là vector: phóng to trong slide không vỡ.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CSV = ROOT / "bench/colab_20261203_v2/ablation_v2_people.csv"

INK, SUB, LINE = "#0f172a", "#475569", "#94a3b8"
BLUE, BLUE_BG = "#2563eb", "#dbeafe"
AMBER, AMBER_BG = "#d97706", "#fef3c7"
FONT = "Segoe UI, Arial, sans-serif"
LIGHT = dict(bg="#fff", box="#fff", bandA="#f1f5f9", bandB="#f8fafc", ink=INK, sub=SUB, line=LINE, hi=BLUE_BG, hi_s=BLUE,
             am=AMBER_BG, am_s=AMBER, lane=BLUE)
DARK = dict(bg="#141a26", box="#1d2535", bandA="#1a2231", bandB="#171f2d", ink="#f2eee6", sub="#b8bfcc", line="#4a5568",
            hi="#2b3550", hi_s="#f08a4b", am="#3a2f1c", am_s="#f08a4b", lane="#f08a4b")
T = dict(LIGHT)


# ----------------------------------------------------------------------------------------------- PIPELINE (SVG)
class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.p = w, h, []

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=15, color=None, bold=False, anchor="start"):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color or T["ink"]}" text-anchor="{anchor}" '
                 f'font-weight="{700 if bold else 400}">{escape(s)}</text>')

    def box(self, x, y, w, h, title, lines=(), fill=None, stroke=None, dashed=False, tcolor=None, size=15):
        d = ' stroke-dasharray="7 5"' if dashed else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill or T["box"]}" stroke="{stroke or T["line"]}" stroke-width="1.8"{d}/>')
        n = 1 + len(lines)
        y0 = y + h / 2 - (n - 1) * 11 + 5
        self.text(x + w / 2, y0, title, size + 1, tcolor, True, "middle")
        for i, ln in enumerate(lines):
            self.text(x + w / 2, y0 + 22 * (i + 1), ln, size - 1, T["sub"], False, "middle")

    def arrow(self, pts, color=None, dashed=False, width=2):
        color = color or T["sub"]
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        da = ' stroke-dasharray="6 4"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} marker-end="url(#a{color[1:]})"/>')

    def save(self, path):
        marks = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
                        f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>' for c in (T["sub"], T["am_s"]))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
               f'font-family="{FONT}"><defs>{marks}</defs><rect width="100%" height="100%" fill="{T["bg"]}"/>{"".join(self.p)}</svg>')
        Path(path).write_text(svg, encoding="utf-8")


def pipeline(path, dark=False):
    """Vẽ trực tiếp theo kích thước slide 1760x760 (chữ 16-19 px đọc được khi chiếu 1920x1080)."""
    T.clear(); T.update(DARK if dark else LIGHT)
    s = Svg(1760, 760)
    # --- A. lập chỉ mục
    s.add(f'<rect x="0" y="0" width="1760" height="262" rx="14" fill="{T["bandA"]}"/>')
    s.text(20, 28, "A · LẬP CHỈ MỤC (offline, Colab T4 — làm 1 lần)", 17, T["lane"], True)
    s.box(20, 44, 200, 204, "5.000 ảnh", ["camera bếp", "3 batch · 13 giờ", "ảnh liền nhau ~7 s"], size=18)
    rows = [(44, "Mã hoá ảnh", "SigLIP2 + DFN → 2 vector/ảnh", "Embedding ảnh", "5000×1152 · 5000×1024"),
            (116, "Cắt 8 ô / ảnh → mã hoá", "lưới 4×2, 448 px (vật nhỏ)", "Embedding ô", "40.000 vector / model"),
            (188, "YOLO phát hiện người", "toàn thân + vùng đầu", "Chỉ mục người", "13.028 người · số người/ảnh")]
    for y, t1, l1, t2, l2 in rows:
        s.box(270, y, 400, 60, t1, [l1], size=17)
        s.box(720, y, 400, 60, t2, [l2], size=17)
        s.arrow([(220, y + 30), (270, y + 30)])
        s.arrow([(670, y + 30), (720, y + 30)])
        s.arrow([(1120, y + 30), (1190, y + 30)])
    s.box(1190, 44, 550, 204, "Index (Google Drive)", ["meta.csv: giờ · frame", "embedding ảnh 2 model", "embedding 8 ô / ảnh", "chỉ mục người + số người"],
          fill=T["am"], stroke=T["am_s"], size=18)

    # --- B. truy vấn
    s.add(f'<rect x="0" y="280" width="1760" height="480" rx="14" fill="{T["bandB"]}"/>')
    s.text(20, 308, "B · TRUY VẤN (online — mỗi lần tìm < 1 s trên GPU)", 17, T["lane"], True)
    X = [20, 276, 582, 888, 1194, 1500]
    W = [200, 250, 250, 250, 250, 250]
    Y, H = 336, 110
    s.box(X[0], Y, W[0], H, "DRES (BTC)", ["đề KIS: gợi ý", "h1 → h6 lộ dần", "(mỗi ~50 s)"], size=17)
    s.box(X[1], Y, W[1], H, "Tiền xử lý", ["dịch VI→EN + thuật ngữ", "đọc giờ · số người"], size=17)
    s.box(X[2], Y, W[2], H, "Mã hoá câu", ["SigLIP2 (VI + EN)", "DFN (EN) · tách câu"], size=17)
    s.box(X[3], Y, W[3], H, "Chấm điểm", ["z-score 2 model", "+ 0.5 × ô ảnh", "+ giờ (+2) + số người (+1)"], fill=T["hi"], stroke=T["hi_s"], size=17)
    s.box(X[4], Y, W[4], H, "Gom sự kiện", ["±30 frame, cùng giờ", "1 ảnh đại diện / sự kiện"], size=17)
    s.box(X[5], Y, W[5], H, "Giao diện Gradio", ["tua frame · 👍/👎 · buổi", "gợi ý mới · dải thời gian"], size=17)
    for i in range(5):
        s.arrow([(X[i] + W[i], Y + H / 2), (X[i + 1], Y + H / 2)])
    s.arrow([(1465, 248), (1465, 271), (1013, 271), (1013, Y)], T["am_s"])
    s.text(1240, 266, "đọc index (ảnh · ô · số người)", 15, T["am_s"], False, "middle")
    s.arrow([(1625, Y), (1625, 316), (1090, 316), (1090, Y)], T["am_s"], dashed=True)
    s.text(1360, 309, "👍/👎 + gợi ý mới → cộng/trừ điểm, tìm lại", 15, T["am_s"], False, "middle")

    s.box(276, 496, 250, 80, "Router luật", ["chuỗi · đầu/cuối · phủ định", "(chỉ GỢI Ý, không đổi điểm)"], size=16)
    s.arrow([(401, Y + H), (401, 496)])
    s.box(888, 496, 250, 80, "Chuỗi ATLAS", ["DP k sự kiện theo thời gian", "(nút 🔗, chạy thêm)"], size=16)
    s.arrow([(526, 536), (888, 536)])
    s.text(707, 527, "nếu là chuỗi → nút 🔗", 15, T["sub"], False, "middle")
    s.arrow([(1013, Y + H), (1013, 496)])
    s.arrow([(1138, 536), (1540, 536), (1540, Y + H)])

    s.box(276, 646, 862, 80, "Đã đo, KHÔNG bật", ["trọng số người · VLM xếp lại top-10 · PRF tự động · làm mượt thời gian",
          "gộp cảnh theo nội dung · caption + BM25 · LLM viết lại câu"], dashed=True, tcolor=T["sub"], size=16)
    s.box(1194, 646, 556, 80, "SubmitGuard → DRES API v2", ["người nộp tick 🔓 · chặn nộp trùng / sai loại", "task không RUNNING"], size=16)
    s.arrow([(1700, Y + H), (1700, 646)])
    s.arrow([(1472, 726), (1472, 752), (120, 752), (120, Y + H)])
    s.text(800, 741, "nộp ảnh đã chọn (người quyết định, không tự nộp)", 15, T["sub"], False, "middle")
    s.save(path)


def render_png(svg, png, w, h, scale=2):
    exe = next((p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if Path(p).exists()), None) \
        or shutil.which("chrome") or shutil.which("msedge")
    if not exe:
        print("Không thấy Chrome/Edge — bỏ qua xuất PNG (SVG vẫn dùng được)")
        return
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
                    f"--window-size={w},{h}", f"--screenshot={png}", Path(svg).resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)


# ----------------------------------------------------------------------------------------------- BIỂU ĐỒ
def charts():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "Arial"], "svg.fonttype": "path", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": LINE, "axes.labelcolor": SUB, "xtick.color": INK,
                         "ytick.color": SUB, "font.size": 12})
    d = pd.read_csv(CSV)
    pick = lambda **w: d[(d.w_tile == w["t"]) & (d.w_hour == w["h"]) & (d.w_count == w["c"]) & (d.w_person == 0)].iloc[0]  # noqa: E731
    steps = [("GỐC\n(2 model CLIP)", pick(t=0, h=0, c=0)), ("+ ô ảnh ×0.5", pick(t=.5, h=0, c=0)),
             ("+ giờ +2", pick(t=.5, h=2, c=0)), ("+ số người +1\n(cấu hình chốt)", pick(t=.5, h=2, c=1))]
    foot = "Chỉnh = 24 câu tự gán · Đề thi thật = 16 câu × 6 mốc gợi ý (96 truy vấn) · MRR mức ảnh (đúng frame BTC liệt kê)"

    # 1) MRR tăng dần
    fig, ax = plt.subplots(figsize=(10, 5.6))
    xs = range(len(steps))
    for off, col, key, lab in ((-0.19, LINE, "CHỈNH ảnh MRR", "Bộ chỉnh (24 câu)"), (0.19, BLUE, "KIỂM ảnh MRR", "Đề thi thật (96 truy vấn)")):
        v = [r[key] for _, r in steps]
        b = ax.bar([x + off for x in xs], v, 0.36, color=col, label=lab)
        for rect, val in zip(b, v):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", fontsize=11,
                    color=INK, fontweight="bold" if col == BLUE else "normal")
    ax.set_xticks(list(xs), [n for n, _ in steps])
    ax.set_ylabel("MRR (ảnh)")
    ax.set_ylim(0, 0.75)
    ax.set_title("MRR tăng dần khi thêm từng thành phần", loc="left", fontsize=15, fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, foot, fontsize=9, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"mrr_steps.{ext}", dpi=200)
    plt.close(fig)

    # 2) MRR theo mốc gợi ý
    g, c = steps[0][1], steps[-1][1]
    hs = [f"h{i}" for i in range(1, 7)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for off, col, r, lab in ((-0.19, LINE, g, "GỐC"), (0.19, BLUE, c, "Cấu hình chốt")):
        v = [r[f"KIỂM MRR {h}"] for h in hs]
        b = ax.bar([i + off for i in range(6)], v, 0.36, color=col, label=lab)
        for rect, val in zip(b, v):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=11,
                    color=INK, fontweight="bold" if col == BLUE else "normal")
    ax.set_xticks(range(6), ["h1\n(0 s)", "h2\n(50 s)", "h3\n(100 s)", "h4\n(150 s)", "h5\n(200 s)", "h6\n(250 s)"])
    ax.set_xlabel("Mốc gợi ý (đề lộ thêm chi tiết)")
    ax.set_ylabel("MRR (ảnh), đề thi thật")
    ax.set_ylim(0, 0.6)
    ax.set_title("MRR theo mốc gợi ý h1 → h6: cấu hình chốt vs GỐC", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "16 câu đề thi thật × mỗi mốc · h1 chỉ có 1 gợi ý ngắn: cấu hình chốt thấp hơn GỐC (0.23 vs 0.25); từ h2 trở đi cao hơn", fontsize=9, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"mrr_hints.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pipeline(OUT / "pipeline.svg")
    render_png(OUT / "pipeline.svg", OUT / "pipeline.png", 1760, 760)
    pipeline(OUT / "pipeline_dark.svg", dark=True)
    render_png(OUT / "pipeline_dark.svg", OUT / "pipeline_dark.png", 1760, 760)
    T.clear(); T.update(LIGHT)
    charts()
    print("Đã ghi:", ", ".join(sorted(p.name for p in OUT.glob("*") if p.suffix in (".svg", ".png"))))
