"""Dải thời gian của kết quả: mỗi giờ (video) 1 hàng, mỗi ảnh trong top-K là 1 chấm đặt theo vị trí frame trong giờ.

Mục đích (UI, không đổi xếp hạng): nhìn 1 lần thấy kết quả DỒN vào giờ nào / đoạn nào — nếu nhiều ảnh top đều rơi vào
cùng 1 khúc thì gần như chắc chắn cảnh nằm ở đó, nên bấm ảnh của khúc ấy trước (gợi ý từ Buổi 10: hiển thị kết quả
theo trục thời gian của lifelog). Chỉ dùng numpy + chuỗi SVG, không phụ thuộc Gradio để test được.
"""
from __future__ import annotations

from html import escape

import numpy as np

# màu theo hạng: top-10 đỏ, 11-30 cam, còn lại xanh (đọc được cả nền sáng lẫn tối)
_BANDS = ((10, "#e5484d", 5.0), (30, "#f5a524", 4.0), (10 ** 9, "#3b82f6", 3.0))


def _band(rank: int):
    for lim, color, rad in _BANDS:
        if rank <= lim:
            return color, rad
    return _BANDS[-1][1], _BANDS[-1][2]


def timeline_svg(video, frame, stem, frames_sorted: dict, rows: list[int], top: int = 60,
                 width: int = 720, row_h: int = 18, sel: int | None = None) -> str:
    """-> chuỗi HTML (1 thẻ <svg>) vẽ vị trí top-`top` ảnh của `rows` theo giờ.

    video/frame/stem: mảng theo chỉ số ảnh (ENGINE.video, ENGINE.frame, meta.stem); frames_sorted: {giờ: frame đã sắp}
    để biết độ dài mỗi giờ. Hàng chỉ vẽ cho các giờ có trong frames_sorted; chấm có <title> = hạng + tên ảnh.
    """
    rows = [int(r) for r in list(rows)[:top]]
    if not rows:
        return ""
    hours = sorted(frames_sorted)
    y_of = {h: i for i, h in enumerate(hours)}
    left, right, pad = 34, 46, 6
    plot_w = width - left - right
    height = pad * 2 + row_h * len(hours)
    hits = {h: 0 for h in hours}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
             f'style="font:11px sans-serif;max-width:{width}px">']
    for h in hours:
        y = pad + y_of[h] * row_h + row_h / 2
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#888">{escape(str(h))}h</text>'
                     f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#8884" stroke-width="1"/>')
    # vẽ hạng thấp trước để chấm hạng cao (đỏ) nằm trên cùng
    for rank, r in sorted(enumerate(rows, 1), key=lambda t: -t[0]):
        h = video[r]
        h = h.item() if hasattr(h, "item") else h
        if h not in y_of:
            continue
        hits[h] += 1
        fs = frames_sorted[h]
        lo, hi = float(fs[0]), float(fs[-1])
        x = left + (0.5 if hi <= lo else (float(frame[r]) - lo) / (hi - lo)) * plot_w
        y = pad + y_of[h] * row_h + row_h / 2
        color, rad = _band(rank)
        ring = ' stroke="#111" stroke-width="2"' if sel is not None and int(sel) == r else ' stroke="#fff8" stroke-width=".5"'
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{color}"{ring}>'
                     f'<title>#{rank} · {escape(str(stem[r]))}</title></circle>')
    for h in hours:
        if hits[h]:
            y = pad + y_of[h] * row_h + row_h / 2
            parts.append(f'<text x="{left + plot_w + 6}" y="{y + 4:.1f}" fill="#888">{hits[h]} ảnh</text>')
    parts.append("</svg>")
    legend = (f'<div style="font:11px sans-serif;color:#888">Vị trí top-{len(rows)} theo giờ (trái = đầu giờ, phải = cuối giờ) · '
              f'<span style="color:{_BANDS[0][1]}">●</span> hạng 1–10 · <span style="color:{_BANDS[1][1]}">●</span> 11–30 · '
              f'<span style="color:{_BANDS[2][1]}">●</span> sau 30 · rê chuột vào chấm để xem tên ảnh</div>')
    return legend + "".join(parts)


def busiest(video, rows: list[int], top: int = 30) -> list[tuple]:
    """-> [(giờ, số ảnh)] trong top-`top`, nhiều nhất trước (dùng cho dòng tóm tắt / test)."""
    hs = [video[int(r)] for r in list(rows)[:top]]
    hs = [h.item() if hasattr(h, "item") else h for h in hs]
    vals, cnt = np.unique(np.array(hs), return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    return [(vals[i].item(), int(cnt[i])) for i in order]
