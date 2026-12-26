import numpy as np

from src.timeline import busiest, timeline_svg

VIDEO = np.array([8, 8, 8, 9, 9, 10])
FRAME = np.array([0, 50, 100, 0, 200, 7])
STEM = np.array(["08_0000", "08_0050", "08_0100", "09_0000", "09_0200", "10_0007"])
FS = {8: np.array([0, 50, 100]), 9: np.array([0, 200]), 10: np.array([7])}


def test_rong_khi_khong_co_ket_qua():
    assert timeline_svg(VIDEO, FRAME, STEM, FS, []) == ""


def test_moi_anh_mot_cham_va_tooltip():
    out = timeline_svg(VIDEO, FRAME, STEM, FS, [4, 0, 2])
    assert out.count("<circle") == 3
    assert "#1 · 09_0200" in out and "#2 · 08_0000" in out and "#3 · 08_0100" in out
    assert "2 ảnh" in out and "1 ảnh" in out  # giờ 8 có 2 ảnh, giờ 9 có 1


def test_vi_tri_theo_frame_trong_gio():
    out = timeline_svg(VIDEO, FRAME, STEM, FS, [0, 2], width=134)  # left 34 + plot 54 + right 46
    xs = [float(t.split('"')[0]) for t in out.split('<circle cx="')[1:]]
    # vẽ hạng thấp trước: ảnh frame 100 (cuối giờ) rồi frame 0 (đầu giờ)
    assert xs == [34 + 54, 34]


def test_gio_chi_co_1_frame_dat_giua_va_cat_top():
    out = timeline_svg(VIDEO, FRAME, STEM, FS, [5, 0, 1, 2], top=1, width=134)
    assert out.count("<circle") == 1 and 'cx="61.0"' in out


def test_busiest():
    assert busiest(VIDEO, [0, 3, 1, 4, 2]) == [(8, 3), (9, 2)]
