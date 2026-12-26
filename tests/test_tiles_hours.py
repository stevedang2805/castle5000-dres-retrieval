"""Ô ảnh (build_tiles.py + SearchEngine.tile_scores) và đọc giờ từ gợi ý (src/timehint.py) — index giả, không cần model."""
import numpy as np
import pandas as pd
import pytest

from build_tiles import tile_boxes
from src.search import SearchEngine
from src.timehint import PARTS, hour_label, parse_hours, part_hours


class FakeEnc:
    """Câu -> vector one-hot theo từ khoá ('bottle' = trục 0, 'kitchen' = trục 1)."""

    def encode_text(self, texts):
        out = []
        for t in texts:
            v = np.array([("bottle" in t) * 1.0, ("kitchen" in t) * 1.0, 0.01], np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


@pytest.fixture
def engine(tmp_path):
    vids = ["08"] * 3 + ["19"] * 3
    meta = pd.DataFrame({"relpath": [f"B/{v}_{i}.jpg" for i, v in enumerate(vids)], "batch": "B", "video": vids,
                         "frame": list(range(6)), "stem": [f"{v}_{i}" for i, v in enumerate(vids)]})
    E = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (6, 1))  # cả 6 ảnh: toàn cảnh "kitchen" như nhau
    E[3] = [0.3, 0.95, 0.0]                                        # ảnh 3: chai to, thấy hơi rõ ở toàn cảnh
    T = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (6 * 8, 1))
    T[1 * 8 + 5] = [1.0, 0.0, 0.0]                                 # ảnh 1: chai nhỏ, chỉ 1 ô thấy rõ
    for sub, arr in (("emb", E), ("tiles", T)):
        (tmp_path / sub / "m").mkdir(parents=True)
        np.save(tmp_path / sub / "m" / "part_00000000.npy", arr)
    (tmp_path / "tiles" / "m" / "info.json").write_text('{"arch": "x", "tiles": 8}')
    meta.to_csv(tmp_path / "meta.csv", index=False)
    cfg = {"index_dir": str(tmp_path), "data_root": str(tmp_path),
           "models": [{"key": "m", "arch": "x", "pretrained": "y", "weight": 1.0, "query_lang": "en"}]}
    return SearchEngine(cfg, encoder_factory=lambda m: FakeEnc())


def test_tile_boxes_cover_frame():
    b = tile_boxes(1280, 720)
    assert len(b) == 8 and all(x1 - x0 == 448 and y1 - y0 == 448 for x0, y0, x1, y1 in b)
    assert min(x0 for x0, *_ in b) == 0 and max(x1 for *_, x1, _ in b) == 1280
    assert min(y0 for _, y0, *_ in b) == 0 and max(y1 for *_, y1 in b) == 720
    assert tile_boxes(300, 200) == [(0, 0, 300, 200)] * 8  # ảnh nhỏ hơn ô -> lấy cả ảnh


def test_tiles_surface_small_object(engine):
    assert engine.has_tiles
    s0 = engine.text_scores("", "a bottle", tile_weight=0)
    s1 = engine.text_scores("", "a bottle", tile_weight=1.0)
    assert engine.topk(s0, 1)[0][0] == 3   # toàn cảnh: chỉ thấy chai to
    assert engine.topk(s1, 1)[0][0] == 1   # + ô ảnh: chai nhỏ trong 1 ô vượt lên
    assert np.allclose(engine.text_scores("", "a bottle"), s0)  # mặc định (config không có tile_weight) = tắt


def test_tiles_ignored_when_count_mismatch(tmp_path, engine):
    np.save(tmp_path / "tiles" / "m" / "part_00000000.npy", np.zeros((7, 3), np.float32))
    eng = SearchEngine(engine.cfg, encoder_factory=lambda m: FakeEnc())
    assert not eng.has_tiles


def test_apply_hours_filter_and_boost(engine):
    s = np.zeros(engine.N, np.float32)
    _, mk = engine.apply_hours(s, None, [19, 20], "filter")
    assert list(mk) == [False] * 3 + [True] * 3
    s2, mk2 = engine.apply_hours(s, None, [8], 1.0)
    assert mk2 is None and list(s2) == [1.0] * 3 + [0.0] * 3
    s3, mk3 = engine.apply_hours(s, None, [], "filter")
    assert mk3 is None and s3 is s


@pytest.mark.parametrize("text,hours", [
    ("Lúc đó là vào buổi tối", [18, 19, 20]),
    ("Đó là vào bữa sáng", [8, 9, 10, 11]),
    ("Lúc đó khoảng 7 giờ tối. Một người phụ nữ", [18, 19, 20]),
    ("Lúc đó khoảng 3h chiều", [14, 15, 16]),
    ("dọn dẹp sau bữa ăn trưa", [13, 14, 15, 16]),
    ("buổi sáng sớm hoặc tối muộn", [8, 9, 19, 20]),
    ("in the morning", [8, 9, 10, 11]),
    ("áo màu sáng, căn phòng tối, ánh sáng", []),  # 'sáng'/'tối' chỉ màu -> không phải giờ
    ("2 người đàn ông đang nói chuyện", []),
    ("có 10 hộp sữa và 3 ghế", []),                    # 'h'/'g' dính chữ -> không phải giờ
    ("lúc 7 giờ", [18, 19, 20]),                      # camera chỉ quay 08–20 -> 19 giờ
    ("khoảng 8 giờ", [8, 9, 19, 20]),                 # 08 hoặc 20 giờ
    ("lúc 7h30", [18, 19, 20]),
])
def test_parse_hours(text, hours):
    assert parse_hours(text)[0] == hours


def test_hour_label():
    assert hour_label([8, 9, 10, 11, 19, 20]) == "08–11, 19–20"
    assert hour_label([15]) == "15" and hour_label([]) == ""


def test_replay_exam_log(tmp_path, engine):
    import json

    from bench.replay_log import report, replay

    t0 = 1_796_000_000_000  # ms
    export = {"template": {"tasks": [{"id": "t1", "name": "KIS01", "taskGroup": "KIS", "hints": [],
                                      "targets": [{"item": {"name": "day1_Kitchen_08_1"}}]}]},
              "tasks": [{"templateId": "t1", "started": t0, "ended": t0 + 300_000, "submissions": []}]}
    (tmp_path / "ex.json").write_text(json.dumps(export), encoding="utf-8")
    import datetime as dt
    when = dt.datetime.fromtimestamp(t0 / 1000 + 20, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    log = {"ts": when, "kind": "search", "vi": "", "en": "a bottle", "top30": ["19_3"], "dedup": False,
           "filter": {"videos": "", "batches": ""}}
    (tmp_path / "log.jsonl").write_text(json.dumps(log) + "\n", encoding="utf-8")
    df, variants, sanity = replay(engine, tmp_path / "ex.json", tmp_path / "log.jsonl", k=1, gap=0, lag=10)
    best = dict(zip(df["biến thể"], df["hạng ảnh đúng tốt nhất"]))
    assert best["+ ô ảnh"] == 1 and best["GỐC (lúc thi)"] != 1
    pts = dict(zip(df["biến thể"], df["điểm ước lượng"]))
    assert pts["+ ô ảnh"] == round(1000 - 1.70 * 30) and pts["GỐC (lúc thi)"] == 0
    assert sanity == [1.0]  # GỐC ra lại đúng top-1 đã ghi
    report(df, variants, sanity, k=1)


def test_translate_glossary_and_bad_output():
    from src.translate import apply_glossary, looks_bad

    assert apply_glossary("trái thơm") == "pineapple"
    assert apply_glossary("cắt thơm") == "cắt pineapple"
    assert "thơm" in apply_glossary("mùi thơm của bánh")             # 'thơm' = hương thơm, không phải dứa
    assert apply_glossary("Thầy Linh đang rửa chén") == "a person đang rửa chén"
    assert "checkered" in apply_glossary("áo sơ mi kẻ ô") and "toaster" in apply_glossary("máy nướng bánh mì")
    assert apply_glossary("chai nước màu cam") == "orange juice bottle"
    assert apply_glossary("lấy cái chai") == "lấy cái bottle" and "curly hair" in apply_glossary("tóc xoăn")
    assert looks_bad("cắt dứa", "cắt dứa") and looks_bad("a", "- Oh, yeah, yeah, yeah, yeah, yeah, yeah, yeah, yeah")
    assert not looks_bad("covid 19", "Covid-19") and not looks_bad("1 người đàn ông nấu ăn", "A man is cooking.")


def test_repair_glossary_fixes_terms_the_offline_model_mangled():
    """Model offline (yếu) dịch hỏng cả từ tiếng Anh GLOSSARY đã chèn sẵn (vd 'toaster' -> 'carster') — khác Google,
    vốn giữ nguyên. repair_glossary() thêm lại thuật ngữ đúng nếu không còn thấy trong bản dịch (docs/de_xuat_nang_cap.md
    mục 2)."""
    from src.translate import apply_glossary, glossary_terms_used, repair_glossary

    src = apply_glossary("2 quả dứa trên bàn bếp, cắt quả đó")
    assert glossary_terms_used(src) == ["pineapple"]
    assert repair_glossary("two batteries on the counter, cuts out that battery", ["pineapple"]) == \
        "two batteries on the counter, cuts out that battery pineapple"
    assert repair_glossary("A man cuts a pineapple.", ["pineapple"]) == "A man cuts a pineapple."  # còn thấy -> giữ nguyên
    assert repair_glossary("A man cooks.", []) == "A man cooks."


def test_translate_falls_back_when_backends_return_junk(monkeypatch):
    import src.translate as tr

    monkeypatch.setattr(tr, "BACKEND", "auto")
    monkeypatch.setattr(tr, "_google_off_until", 0.0)
    monkeypatch.setattr(tr, "_cache", {})
    monkeypatch.setattr(tr, "_google", lambda t: t)                                  # Google không dịch gì
    monkeypatch.setattr(tr, "_offline", lambda t: "A man cuts a pineapple.")         # offline dịch được
    out, src = tr.translate("người đàn ông cắt dứa")
    assert (out, src) == ("A man cuts a pineapple.", "offline")
    monkeypatch.setattr(tr, "_cache", {})
    monkeypatch.setattr(tr, "_offline", lambda t: "yeah " * 20)
    assert tr.translate("người đàn ông cắt dứa")[1] == "lỗi"                         # cả hai hỏng -> báo lỗi


def test_extent_finds_first_and_last_frame_of_run(tmp_path):
    n = 20
    meta = pd.DataFrame({"relpath": [f"B/08_{i}.jpg" for i in range(n)], "batch": "B", "video": "08",
                         "frame": range(n), "stem": [f"08_{i}" for i in range(n)]})
    meta.to_csv(tmp_path / "meta.csv", index=False)
    (tmp_path / "emb" / "m").mkdir(parents=True)
    np.save(tmp_path / "emb" / "m" / "part_00000000.npy", np.zeros((n, 3), np.float32))
    eng = SearchEngine({"index_dir": str(tmp_path), "data_root": str(tmp_path),
                        "models": [{"key": "m", "arch": "x", "pretrained": "y"}]}, load_text_models=False)
    s = np.zeros(n)
    s[[5, 6, 7, 8, 10, 11]] = [5, 6, 6.5, 6, 5.5, 5.2]   # đoạn 5..11, hụt 1 ảnh (9) giữa chừng
    s[15] = 6.0                                            # cảnh khác ở xa -> không được nối vào
    assert eng.extent(s, 7, margin=1.5, tol=2) == (5, 11)
    assert eng.extent(s, 7, margin=1.5, tol=0) == (5, 8)   # không cho gián đoạn -> dừng ở chỗ hụt
    assert eng.extent(s, 7, margin=0.6, tol=2) == (6, 8)   # khắt khe hơn -> đoạn hẹp hơn
    assert eng.extent(s, 7, margin=0.2, tol=2) == (7, 7)
    assert eng.extent(s, 15, margin=1.0) == (15, 15)


def test_parse_count_range_and_mention():
    from src.timehint import mentioned_count, parse_count_range

    assert parse_count_range("10") == (10, 10) and parse_count_range(" 8-12 ") == (8, 12)
    assert parse_count_range("≥8") == (8, 10**6) and parse_count_range("8+") == (8, 10**6)
    assert parse_count_range("<=3") == (0, 3) and parse_count_range("12-8") == (8, 12)
    assert parse_count_range("") is None and parse_count_range("nhiều") is None
    assert mentioned_count("Có 10 người trong bức ảnh") == 10 and mentioned_count("2 người đàn ông") == 2
    assert mentioned_count("người đàn ông") is None
    assert mentioned_count("1 người đàn ông nâng 1 cái máy tính. Có 4 người trong bức ảnh") == 4  # tổng, không phải nhóm con


def test_mask_nhan_ca_chuoi_lan_danh_sach(engine):
    # ô chọn nhiều giờ trả danh sách; ô gõ tay / log cũ là chuỗi; gõ '8' cũng hiểu là '08'
    assert engine.mask(["19"]).tolist() == [False] * 3 + [True] * 3
    assert engine.mask("08, 19").all() and engine.mask("8").tolist() == [True] * 3 + [False] * 3
    assert engine.mask([]) is None and engine.mask("") is None and engine.mask(None) is None


def test_part_hours_khop_cum_chu():
    assert part_hours(["Sáng (08–11)", "Tối (18–20)"]) == ["08", "09", "10", "11", "18", "19", "20"]
    assert part_hours(["Trưa (11–14)", "Chiều (13–17)"], available=["11", "13", "15"]) == ["11", "13", "15"]
    assert part_hours(None) == [] and part_hours(["lạ"]) == []
    # chọn buổi = gõ 'buổi …' trong câu (cùng khoảng giờ với src/timehint.py)
    for label, phrase in zip(PARTS, ("buổi sáng", "buổi trưa", "buổi chiều", "buổi tối")):
        assert [int(h) for h in part_hours([label])] == parse_hours(phrase)[0]
