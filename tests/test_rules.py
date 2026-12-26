import numpy as np
import pandas as pd

from src.rules import RuleScorer, main_event, parse


def test_gender_counts():
    p = parse("5 người đang ở trong nhà bếp. Gồm 1 nữ và 4 nam.")
    assert (p.n_women, p.n_men) == (1, 4)
    p = parse("Có 10 người trong bức ảnh, trong đó có 2 nữ.")
    assert p.n_women == 2
    assert parse("Một người phụ nữ đang rửa bát").n_women == 1


def test_clothes_with_gender_and_typos():
    p = parse("2 người đàn ông đang nói chuyện. Một người mặt áo xanh còn 1 người mặt áo xám.")
    colors = [c["colors"] for c in p.clothes]
    assert any("gray" in c for c in colors) and any("blue" in c for c in colors)
    assert not any("gray" in c and "blue" in c for c in colors)  # 'còn' tách 2 cụm áo
    p = parse("1 người đàn ông mặc áo sơ mi kẻ ô")
    assert p.clothes[0]["gender"] == "man" and "plaid" in p.clothes[0]["pattern"]
    p = parse("Một người phụ nữ tóc dài mặc áo trắng dài tay và váy đen")
    assert p.clothes == [{"gender": "woman", "colors": ["white"], "pattern": []}]


def test_other_events_are_dropped():
    t = "1 người đàn ông đang đứng nấu ăn. Sau đó thì có 1 người phụ nữ vào phụ giúp."
    assert "phụ nữ" not in main_event(t.lower())
    assert parse(t).n_women == 0


def test_objects_and_alone():
    p = parse("Anh ấy nấu ăn 1 mình. Cửa tủ lạnh mở, trên bàn có máy tính")
    assert p.alone and {"refrigerator", "laptop"} <= set(p.objects)
    assert parse("2 người đàn ông đang nói chuyện với nhau").empty() is False
    assert parse("1 bức ảnh rất cổ điển").empty()


def test_scorer_prefers_matching_image():
    # ảnh 0: 1 nam áo xanh; ảnh 1: 1 nữ áo trắng; ảnh 2: không người
    colors = ["white", "blue", "gray"]
    attrs = {"p_woman": np.array([0.1, 0.9]), "p_color": np.array([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1]]),
             "colors": np.array(colors), "p_pattern": np.array([[0.0, 1.0], [0.0, 1.0]]),
             "patterns": np.array(["plaid", "plain"])}
    objs = pd.DataFrame({"row": [2], "name": ["refrigerator"], "conf": [0.9]})
    rs = RuleScorer(3, np.array([0, 1]), attrs, objs)
    f = rs.features(parse("người phụ nữ mặc áo trắng"))
    assert f["cloth"].argmax() == 1 and f["gender"][1] > f["gender"][0]
    f = rs.features(parse("người đàn ông mặc áo xanh"))
    assert f["cloth"].argmax() == 0
    f = rs.features(parse("cửa tủ lạnh đang mở"))
    assert f["obj"].argmax() == 2
    assert not rs.features(parse("một bức ảnh cổ điển"))["cloth"].any()


def test_open_objects_outside_coco():
    from src.rules import OpenObjectScorer, open_object_groups

    assert open_object_groups("Có 2 quả dứa trên bàn bếp. Sau đó anh ấy cắt quả dứa đó ra.") == [["pineapple"]]
    assert open_object_groups("Có 2 cái thớt trên bàn, cùng với 2 cái chảo.") == [["cutting board"], ["frying pan", "pan", "wok"]]
    # "bàn trà" không phải gói trà; "rửa chén bát" là bồn rửa, không phải cái bát
    assert open_object_groups("ấm trà để lên bàn trà") == [["tea pot"]]
    assert open_object_groups("đang dọn dẹp hay rửa chén bát") == [["kitchen sink", "sink"]]
    objs = pd.DataFrame({"row": [0, 1, 1, 2], "name": ["pineapple", "pineapple", "bottle", "bottle"],
                         "conf": [0.9, 0.3, 0.8, 0.8], "x1": 0, "y1": 0, "x2": 1, "y2": 1})
    f = OpenObjectScorer(4, objs).features("quả dứa trên bàn")
    assert f[0] > f[1] > f[2] == 0


def test_rule_boost_reads_index_files(tmp_path):
    from src.rules import RuleBoost

    d = tmp_path / "people"
    d.mkdir()
    pd.DataFrame({"row": [0, 1, 1], "conf": [0.9, 0.9, 0.9]}).to_csv(d / "people.csv", index=False)
    np.savez(d / "attrs_siglip2.npz", p_woman=np.array([0.9, 0.1, 0.1]),
             p_color=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]), colors=np.array(["white", "blue"]),
             p_pattern=np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]), patterns=np.array(["plaid", "plain"]))
    pd.DataFrame({"row": [2], "name": ["refrigerator"], "conf": [0.9], "x1": 0, "y1": 0, "x2": 1, "y2": 1}).to_csv(
        d / "objects.csv", index=False)
    pd.DataFrame({"row": [0], "name": ["pineapple"], "conf": [0.8], "x1": 0, "y1": 0, "x2": 1, "y2": 1}).to_csv(
        d / "yoloe_objects.csv", index=False)
    rb = RuleBoost(tmp_path, 3)
    s, note = rb.scores("2 người đàn ông mặc áo xanh", {"gender": 1.0, "cloth": 1.0})
    assert s[1] > s[0] and "nam" in note
    s, note = rb.scores("có 1 quả dứa trên bàn", {"oobj": 1.0})
    assert s[0] > 0 and s[1] == s[2] == 0 and "pineapple" in note
    s, _ = rb.scores("có 1 quả dứa trên bàn", {})
    assert not s.any()
