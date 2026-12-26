"""Bộ điều phối mức 0 (src/router.py): câu lấy NGUYÊN VĂN từ đề thi 01/12 (bench/kis_official.jsonl, mốc gợi ý cuối)."""
from src import chain, router

KIS01 = ("2 người đàn ông đang nói chuyện với nhau. Một người mặt áo xanh còn 1 người mặt áo xám. Còn có 1 cô gái ở bên ghế sofa. "
         "2 người đàn ông đang quay mặt vào bếp. Sau đó anh áo xanh đi nói chuyện với cô gái áo trắng. Lúc đó là vào buổi tối")
KIS03 = ("1 người đàn ông đang đứng nấu ăn. Anh ấy nấu ăn 1 mình mà không có ai nấu cùng. Có 2 cái thớt trên bàn, cùng với 2 cái chảo. "
         "Sau đó thì có 1 người phụ nữ vào phụ giúp. Đó là vào bữa sáng")
KIS05 = ("2 người đàn ông đứng đối diện nhau trong nhà bếp, trong đó có  1 người rửa chén. Trước đó, người đang ông mặt sơ mi sám cầm 1 ấm trà. "
         "Sau đó có thêm 1 người đàn ông tới đứng nói chuyện. 1 người đàn ông mặc áo thun xanh có chữ sau lưng. Lúc đó là vào buổi chiều")
KIS08 = ("Thầy Linh đang rửa chén. Lúc đó khoảng 7 giờ tối. Một người phụ nữ đang dùng tay sửa camera. "
         "Và 1 người đàn ông mặt áo sơ mi trắng đứng sau thầy. Một người đàn ông nữa đang mở tủ bếp. "
         "Đó là bức ảnh cuối cùng trong sự kiện thầy rửa chén.")
KIS11 = ("1 bức ảnh rất cổ điển. Thường được dùng làm phông nền trên TV hồi xưa khi không có gì để chiếu. Họa tiết 1 vài ô vuông với các dòng kẻ trắng. "
         "Có 1 hình tròn ở giữa. Với dòng chữ CASTLE 2024 Dataset. Có thể tìm thấy vào buổi sáng sớm hoặc tối muộn")
KIS13 = ("Ai đã lấy đĩa cheese của tôi? 1 đĩa cheese màu cam để trên bàn cạnh cái máy nướng bánh mì đang để 1 khay giấy bạc lên. "
         "Đó là tấm hình cuối cùng tôi thấy đĩa cheese ở đó. Hình như có 1 ai đang xếp ly vào tủ. Lúc đó là vào buổi chiều")
KIS14 = ("1 người đàn ông vắt 1 chiếc khăn lên vai. Chiếc khăn có màu đỏ hồng, với họa tiết ô vuông. "
         "Người đàn ông này đang cuối xuống để vứt gì vào sọt rác. Có vẻ như cả nhóm người đang dọn dẹp sau bữa ăn trưa")
KIS15 = ("1 ấm trà màu đỏ và trắng, để bên cạnh 1 gói trà hiệu Barry Tea. Nó vừa được lau chùi và để lên bàn trà (ảnh đầu tiên trên bàn trà). "
         "Nó được lau chùi bởi 1 người đàn ông mặc áo thun xanh. Lúc đó khoảng 3h chiều")
KIS16 = ("Có 2 quả dứa trên bàn bếp. Nhưng 1 người đàn ông cầm 1 quả lên và đưa cho người đàn ông còn lại xem. "
         "Sau đó anh ấy cắt quả dứa đó ra. Tìm ảnh quả dứa đang được đưa lên cho người kia xem")
ALL = {"KIS01": KIS01, "KIS03": KIS03, "KIS05": KIS05, "KIS08": KIS08, "KIS11": KIS11, "KIS13": KIS13, "KIS14": KIS14,
       "KIS15": KIS15, "KIS16": KIS16}


def test_chain_detected_only_where_expected():
    chains = {k for k, t in ALL.items() if router.plan(t).is_chain}
    assert chains == {"KIS01", "KIS03", "KIS05", "KIS16"}


def test_chain_events_and_time_sentence():
    p = router.plan(KIS01)
    assert len(p.events) == 2 and p.gaps == ["sau đó"]
    assert p.events[1].startswith("anh áo xanh đi nói chuyện")  # cụm nối đã bỏ khỏi câu
    assert "buổi tối" not in " ".join(p.events) and p.time_text == "Lúc đó là vào buổi tối"
    e1, rest = p.chain_boxes()
    assert e1.startswith("2 người đàn ông") and rest.endswith("Lúc đó là vào buổi tối")  # giờ gắn vào sự kiện cuối
    p3 = router.plan(KIS03)
    assert p3.events[1].startswith("có 1 người phụ nữ")  # 'Sau đó thì' bỏ cả 'thì'


def test_before_cue_puts_event_first():
    p = router.plan(KIS05)
    assert len(p.events) == 3
    assert "ấm trà" in p.events[0] and "rửa chén" in p.events[1] and p.events[2].startswith("có thêm 1 người")
    assert p.gaps == ["", "sau đó"]


def test_chain_boxes_parse_with_existing_chain_code():
    """Nội dung 2 ô phải đúng định dạng mà app (_events) đọc: dòng đầu -> cụm nối + câu, mỗi dòng 1 sự kiện."""
    for text, n in ((KIS01, 2), (KIS05, 3), (KIS16, 2)):
        p = router.plan(text)
        e1, rest = p.chain_boxes()
        nxt, nxt_gaps = chain.parse_events(rest)
        p0, nxt[0] = chain.split_leading_gap_phrase(nxt[0])
        events, gaps = [e1] + nxt, [p0] + nxt_gaps
        assert len(events) == n and len(gaps) == n - 1
        assert [chain.translate_gap_phrase(g) if g else None for g in gaps][-1] == (0.0, 60.0)  # 'sau đó' = 0–60 s


def test_mid_sentence_cue():
    p = router.plan("Người đàn ông mở tủ lạnh, sau đó đóng lại và đi ra. Lúc đó là vào buổi sáng")
    assert p.events == ["Người đàn ông mở tủ lạnh", "đóng lại và đi ra."] and p.gaps == ["sau đó"]
    assert not router.plan("Anh ấy nhảy lên rồi tiếp đất").is_chain  # 'rồi' giữa câu KHÔNG phải cụm nối


def test_no_cue_no_chain():
    for text in (KIS08, KIS11, KIS13, KIS14, KIS15, "", "   "):
        p = router.plan(text)
        assert not p.is_chain and p.events == [] and p.chain_boxes()[1] == ""


def test_position_cues():
    assert router.plan(KIS08).position == "last" and "cuối cùng" in router.plan(KIS08).position_cue
    assert router.plan(KIS13).position == "last"
    assert router.plan(KIS15).position == "first"
    assert router.plan("Đây là tấm cuối còn thấy đĩa cheese").position == "last"
    assert router.plan("first image on the tea table").position == "first"
    for k in ("KIS01", "KIS03", "KIS05", "KIS11", "KIS14", "KIS16"):  # kể cả 'cuối xuống' (gõ sai 'cúi xuống') ở KIS14
        assert router.plan(ALL[k]).position is None, k


def test_negation_narrow():
    assert router.plan(KIS03).negation == ["1 mình", "không có ai"]
    assert router.plan("một người đàn ông ở một mình trong bếp").negation == ["một mình"]
    assert router.plan(KIS11).negation == []  # 'khi không có gì để chiếu' là nghĩa khác, không phải phủ định hình ảnh
    assert router.plan("Có 4 người, không có ai ngồi").negation == ["không có ai"]


def test_names_hours_people_pass_through():
    p = router.plan(KIS08)
    assert p.names == ["Thầy Linh"]
    assert 19 in p.hours and "7 giờ tối" in " ".join(p.hour_cues)
    assert router.plan("Có 10 người trong bức ảnh").people == 10
    assert router.plan(KIS01).names == []


def test_notes_and_summary():
    assert router.plan(KIS11).notes() == "" and router.plan(KIS11).summary() == {}
    n = router.plan(KIS01).notes()
    assert "CHUỖI 2 sự kiện" in n and "🔗 Tìm chuỗi theo gợi ý" in n
    assert "Cuối đoạn khớp" in router.plan(KIS13).notes() and "Đầu đoạn khớp" in router.plan(KIS15).notes()
    assert "Số người" in router.plan(KIS03).notes()
    assert router.plan(KIS03).summary() == {"chain": 2, "negation": ["1 mình", "không có ai"], "people": 1}


def test_event_texts_khop_chain_boxes():
    """event_texts() = các sự kiện không kèm cụm nối; ghép với gaps phải ra đúng nội dung 2 ô của app."""
    p = router.plan("Một người đứng nấu ăn. Sau đó có một người phụ nữ vào phụ giúp. Đó là vào bữa sáng")
    assert p.is_chain
    ev = p.event_texts()
    assert len(ev) == len(p.events) >= 2
    assert ev[-1].endswith(p.time_text) if p.time_text else True
    first, rest = p.chain_boxes()
    assert first == ev[0]
    for line, g, e in zip(rest.split("\n"), p.gaps, ev[1:]):
        assert line == (f"{g}, {e}" if g else e)
    assert router.plan("Một người đứng nấu ăn trong bếp").event_texts() == ["Một người đứng nấu ăn trong bếp"]
