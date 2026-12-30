"""Tách mô tả cảnh khỏi câu hỏi (src/qa.scene_query): chỉ bỏ từ để hỏi, không được cắt mất nội dung."""
import pytest

from src.qa import scene_query


@pytest.mark.parametrize("cau, canh", [
    # 6 câu QA của đề thi: bản cũ cắt từ "bao nhiêu" tới hết câu nên QA06 chỉ còn "Tổng cộng", QA03 còn "Cả ngày hôm đó uống"
    ("Có bao nhiêu người đã rửa chén chính trong ngày?", "người đã rửa chén chính"),
    ("Có bao nhiêu quả dứa trên bàn?", "quả dứa trên bàn"),
    ("Cả ngày hôm đó uống bao nhiêu chai nước lớn?", "uống chai nước lớn"),
    ("Quả dứa được cắt làm mấy miếng?", "Quả dứa được cắt làm miếng"),
    ("1 người đàn ông mặc áo thun xanh đang cắt những quả chanh, hỏi ông ấy cắt bao nhiêu quả?",
     "1 người đàn ông mặc áo thun xanh đang cắt những quả chanh"),
    ("Tổng cộng bao nhiêu lát bánh mì được nướng cho bữa sáng?", "lát bánh mì được nướng cho bữa sáng"),
    # phần đứng sau từ để hỏi phải còn
    ("Người đàn ông đi sát camera đang cầm vật gì màu cam?", "Người đàn ông đi sát camera đang cầm vật màu cam"),
    ("Buổi tối, người phụ nữ tóc đen dài đang làm gì ở bồn rửa?", "Buổi tối, người phụ nữ tóc đen dài ở bồn rửa"),
    # từ để hỏi ở cuối câu
    ("Màn hình laptop được giơ trước camera đang hiển thị gì?", "Màn hình laptop được giơ trước camera"),
    ("Hai quả dứa được đặt ở đâu?", "Hai quả dứa"),
    ("Tủ lạnh trong bếp là của hãng nào?", "Tủ lạnh trong bếp"),
    ("Màn hình kiểm tra (test card) xuất hiện trong video giờ nào?", "Màn hình kiểm tra (test card)"),
    # đếm người: vế trước đã tả cảnh có người thì bỏ vế hỏi, không thì phải giữ
    ("Khi người đàn ông mở tủ lạnh, có bao nhiêu người trong bếp?", "người đàn ông mở tủ lạnh"),
    ("Có bao nhiêu người trong bếp?", "người trong bếp"),
    ("Hỏi có bao nhiêu người trong bếp?", "người trong bếp"),
    ("Buổi tối có bao nhiêu người trong bếp?", "Buổi tối người trong bếp"),
    ("Ai đang rửa bát?", "người đang rửa bát"),
    ("how many big water bottle?", "big water bottle"),
])
def test_chi_bo_tu_de_hoi(cau, canh):
    assert scene_query(cau) == canh


def test_khong_bao_gio_tra_ve_rong_khi_co_cau_hoi():
    assert scene_query("Mấy giờ?") == "Mấy giờ"
    assert scene_query("") == scene_query("  ") == ""
