from src.timehint import DAY_PARTS, day_part_choices, hours_from_parts, parse_hours


def test_choices_show_hour_range():
    assert day_part_choices() == ["Sáng (08–11)", "Trưa (11–14)", "Chiều (13–17)", "Tối (18–20)"]


def test_multi_select_union():
    assert hours_from_parts(["Sáng (08–11)", "Tối (18–20)"]) == [8, 9, 10, 11, 18, 19, 20]
    assert hours_from_parts(["Trưa (11–14)", "Chiều (13–17)"]) == list(range(11, 18))  # trùng giờ 13–14 chỉ tính 1 lần


def test_plain_names_and_junk():
    assert hours_from_parts(["chiều"]) == list(range(13, 18))
    assert hours_from_parts([]) == [] and hours_from_parts(None) == []
    assert hours_from_parts(["đêm", ""]) == []


def test_same_ranges_as_auto_reading():
    # chọn tay 'Tối' phải ra đúng các giờ mà câu 'vào buổi tối' tự đọc được
    for name, phrase in [("Sáng", "vào buổi sáng"), ("Trưa", "buổi trưa"), ("Chiều", "buổi chiều"), ("Tối", "buổi tối")]:
        a, b = DAY_PARTS[name]
        assert hours_from_parts([name]) == list(range(a, b + 1)) == parse_hours(phrase)[0]
