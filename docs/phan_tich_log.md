# Nhật ký lúc thi so với đáp án BTC — tự sinh bởi bench/dres_export.py log

Ảnh đúng 'cùng sự kiện' = cùng giờ, lệch ≤ 40 frame. Chỉ tính các lần tìm trong tab KIS (top-30 được ghi lại).

| Câu | Lần tìm | Ảnh đúng lần đầu vào top-30 | Hạng tốt nhất (ảnh / sự kiện) | Lần nộp (hạng ảnh nộp) | Kết quả | Nhóm lỗi |
|---|---|---|---|---|---|---|
| KIS01 | 5 | – | – / – | 20_2923 (1), 12_422 (4) | ❌ | C. máy không đưa ảnh đúng vào top-30 |
| KIS02 | 6 | 15s (hạng 1) | 1 / 1 | — không nộp | ❌ | A. máy đã đưa ảnh đúng lên top-5 — người chọn sai / không nộp |
| KIS03 | 8 | 176s (hạng 29) | – / 18 | 14_680 (1), 14_605 (6), 09_2018 (3) | ❌ | B. đúng sự kiện nhưng hạng thấp / lệch frame (đầu-cuối sự kiện) |
| KIS04 | 12 | – | – / – | 19_2842 (7) | ❌ | C. máy không đưa ảnh đúng vào top-30 |
| KIS05 | 6 | 66s (hạng 27) | 27 / 1 | 09_2984 (2), 20_799 (64), 20_879 (6), 12_2692 (22), 14_208 (60), 15_2021 (2) | ❌ | A. máy đã đưa ảnh đúng lên top-5 — người chọn sai / không nộp |
| KIS06 | 2 | 13s (hạng 1) | 1 / 1 | 20_3449 (1) | ✅ | đúng |
| KIS07 | 6 | 57s (hạng 27) | 5 / 5 | 08_353 (7), 09_990 (–), 09_2868 (5) | ✅ | đúng |
| KIS08 | 9 | 81s (hạng 15) | 30 / 12 | 19_3322 (39), 19_3449 (1) | ✅ | đúng |
| KIS09 | 3 | 29s (hạng 1) | 1 / 1 | 08_353 (1) | ✅ | đúng |
| KIS10 | 9 | 68s (hạng 16) | 1 / 1 | 19_2731 (2), 16_2899 (14), 15_1394 (86) | ❌ | A. máy đã đưa ảnh đúng lên top-5 — người chọn sai / không nộp |
| KIS11 | 7 | 11s (hạng 1) | 1 / 1 | 08_90 (4) | ✅ | đúng |
| KIS12 | 3 | – | – / – | 19_806 (78) | ✅ | đúng |
| KIS13 | 11 | 79s (hạng 21) | – / 5 | 08_1387 (72), 13_2610 (19), 08_1901 (–), 13_2226 (–) | ❌ | B. đúng sự kiện nhưng hạng thấp / lệch frame (đầu-cuối sự kiện) |
| KIS14 | 4 | – | – / – | 15_365 (–) | ✅ | đúng |
| KIS15 | 6 | 240s (hạng 11) | – / 11 | 17_2347 (–), 17_1968 (–), 15_0 (1) | ❌ | B. đúng sự kiện nhưng hạng thấp / lệch frame (đầu-cuối sự kiện) |
| KIS16 | 10 | 65s (hạng 14) | – / 14 | 20_2015 (–) | ❌ | B. đúng sự kiện nhưng hạng thấp / lệch frame (đầu-cuối sự kiện) |

## Cách đội dùng hệ thống lúc thi

- Lần tìm tab KIS: 133; dùng lọc giờ: 0; dùng tìm chuỗi 'SAU đó': 0; duyệt theo giờ: 5.
- Lần bấm nộp bị chặn (chưa tick quyền nộp / chưa chọn evaluation / trùng): 18 — ⏭️ 7, ⚠️ 7, 🔒  4
- Bản dịch hỏng (dài bất thường hoặc không dịch): 6 — 'covid 19' → 'covid 19'; 'miếng dứa' → 'miếng dứa'; 'cắt dứa' → 'cắt dứa'; 'cắt dứa' → 'cắt dứa'; 'cắt chanh' → 'cắt chanh'; 'trái thơm' → '- Oh, yeah, yeah, yeah, yeah, yeah. - Ye'

Nhóm lỗi: A: 3, B: 4, C: 2, đúng: 7
