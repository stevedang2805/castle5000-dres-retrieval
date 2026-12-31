# Ước lượng điểm bị mất — tự sinh bởi bench/dres_export.py loss

## Công thức chấm: hồi quy trên bảng điểm của cả 16 đội

Công thức đúng là công thức KIS của VBS (bài giảng Buổi 6) nhân 10: điểm = max(0, 1000 − 500·t/T − 100·w). Hồi quy dưới đây là bản ước lượng đầu, nên các mức TB thấp hơn báo cáo khoảng 6–7 điểm.

- **KIS**: điểm ≈ 1000 − 1.70 × giây − 92 × lần sai trước khi đúng (R² = 0.996, 181 lần đúng)
- **QA**: điểm ≈ 1003 − 1.13 × giây − 86 × lần sai trước khi đúng (R² = 0.997, 94 lần đúng)
- Độ trễ chọn ảnh của đội (trung vị, từ lúc tìm tới lúc nộp đúng): 28 s

## RongChoiw: điểm có thể đạt nếu …

| Câu | Thay đổi | + điểm |
|---|---|---|
| QA01 | bỏ 2 lần nộp sai trước khi đúng | 172 |
| KIS07 | bỏ 2 lần nộp sai trước khi đúng | 184 |
| KIS08 | bỏ 1 lần nộp sai trước khi đúng | 92 |
| QA03 | bỏ 1 lần nộp sai trước khi đúng | 86 |
| QA04 | bỏ 1 lần nộp sai trước khi đúng | 86 |
| QA05 | bỏ 4 lần nộp sai trước khi đúng | 345 |
| KIS02 | ảnh đúng hạng 1 lúc 15s — nộp ngay | 927 |
| KIS05 | ảnh cùng sự kiện (cần tua tới frame BTC nhận) hạng 1 lúc 243s — nộp ngay | 540 |
| KIS10 | ảnh đúng hạng 5 lúc 69s — nộp ngay | 836 |
| KIS13 | ảnh cùng sự kiện (cần tua tới frame BTC nhận) hạng 5 lúc 133s — nộp ngay | 727 |

- Thực tế: TB **445.0** — hạng **13/16**
- (1) Không nộp sai trước khi đúng: TB 488.9 — hạng 11
- (1) + (2) nộp ngay khi đúng ảnh BTC nhận đã ở top-5: TB **569.0** — hạng **9**
- (1) + (2) + (3) có công cụ tua frame để từ ảnh cùng sự kiện tới đúng frame: TB 626.6 — hạng 5

_Ước lượng: giả sử các đội khác giữ nguyên điểm; 'cùng sự kiện' = cùng giờ, lệch ≤ 40 frame (DRES chấp nhận mọi ảnh BTC liệt kê cho sự kiện)._
