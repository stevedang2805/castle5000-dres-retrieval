# Ước lượng điểm bị mất — tự sinh bởi bench/dres_export.py loss

## Công thức chấm

Công thức KIS của VBS (bài giảng Buổi 6) nhân 10: điểm = max(0, 1000 − 500·t/T − 100·w), t = giây tới đáp án đúng, T = thời lượng câu (KIS 300 s, QA 480 s), w = số lần sai trước khi đúng.

- Đối chiếu với bảng điểm DRES: 275 lần trả lời đúng của 16 đội, lệch nhiều nhất 0.00 điểm

## Thứ hạng phụ thuộc vào gì (tương quan hạng Spearman với điểm trung bình, 16 đội)

- Số câu KIS đúng: 0.90
- Số lần nộp sai: -0.52
- **Trung vị** thời gian tới đáp án đúng: -0.51 (nếu dùng trung bình thay cho trung vị: -0.36)

Độ trễ chọn ảnh của đội (trung vị, từ lúc tìm tới lúc nộp đúng): **28 s**, được cộng vào thời điểm ảnh đúng xuất hiện ở các mức (2) và (3).

## RongChoiw: điểm có thể đạt nếu …

| Câu | Thay đổi | + điểm |
|---|---|---|
| QA01 | bỏ 2 lần nộp sai trước khi đúng | 200 |
| KIS07 | bỏ 2 lần nộp sai trước khi đúng | 200 |
| KIS08 | bỏ 1 lần nộp sai trước khi đúng | 100 |
| QA03 | bỏ 1 lần nộp sai trước khi đúng | 100 |
| QA04 | bỏ 1 lần nộp sai trước khi đúng | 100 |
| QA05 | bỏ 4 lần nộp sai trước khi đúng | 400 |
| KIS02 | ảnh đúng hạng 1 lúc 15s — nộp sau 28s chọn ảnh | 928 |
| KIS05 | ảnh cùng sự kiện (cần tua tới frame BTC nhận) hạng 1 lúc 243s — nộp sau 28s chọn ảnh | 549 |
| KIS10 | ảnh đúng hạng 5 lúc 69s — nộp sau 28s chọn ảnh | 839 |
| KIS13 | ảnh cùng sự kiện (cần tua tới frame BTC nhận) hạng 5 lúc 133s — nộp sau 28s chọn ảnh | 732 |

- Thực tế: TB **445.0** — hạng **13/16**
- (1) Không nộp sai trước khi đúng: TB 495.0 — hạng 10
- (1) + (2) nộp ngay khi đúng ảnh BTC nhận đã ở top-5: TB **575.3** — hạng **9**
- (1) + (2) + (3) có công cụ tua frame để từ ảnh cùng sự kiện tới đúng frame: TB 633.5 — hạng 5

_Ước lượng: giả sử các đội khác giữ nguyên điểm; 'cùng sự kiện' = cùng giờ, lệch ≤ 40 frame (DRES chấp nhận mọi ảnh BTC liệt kê cho sự kiện)._
