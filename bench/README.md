# Bộ test KIS nhỏ (Batch3)

`kis_batch3.jsonl` — 12 câu hỏi kiểu KIS do Claude tự viết sau khi xem ảnh Batch3 (22/11/2026).
`targets` = mọi frame trong Batch3 thoả mô tả (đã xem ±5 frame quanh mỗi khoảnh khắc) — theo luật,
nộp frame nào trong sự kiện cũng đúng.

Giới hạn — đọc trước khi tin số liệu:
- Chỉ 12 câu, chỉ Batch3 (1380 ảnh). Benchmark tự giới hạn tìm kiếm trong Batch3, vì ảnh ở Batch1/2
  có thể cũng khớp mô tả mà chưa ai kiểm tra.
- Do 1 người (Claude) viết và gán nhãn; frame lân cận ngoài ±5 không được kiểm tra hết.
- Câu hỏi thật của BTC có thể khác văn phong. Hãy thêm câu KIS thật đã biết đáp án (từ buổi luyện tập)
  vào file này — đó mới là bộ test đáng tin nhất.
- Câu KIS mẫu trên Viewer ("người đàn ông mở cửa tủ lạnh… thầy Linh áo len xanh") KHÔNG có trong bộ này
  vì chưa có đáp án được DRES xác nhận.
