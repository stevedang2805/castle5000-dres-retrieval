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

## Bản mở rộng (29/11/2026)

- `kis_all.jsonl` — 24 câu KIS: 12 câu cũ (Batch3) + 12 câu mới trên Batch1/Batch2 (giờ 08, 09, 12, 14, 15,
  16, 18, 20). Câu mới được viết bằng cách **xem ảnh trực tiếp**, không nhìn kết quả tìm kiếm của hệ thống
  (tránh vòng lặp tự xác nhận — bài học AIC26). Mỗi câu vẫn chỉ tìm trong batch của nó (`batch`).
- `qa_set.jsonl` — 11 câu QA có đáp án (màu, vật, đếm, chữ), mỗi câu kèm frame đáp án và danh sách đáp án
  chấp nhận. Đo bằng `bench_qa.py`: VLM được đưa đúng ảnh, chỉ đo khâu trả lời.
- Màn hình test card "CASTLE 2024 Dataset" xuất hiện ở **3 giờ** (08, 13, 20): câu `testcard` chỉ đúng khi
  giới hạn trong Batch3. Câu hỏi thật về test card sẽ có nhiều đáp án đúng.
- Snapshot: `benchmark.py --snapshot snap.json` lưu hạng sự kiện + top-10 từng câu; lần sau thêm
  `--compare snap.json` để thấy câu nào tốt lên / tệ đi sau khi sửa (không cần nhìn bảng tổng).
- Vẫn là bộ nhỏ, do 1 người gán nhãn: dùng để so tương đối giữa 2 cấu hình, không phải độ chính xác tuyệt đối.
  Nguồn đáng tin hơn: câu thật đã được DRES chấm CORRECT (xem `query_log.jsonl` + `submissions.jsonl`).
- `chain_set.jsonl` — 4 câu chuỗi "A rồi B (rồi C)" (giờ 08, 12, 15, 20), mỗi sự kiện có đáp án riêng.
  `benchmark.py --chain bench/chain_set.jsonl` so ATLAS (α = 0.01 và 0.05) với cách cũ chỉ tìm câu của sự kiện cuối.
- Biến thể `+ người x0.5 / x1.0`: cộng điểm "người khớp mô tả nhất trong ảnh" (chỉ mục người) vào điểm ảnh.
  Mặc định tắt (`search.person_weight: 0` trong config.yaml); chỉ bật nếu benchmark cho thấy có lợi.
- `analyze_log.py` — sau buổi thi: ghép `query_log.jsonl` với `submissions.jsonl`, in từng lần nộp (hạng, thời gian,
  kết quả) và xuất các câu KIS đã được DRES chấm CORRECT thành câu benchmark (`--export`).
