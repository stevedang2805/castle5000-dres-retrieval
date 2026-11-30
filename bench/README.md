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


# Bộ test QA nhỏ (Batch3)

`qa_batch3.jsonl` — 25 câu hỏi kiểu QA do Claude tự đặt sau khi xem ảnh Batch3 ở độ phân giải gốc (29/11/2026).
Mỗi câu có: `question` (tiếng Việt), `type`, `answer` + `accept` (các cách viết được tính đúng), `evidence` (ảnh
chứa đáp án), `scene` / `scene_en` (mô tả cảnh viết tay để đo phần tìm ảnh), `note`.

Loại câu: đếm người trong 1 cảnh (5), đếm vật ngoài COCO (2: đèn thả, quả dứa), đọc chữ / nhãn hiệu (3: test card,
tạp dề W3C, tủ lạnh Samsung), màu (4), **đang cầm gì (5, trong đó 2 câu hỏi về NHIỀU người: 11_971, 11_1003)**,
đang mở gì (1), vị trí (2), hành động (1), có/không (1), thời gian (1). Thêm ngày 29/11 (lần 2): qa20–qa25.

Giới hạn — đọc trước khi tin số liệu:
- 25 câu, 1 người đặt và tự kiểm (Claude), chỉ Batch3. KHÔNG phải câu hỏi của BTC; văn phong thật có thể khác.
- Số người do đếm bằng mắt trên ĐÚNG ảnh `evidence[0]`; khung lân cận có thể chênh ±1.
- Đáp án "thời gian" = giờ trong tên file (13_2481 → 13). Nếu BTC hỏi giờ đồng hồ thật thì cần quy đổi khác.
- Không có câu "đông nhất cả bộ dữ liệu": không đếm tay hết 1380 ảnh được. Quan sát khi xem: giờ 11 có khoảnh khắc
  ≥ 10 người (11_952), YOLO11s chỉ đếm 9 → đây là kiểu câu dễ sai nhất, phải đếm bằng mắt.
- `is_match` chấp nhận câu VLM dài nếu chứa nguyên cụm đáp án; cột "nộp được" mới là điều kiện thật (≤ 5 từ, nộp
  nguyên văn).

Thêm câu QA thật (đã biết đáp án sau mỗi buổi thi thử) vào file này — đó là bộ test đáng tin nhất.
- Chưa có câu "ai", "món ăn", "trước/sau": đáp án của các dạng này khó chấm tự động (nhiều cách diễn đạt).
- Phần C (VLM) CHƯA được đo trong môi trường phát triển (không tải được Qwen) — chỉ chạy được trên Colab (cell 7b).
