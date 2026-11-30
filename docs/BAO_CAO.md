# Báo cáo dự án — Castle5000 DRES Retrieval (cập nhật 30/11/2026)

Team **RongChoiw** · cuộc thi truy vấn ảnh tương tác trên DRES 2.0.5 (`https://dres.2hbread.com`), bộ dữ liệu
Castle5000 (camera bếp cố định), 2 loại task: **KIS** (tìm đúng ảnh) và **QA** (trả lời câu hỏi ≤ 5 từ).
Hệ thống chạy trên Google Colab T4, giao diện Gradio.

## 1. Tóm tắt

| Hạng mục | Trạng thái |
|---|---|
| Tìm ảnh KIS (SigLIP2 + DFN, dịch VI→EN, gom sự kiện) | Dùng thật: task KIS 01 buổi "Test" trả lời đúng (835 điểm) |
| Nộp bài an toàn (khoá quyền, chặn trùng, chặn nộp lại khi lỗi mạng…) | 16/16 tình huống đúng trên DRES giả lập |
| Tab QA 1 nút "✨ Trả lời" | Mới (29–30/11). Chạy đủ luồng với VLM giả; **chưa đo độ chính xác với Qwen-VL thật** |
| Đếm người / vật (YOLO11m) | Dùng được cả khi chưa chạy cell 4b (YOLO chạy trên ảnh đang xem) |
| Đếm người khác nhau cả dữ liệu | Có, nhưng **máy đếm dư** (tách 1 người thành nhiều nhóm) → phải gộp tay |
| Benchmark | KIS 12 câu, QA 25 câu, đo gom người không cần nhãn, báo cáo dữ liệu (EDA) |

## 2. Thay đổi từ lần push trước (de71cd5)

**Tab QA làm lại (theo phản hồi "quá rối")**
- 1 ô câu hỏi + 1 nút **✨ Trả lời**. Máy tự nhận loại câu (`src/qa.py`) và chọn cách làm:

  | Loại câu | Máy làm |
  |---|---|
  | Đếm trong 1 cảnh ("khi …, có bao nhiêu người") | tìm cảnh → YOLO đếm + VLM đếm → điền số lớn hơn |
  | Đếm không nói cảnh ("có bao nhiêu chai nước") | xếp toàn bộ ảnh theo số vật đó, nhiều nhất trước |
  | Đông nhất / nhiều nhất; "lúc nào nhiều … nhất" | như trên; câu hỏi thời điểm → điền giờ của ảnh |
  | Người khác nhau cả dữ liệu ("bao nhiêu người đeo camera") | gom người → VLM kiểm thuộc tính từng nhóm → bấm để gộp ảnh trùng |
  | Đang cầm gì (1 người) | khoanh đỏ người khớp mô tả nhất, cắt phóng to, hỏi VLM |
  | Đang cầm gì (nhiều người) | hỏi từng người rồi gộp câu trả lời |
  | Giờ | đọc từ tên ảnh (`13_2481` → 13) |
  | Màu, chữ, hành động, vị trí, món ăn… | hỏi VLM (hành động: 3 khung liên tiếp) |

- Giải thích kết quả theo 3 dòng *Máy đã làm / Kết quả / Bạn cần*; ảnh sai cảnh → bấm ảnh đúng → **🔁 Trả lời lại**.
- Nút **🟥 Hiện khung đỏ**; vật YOLO không biết (thùng rác, đèn…) thì không vẽ khung.
- Công cụ thủ công (tìm cảnh tay, 📈 ảnh nhiều nhất, hỏi VLM tay, tìm 1 người, gom nhóm thủ công) gom vào mục đóng sẵn.
- Tab 👥 Người cũ được gộp vào tab QA.

**Sửa lỗi**
- Bàn phím macOS gõ tiếng Việt dạng tách dấu (NFD) → regex không nhận ra "bao nhiêu" → nhận sai loại câu; đáp án
  QA cũng bị gửi dạng NFD. Đã chuẩn hoá NFC ở mọi đầu vào và trước khi nộp.
- VLM tràn bộ nhớ T4 khi hỏi 5 khung → chia ngân sách điểm ảnh theo số ảnh, bắt lỗi OOM.
- Ô "Đếm gì" giữ loại vật của câu trước → khung vẽ sai vật. Giờ đặt lại theo từng câu hỏi.

**Hạ tầng**
- `build_people.py`: chạy tiếp được khi Colab ngắt (lưu tiến độ mỗi 512 ảnh), `--skip-embed` (chỉ YOLO), tự bỏ qua
  nếu đã chạy xong; ghi `people.csv` ngay sau phần phát hiện.
- Không chạy cell 4b vẫn đếm được: `src/objects.py` chạy YOLO trên ảnh đang xem (+ ±3 khung lân cận).
- `bench/explore.py`: báo cáo HTML về dữ liệu. `bench/qa_bench.py` + `bench/qa_batch3.jsonl`: benchmark QA.
- Link `gradio.live` hay hỏng trên Colab (máy chủ Gradio từ chối IP) → hướng dẫn dùng Cloudflare tunnel (mục 5).

## 3. Kết quả đã đo (không có số nào được ước đoán)

Môi trường đo: máy phát triển không có GPU, **không tải được SigLIP2/DFN/Qwen** → dùng CLIP ViT-B/32 + B/16 nhỏ,
YOLO11s/11m, Batch3 (1380 ảnh). Số dưới đây **không** đại diện cho cấu hình thật trên Colab.

**Dữ liệu Batch3** (`docs/eda_batch3.html`): 4 giờ (10, 11, 13, 19), ~367 ảnh/giờ; giờ 10 gần như bếp trống
(8/358 ảnh có người); trung bình 2,1 người/ảnh, 37% ảnh không có ai; 338 sự kiện (gom 30 frame). Khoảnh khắc đông
nhất ở giờ 11 (≥ 10 người đếm bằng mắt ở 11_952, YOLO11s đếm 9).

**KIS** (12 câu tự gán nhãn): gom sự kiện tăng MRR theo sự kiện 0,232 → 0,267; khác biệt giữa các cách trộn model
nằm trong nhiễu.

**QA — bộ 19 câu đầu (nay 25 câu)**
- Nhận loại câu: 19/19 (bộ 25 câu: 25/25).
- Tìm đúng ảnh bằng chứng với model nhỏ chỉ-tiếng-Anh, dịch lỗi: R@10 = 0,19 (câu tiếng Việt) và 0,38 (câu tiếng Anh
  viết tay). Rất thấp vì model thử nghiệm không hiểu tiếng Việt — cần đo lại trên Colab với SigLIP2 + DFN.
- YOLO11s đếm người trên đúng ảnh: khớp 3/5 câu, các lần sai đều **đếm thiếu** ở cảnh đông (8/9, 5/6).
  Lấy số lớn nhất trong ±3 khung: sửa 1 câu nhưng làm sai 1 câu khác → không tốt hơn.
- YOLO11m @960 (cấu hình Colab) đếm 19_3094: 9 người = đếm bằng mắt.
- **Phần VLM (Qwen2.5-VL-3B) chưa đo** — chạy cell 7b trên Colab để có số.

**Gom người** (proxy không nhãn, ViT-B/32): ngưỡng tự chọn + tracklet + tách theo khung: gộp nhầm 0%, tách nhầm 10,9%.
Đếm người khác nhau trên Batch3: máy ra 32 nhóm, nhìn lưới ảnh thấy nhiều nhóm là cùng 1 người (vd #3 và #19)
→ con số tự động **cao hơn thực tế**, bắt buộc gộp tay.

## 4. Hạn chế đã biết

- YOLO (COCO) bỏ sót vật nhỏ / trong suốt (cốc nước, bình nhựa) và có lúc nhận nhầm (cuộn giấy → chai).
  Quy tắc "lấy số lớn hơn giữa YOLO và VLM" là phỏng đoán, chưa đo.
- Vật ngoài 80 lớp COCO (đèn, dứa, thùng rác) chỉ dựa vào VLM. Đã thử YOLO-World (đếm theo chữ) nhưng môi trường
  phát triển không tải được model CLIP nó cần → chưa tích hợp.
- Đếm người khác nhau: máy tách 1 người thành nhiều nhóm khi đổi tư thế / bị che.
- Bộ test KIS 12 câu và QA 25 câu do Claude tự đặt và tự kiểm bằng mắt, chỉ trên Batch3 — không phải câu của BTC.
  Câu thật sau mỗi buổi thi thử nên được thêm vào `bench/`.
- Câu "đang cầm gì" của 1 người: máy chọn người theo độ khớp mô tả — có thể khoanh nhầm người, phải xem ảnh.

## 5. Cách chạy trên Colab

1. Cell 1 → 2 → 3 (mount Drive, cài thư viện + giải nén code/dữ liệu, cấu hình + mật khẩu DRES).
2. Cell 4 (index ảnh) — chỉ lần đầu. Cell 4b (người/vật) tuỳ chọn; `--skip-embed` cho nhanh.
3. Mở app. `gradio.live` hỏng thì dùng cell sau (thay cell 6):

```python
!pkill -f app.py; pkill -f cloudflared
%cd /content/dres_retrieval
!rm -rf /content/index && cp -r $DRIVE/index /content/index
cfg['index_dir'] = '/content/index'
yaml.safe_dump(cfg, open('/content/dres_retrieval/config.run.yaml', 'w'), allow_unicode=True, sort_keys=False)
!nohup python app.py --config config.run.yaml > /content/app.log 2>&1 &
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared; chmod +x /content/cloudflared
!nohup /content/cloudflared tunnel --url http://127.0.0.1:7860 > /content/cf.log 2>&1 &
import time; time.sleep(120)
!grep -o 'https://[a-z0-9-]*\.trycloudflare.com' /content/cf.log
```

   Không chạy song song cell 6 và cell này (2 app cùng lúc làm đầy GPU).
4. Cell 7 / 7b: benchmark KIS / QA + báo cáo dữ liệu (dừng app trước).

## 6. Việc tiếp theo nên làm

1. Chạy cell 7b trên Colab để có số đo VLM thật (hỏi cả khung vs hỏi từng người, theo loại câu).
2. Thêm câu hỏi thật sau các buổi thi thử vào `bench/qa_batch3.jsonl` / `bench/kis_batch3.jsonl`.
3. Thử YOLO-World trên Colab cho vật ngoài COCO và vật trong suốt.
4. Cải thiện gộp nhóm người (ràng buộc không cùng xuất hiện trong 1 khung + so sánh bằng VLM).

![Tab QA](qa_tab.jpg)
