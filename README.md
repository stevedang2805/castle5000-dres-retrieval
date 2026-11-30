# Hệ thống truy vấn ảnh + nộp bài DRES (KIS / QA)

Interactive image retrieval + safe submission tool for a DRES 2.x competition on the Castle5000 image set
(Known-Item Search and Question-Answering tasks): SigLIP2 + DFN-CLIP search, event grouping, VLM verification,
person/object index, and a guarded DRES v2 client. Runs on Google Colab (T4). Docs below are in Vietnamese.

**Không kèm dữ liệu ảnh và index** (dữ liệu của BTC). Điền tài khoản DRES vào `config.yaml` trước khi chạy —
đừng commit mật khẩu / session ID.

```
            Colab (GPU)                                 Máy cá nhân (CPU là đủ)
 data/Batch*/*.jpg ──► build_index.py ──► index/ ──copy──► app.py (Gradio) ──► DRES API v2
                       SigLIP2 + DFN-CLIP                  dịch VI→EN, tìm, xem frame lân cận,
                                                           tìm ảnh giống, nộp KIS / QA
```

- **SigLIP2 SO400M** (đa ngôn ngữ, nhận thẳng câu tiếng Việt) + **CLIP DFN-5B ViT-H/14** (tiếng Anh, sau khi dịch).
  Điểm 2 model được chuẩn hoá z-score rồi cộng có trọng số.
- Câu truy vấn dài được tách câu, mã hoá từng câu + cả câu rồi lấy trung bình (CLIP chỉ đọc ~64–77 token).
- Truy vấn chuỗi k sự kiện theo thứ tự thời gian ("A rồi B rồi C") trong cùng giờ/video: thuật toán **ATLAS**
  (quy hoạch động, phạt khoảng cách 2 phía) port từ hệ thống AIC26 — `src/chain.py`.
- Index lưu theo từng phần → thêm Batch1/Batch2 sau chỉ cần chạy lại, không mã hoá lại ảnh cũ.

## 0. Cài đặt (Windows, Python 3.10–3.12)

```bash
cd dres_retrieval
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Card AMD không dùng được CUDA → máy cá nhân chạy CPU. Chỉ phần **mã hoá truy vấn** chạy ở máy (≈0.3–1 s/truy vấn),
phần nặng (mã hoá ảnh) làm trên Colab. Lần chạy đầu sẽ tải trọng số model từ HuggingFace (~8 GB cho 2 model).

## 1. Tạo index trên Colab

1. Up lên Drive `MyDrive/dres/`: `dres_retrieval.zip`, `Batch1.zip`, `Batch2.zip`, `Batch3.zip`.
2. Mở `colab_build_index.ipynb` trên Colab, chọn GPU, chạy lần lượt các cell.
3. Tải `MyDrive/dres/index/` về đặt thành `dres_retrieval/index/`.
4. Đặt ảnh ở `dres_retrieval/data/Batch1/`, `data/Batch2/`, `data/Batch3/` (cùng cấu trúc như trên Colab,
   vì `meta.csv` lưu đường dẫn dạng `Batch3/19_1394.jpg`).

Chạy thử nhanh chỉ với Batch3 trên máy (CPU, không cần Colab): đổi `models` trong `config.yaml` thành
`ViT-B-16-SigLIP2-256` (dòng comment sẵn) rồi `python build_index.py`.
1380 ảnh mất khoảng 2–5 phút trên CPU.

## 2. Cấu hình DRES

Trong `config.yaml`:
```yaml
dres:
  base_url: "http://<địa chỉ trang DRES>"   # đúng host:port bạn đang mở trên trình duyệt
  session_id: "<SessionId ở trang User Profile>"
```
Session hết hạn khi đăng xuất hoặc khi server khởi động lại → BTC khuyên **điền `password`** để code tự đăng nhập
(để trống `session_id` thì app luôn đăng nhập mới mỗi lần chạy).

```bash
python submit.py evals                # phải thấy test, test2 cùng id
python submit.py task <eval_id>       # task đang chạy (tên, nhóm KIStest / QA Test)
```

## 3. Định dạng nộp (đã cấu hình theo quy chế BTC Castle5000)

- **KIS**: `{"mediaItemName": "day1_Kitchen_10_1528", "mediaItemCollectionName": "castle5000"}`
  — tên file `10_1528.jpg` được tự đổi thành `day1_Kitchen_10_1528`. Nộp sai tên sẽ bị lỗi *Could not find media item*.
- **QA**: `{"text": "3"}` — chỉ ghi đáp án ngắn, theo ngôn ngữ của câu hỏi; `3` và `3 người` là 2 bài nộp khác nhau.
  DRES trả `202 INDETERMINATE` = đã nhận, chờ trọng tài chấm.
- App tự đọc `taskType` của task đang chạy và **chặn nộp nhầm loại** (ảnh vào task QA / chữ vào task KIS).
- Mỗi lần nộp sai (KIS sai ảnh, QA bị chấm sai) đều **bị trừ điểm** → đừng nộp thử bừa khi task đang chạy.

Kiểm tra kết nối an toàn (checklist mục 10 của quy chế): nộp khi **chưa có task chạy** → nhận lỗi `400 wrong state`
nghĩa là đăng nhập, Evaluation ID và kết nối đều đúng.

## 4. Chạy giao diện

```bash
python app.py            # mở http://127.0.0.1:7860   (Colab: cell 6, dùng link gradio.live)
```
1. **🔄 Kết nối / làm mới** → app tự chọn evaluation ACTIVE, hiện task hiện tại (KIS hay QA).
2. **📥 Lấy câu hỏi + Tìm**: lấy câu hỏi đang hiện trên Viewer (chỉ khi task RUNNING, rồi báo READY cho DRES
   để không làm kẹt việc bắt đầu task), dịch và tìm luôn. Gợi ý KIS lộ dần → bấm lại khi Viewer hiện thêm.
3. Kết quả mặc định **gom theo sự kiện**: ảnh cùng giờ cách nhau ≤ 30 frame chỉ hiện ảnh điểm cao nhất, `(+n)` =
   số ảnh được gộp (luật KIS: nộp ảnh nào trong sự kiện cũng đúng). Tắt trong *Nâng cao* nếu cần xem từng ảnh.
4. **✅ Kiểm chứng bằng VLM** (tuỳ chọn): Qwen2.5-VL chấm từng ảnh top-N "có khớp MỌI chi tiết không", xếp ảnh
   khớp lên đầu; chạy SAU khi kết quả đầu đã hiện (tick *Tự kiểm chứng* để tự chạy sau mỗi lần tìm).
5. Click 1 ảnh → ảnh lớn, payload, frame lân cận. **🧲 Tìm ảnh giống** (bỏ chính sự kiện đó, thấy lần xuất hiện khác).
   **🔢 Đếm** (accordion): YOLO khoanh và đếm người/vật trong ảnh — bằng chứng cho câu QA đếm số lượng.
6. **Nộp bài** — chỉ máy người nộp của team tick **🔓 Tôi là người nộp bài**. App chặn: task không RUNNING, nộp nhầm
   loại, task đã CORRECT, nộp trùng (sổ ghi `submissions.jsonl` trên Drive, còn sau khi khởi động lại), bấm 2 lần,
   đáp án QA dài > 5 từ, và **nộp lại bài bị lỗi mạng** (server có thể đã nhận — xem Viewer rồi mới tick
   *Bỏ qua cảnh báo*). 202 ⏳ = đang chờ trọng tài, CHƯA phải đúng.
   **QA cùng nghĩa** (`src/qa_match.py`): trọng tài chấm theo nghĩa, nên `3` / `ba` / `3 người` / `three`,
   `đỏ` / `red`, `có` / `yes` bị coi là 1 đáp án. Bài cùng nghĩa đã bị chấm WRONG → **chặn cứng**; đang chờ chấm
   → chặn, chỉ nộp được khi tick *Bỏ qua cảnh báo*. Không bỏ dấu khi so (`bà` ≠ `ba`), `xanh` một mình không quy đổi.

## 4b. Benchmark (chọn cấu hình bằng số đo, không đoán)

`python benchmark.py` (Colab: cell 7) chạy 12 câu KIS có đáp án trong `bench/kis_batch3.jsonl` (giới hạn đọc
`bench/README.md`) và so từng yếu tố: từng model, trọng số, zsum/rrf, câu VI/EN, tách câu, gom sự kiện.
Thêm câu KIS thật đã biết đáp án vào file đó để benchmark đáng tin hơn. `bench/people_proxy.py`: đo gộp nhầm /
tách nhầm của gom người mà không cần nhãn.

## 5. Tab 👥 Người — câu hỏi về người (dùng chung cho mọi task)

Cần chạy 1 lần `python build_people.py` (Colab: cell 4b, ~10–20 phút): YOLO phát hiện mọi người trong mọi ảnh,
lưu embedding **toàn thân** và **vùng đầu** của từng người. Không có gì gắn cứng với 1 câu hỏi cụ thể.

- **Tìm người** theo mô tả ("đàn ông áo sơ mi caro đỏ") → khớp từng người thay vì cả khung hình. Click → ảnh gốc
  khoanh đỏ, có thể **📤 Nộp KIS** ngay trong tab.
- **🧲 Người giống người này**: mọi lần xuất hiện của cùng 1 người (theo quần áo).
- **Thuộc tính người** (ô tuỳ chọn): gõ bất kỳ — `đeo camera trên đầu`, `đeo kính`, `mặc tạp dề`, `đội mũ`, `áo đỏ`…
  App chấm điểm ngay lúc đó (max giữa toàn thân và vùng đầu). Để trống = mọi người.
- **Đếm số người khác nhau** (câu "có bao nhiêu người [có thuộc tính X]…"):
  1. **🖼️ Khung hình có nhiều người (khớp thuộc tính) nhất** → số tối thiểu; đếm lại bằng mắt trên ảnh lớn.
  2. **👥 Gom nhóm** (giữ *Tự chọn ngưỡng*) → bảng nhóm. Máy dùng toàn thân + vùng đầu, nối "vệt" người ở các frame
     liền nhau (chắc chắn cùng người) và tách nhóm có 2 người cùng khung hình (chắc chắn khác người). Click từng dòng, xem "Mọi ảnh của nhóm", gõ nhãn vào cột
     **Người** (cùng người = cùng chữ, lẫn lộn = `x`). App đếm số chữ khác nhau.
  Máy chỉ gom sẵn — **con số cuối cùng phải do người kiểm tra**.

## Mẹo truy vấn với bộ dữ liệu này

Ảnh là camera cố định nhìn xuống căn bếp, khác nhau chủ yếu ở **người, quần áo, hành động, đồ vật**.
- Viết lại câu tiếng Anh ngắn, toàn chi tiết nhìn thấy được: *"man opening the fridge, light sweater with black bottom; another man in a blue sweater"*.
- Bỏ tên riêng ("Thầy Linh") — model không biết ai là ai; thay bằng mô tả trang phục/vị trí.
- Tách thành nhiều ý, tìm từng ý, rồi dùng *Tìm ảnh giống* + frame lân cận để chốt.
- Sự kiện có thứ tự ("… sau đó …") → ô *Sự kiện xảy ra SAU đó* trong *Nâng cao*: **mỗi dòng 1 sự kiện**, mở
  đầu dòng bằng cụm từ nối để đặt khoảng cách (frame ≈ giây): `ngay sau đó`/`liền` 0–10, `rồi`/`sau đó` 0–60,
  `một lúc sau`/`lát sau` 30–300 (tiếng Anh: `right after`, `then`, `later`…); dòng không có cụm từ dùng ô
  *Khoảng cách tối đa*. Hoặc dán cả đề đánh số `E1. … E2. … E3. …` vào ô truy vấn chính. Mỗi chuỗi hiện k ảnh liền
  nhau (`#1 E1`, `#1 E2`…), click ảnh nào cũng xem frame lân cận / nộp được. Khoảng vượt [min, max] bị phạt
  `0.01·Δ²` trên thang z-score — **chưa tinh chỉnh trên Castle5000** (bảng cụm từ lấy từ đề AIC). Kiểm chứng VLM
  tạm tắt ở chế độ chuỗi.
- Lọc theo video khi đã biết chắc video (ô *Chỉ tìm trong video*).

## Hướng cải tiến (khi còn thời gian)

1. **Caption bằng VLM cho cả 5000 ảnh** (chạy 1 lần trên Colab, ~1–2 giờ với Qwen2.5-VL-3B) → tìm BM25 trên caption,
   gộp điểm với CLIP. Giúp với câu hỏi chi tiết (màu áo từng người, đồ vật nhỏ).
2. **Cắt người** (YOLO) rồi embed từng người → truy vấn "người mặc áo len xanh" khớp đúng vùng thay vì cả khung hình.
3. Tinh chỉnh `weight` của 2 model trên vài truy vấn test đã biết đáp án.

## Cấu trúc

```
config.yaml            cấu hình data / model / DRES / định dạng nộp
build_index.py         mã hoá ảnh -> index/emb/<model>/part_*.npy + index/meta.csv
build_people.py        phát hiện người (YOLO) -> index/people/
app.py                 giao diện Gradio
submit.py              nộp bài / thử định dạng từ dòng lệnh (qua lớp bảo vệ, --force để bỏ qua cảnh báo)
benchmark.py           đo R@K / MRR / mức sự kiện trên bộ test có đáp án
src/guard.py           lớp bảo vệ nộp bài + sổ ghi
src/qa_match.py        đáp án QA cùng nghĩa (số ↔ chữ, "3 người" ↔ "3", màu Việt ↔ Anh, có/không ↔ yes/no)
src/chain.py           chuỗi k sự kiện theo thời gian: ATLAS DP + bảng cụm từ nối + đọc đề E1/E2/…
tests/                 pytest (không cần model/ảnh): pip install pytest && python -m pytest
src/objects.py         đếm người/vật trên 1 ảnh (YOLO) có khung
colab_build_index.ipynb
src/encoders.py        open_clip wrapper
src/search.py          tìm kiếm, gộp điểm, truy vấn thời gian, frame lân cận
src/dres.py            client DRES API v2 + Formatter
src/translate.py       dịch VI->EN (Google, dự phòng opus-mt-vi-en offline)
src/vlm.py             trợ lý QA (Qwen2.5-VL)
src/people.py          chỉ mục người: tìm, người giống, gom nhóm đếm người
```

## Đo và nhật ký

- `benchmark.py` (cell 7): KIS trên `bench/kis_all.jsonl` (24 câu, 3 batch), thêm `--vlm-rerank 20` để đo
  kiểm chứng VLM, `--snapshot` / `--compare` để biết câu nào tốt lên / tệ đi giữa 2 lần sửa.
- `bench_qa.py` (cell 7): VLM trả lời đúng bao nhiêu câu QA có đáp án khi đã có đúng ảnh (`bench/qa_set.jsonl`).
- `query_log.jsonl` (cạnh sổ ghi nộp bài trên Drive): app ghi mỗi lần tìm (câu VI/EN, top-30) và mỗi lần nộp
  (ảnh nộp, hạng của nó trong kết quả, số giây từ lần tìm, kết quả DRES). Sau buổi thi, đối chiếu với
  CORRECT/WRONG để có bộ benchmark thật.
