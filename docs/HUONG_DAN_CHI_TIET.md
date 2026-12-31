# Hướng dẫn chi tiết từng tính năng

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
Thanh trên cùng dùng chung cho mọi tab: **🔄 Kết nối** (tự chọn evaluation ACTIVE) · **📥 Lấy câu hỏi + Tìm** ·
ô **🔓 Tôi là người nộp bài của team**. *Lấy câu hỏi* đọc câu đang chiếu trên Viewer (chỉ khi task RUNNING, rồi
báo READY cho DRES để không làm kẹt task), điền vào CẢ tab KIS lẫn tab QA, **tự chuyển sang tab đúng loại task**
và chỉ chạy tìm kiếm của tab đó. Nhật ký nộp bài + tuỳ chọn *Bỏ qua cảnh báo* nằm trong mục 📜 cuối trang.

### Tab 🔎 KIS — tìm ảnh
1. Gõ mô tả tiếng Việt → Shift+Enter / **🔎 Tìm** (hoặc sửa câu EN rồi *Tìm bằng câu EN*). Kết quả **gom theo sự kiện**: ảnh cùng giờ
   cách nhau ≤ 30 frame chỉ hiện ảnh điểm cao nhất, `(+n)` = số ảnh được gộp (luật KIS: ảnh nào trong sự kiện cũng đúng).
   Ảnh hạng 1 giữ nguyên qua ≥2 lần tìm liên tiếp → thanh trạng thái hiện **⭐ Ổn định**, gợi ý cân nhắc nộp sớm.
   Lộ thêm chi tiết đề (gợi ý h2, h3…) → gõ vào ô **➕ Gợi ý MỚI vừa lộ** rồi Enter: tự nối vào câu đang gõ và tìm lại ngay,
   không phải gõ lại từ đầu.
2. *Nâng cao*: sự kiện xảy ra SAU đó, lọc giờ/batch, tắt gom sự kiện, số kết quả, **✅ Kiểm chứng bằng VLM** top-N.
3. Click ảnh → ảnh lớn + frame lân cận. **🧲 Tìm ảnh giống** · **📤 Nộp KIS (ảnh này)**.
   **👍 Đúng cảnh (L) / 👎 Không phải (K)**: đánh dấu ảnh đang chọn (gallery hoặc frame lân cận) là đúng/sai cảnh —
   lần **🔎 Tìm tiếp theo** sẽ tự cộng/trừ điểm các ảnh đã đánh dấu (mô phỏng trên đề thi thật, cấu hình chốt: 1 lần 👍
   ảnh cùng cảnh giúp top-5 38% → 52% với β = 1.5, `bench/verify_ui_results.txt`). Bấm lại để bỏ đánh dấu, bấm ảnh trong khung **Đã 👍/👎** để gỡ ra,
   **🗑️ Xoá hết** để làm lại từ đầu. Tắt bằng `search.feedback_weight: 0` trong `config.yaml` nếu không muốn dùng.
   **Tua frame** (sau buổi thi 1/12: lúc thi chỉ xem được ±12 ảnh quanh ảnh chọn nên không với tới cảnh trước/sau):
   thanh **Tua trong giờ** (kéo rồi thả), nút **−30 −10 −3 −1 +1 +3 +10 +30** (đi theo thứ tự thời gian trong giờ),
   **↤ Đầu đoạn khớp / Cuối đoạn khớp ↦** nhảy tới ảnh đầu/cuối của đoạn liền kề còn khớp truy vấn (hoặc còn giống ảnh
   đang chọn nếu chưa gõ gì); *Độ rộng đoạn khớp* nhỏ → đoạn ngắn lại. Hợp với đề kiểu "ảnh đầu tiên … / cuối cùng …".
   Phím tắt (khi con trỏ không ở ô nhập chữ): **← →** = ±1 ảnh, **Shift + ← →** = ±10 ảnh, **L** = 👍, **K** = 👎.
   **Buổi trong ngày** (Sáng 08–11 · Trưa 11–14 · Chiều 13–17 · Tối 18–20, chọn nhiều được) và ô **🕒 Chỉ tìm trong giờ**
   (chọn nhiều giờ): CHỈ tìm trong các giờ đó; để trống = mọi giờ.
   **🕒 Tự đọc giờ từ câu** ('buổi tối', '3h chiều', 'sau bữa trưa') → ưu tiên ảnh trong các giờ đó (`search.hour_hint`:
   số = cộng điểm · `filter` = chỉ giữ giờ đó · 0 = tắt); thanh trạng thái hiện giờ đã đọc. **👤 Số người** (vd `10`,
   `8-12`, `≥8`) lọc theo số người YOLO đếm (cần cell 4b); chú thích dưới mỗi ảnh có `· N👤`; câu có 'Có 10 người' mà
   chưa lọc → app gợi ý khoảng nên thử (máy đếm hay thiếu ở cảnh đông).
   **🔁 Xếp lại bằng reranker** (tuỳ chọn, chỉ có khi đã bật bằng cell 3b của notebook, cần GPU): kết quả tìm hiện ngay như cũ, khoảng 5 giây
   sau 20 sự kiện đầu tự xếp lại. Đã bấm 👍 thì app không tự xếp lại nữa, vì reranker không biết ảnh vừa chọn. Lỗi hoặc thiếu GPU thì giữ thứ tự cũ.
4. **🕒 Duyệt theo giờ** (khi tìm bằng chữ không ra): chọn giờ → xem cả giờ theo thứ tự thời gian, mỗi ~30 frame 1 ảnh,
   mặc định bỏ ảnh không có người (cần cell 4b). Không phụ thuộc model — chắc chắn dùng được.

### Tab ❓ QA — hỏi đáp
1. Gõ câu hỏi (hoặc **📥 Lấy câu hỏi**) → **✨ Trả lời** (Enter). Máy tự nhận loại câu và làm:
   - đếm trong 1 cảnh → tìm cảnh, YOLO đếm + VLM đếm, điền số (vật nhỏ/trong suốt ưu tiên VLM);
   - "đông nhất / nhiều nhất" → xếp toàn bộ ảnh theo số lượng;
   - đếm người KHÁC NHAU cả dữ liệu ("bao nhiêu người đeo camera") → gom người + VLM kiểm tra thuộc tính;
     mở mục 👥 để gộp các ảnh cùng 1 người (máy hay đếm dư);
   - "đang cầm gì" → khoanh đỏ người khớp mô tả, cắt phóng to hỏi VLM (câu về nhiều người: hỏi từng người rồi gộp);
   - giờ → đọc từ tên ảnh; còn lại → hỏi VLM (hành động: 3 khung liên tiếp).
2. Xem ảnh bằng chứng bên phải. Sai cảnh → bấm ảnh đúng trong lưới → **🔁 Trả lời lại với ảnh đang chọn**.
3. Sửa đáp án nếu cần → **📤 Nộp QA**. Công cụ cũ (tìm cảnh tay, 📈, hỏi VLM tay…) ở mục **🔧 Công cụ thủ công**.

**Máy chỉ gợi ý, người phải nhìn ảnh rồi mới nộp.** Trên 36 câu tự soạn, Qwen2.5-VL-3B trả lời đúng 58% khi được đưa đúng ảnh và 47% với ảnh đầu tiên máy tìm được; Qwen3.5-9B (tuỳ chọn, cell 3c) đúng 78% và 61%.
Câu phải đếm qua cả ngày ("cả ngày uống bao nhiêu chai nước?") thì máy không trả lời được từ một ảnh: cả 6 câu QA lúc thi đều là câu đếm, nên hãy xem lần lượt các ảnh.
Số đo: `docs/nang_cap_dot4.md` mục 3.

### Lớp bảo vệ khi nộp (cả KIS và QA)
Chỉ máy người nộp tick 🔓. App chặn: task không RUNNING, nộp nhầm loại, task đã CORRECT, nộp trùng (sổ ghi
`submissions.jsonl` trên Drive, còn sau khi khởi động lại), bấm 2 lần, đáp án QA > 5 từ, và **nộp lại bài bị lỗi
mạng** (server có thể đã nhận — xem Viewer rồi mới tick *Bỏ qua cảnh báo*). 202 ⏳ = đang chờ trọng tài, CHƯA phải đúng.
**QA cùng nghĩa** (`src/qa_match.py`): trọng tài là người đọc đáp án, nên app coi `3` / `ba` / `3 người` / `three`,
`đỏ` / `red`, `có` / `yes` là 1 đáp án. Bài cùng nghĩa đã bị chấm WRONG → **chặn cứng**; đang chờ chấm
→ chặn, chỉ nộp được khi tick *Bỏ qua cảnh báo*. Không bỏ dấu khi so (`bà` ≠ `ba`), `xanh` một mình không quy đổi.
Gửi thêm đáp án **khác** trong 90 giây khi bài trước còn ⏳ → cảnh báo (dễ thành 2 bài sai); chưa tick 🔓 thì đầu trang
hiện biểu ngữ "CHỈ XEM". Mở app là tự kết nối DRES và chọn evaluation ACTIVE.

## 4b. Benchmark & khám phá dữ liệu (chọn cấu hình bằng số đo, không đoán)

- `python bench/explore.py --out eda.html` (Colab: cell 7b): báo cáo HTML về dữ liệu — số ảnh/giờ, độ sáng, số người
  mỗi ảnh (ảnh đông nhất), 80 lớp vật thể (xuất hiện ở bao nhiêu % ảnh, nhiều nhất trong 1 ảnh), ảnh gần trùng,
  số sự kiện, và bảng "loại câu QA → công cụ nên dùng".
- `python benchmark.py` (cell 7): 12 câu KIS có đáp án trong `bench/kis_batch3.jsonl`, so từng yếu tố (model, trọng số,
  zsum/rrf, VI/EN, tách câu, gom sự kiện).
- `python bench/qa_bench.py [--vlm]` (cell 7b): 36 câu QA có đáp án kiểm bằng mắt trong `bench/qa_all.jsonl` (cả 3 batch) — đo
  (A) tìm đúng ảnh bằng chứng (mô tả viết tay / tự tách từ câu hỏi / nguyên câu hỏi), (B) YOLO đếm người đúng bao
  nhiêu, (C) VLM trả lời đúng bao nhiêu khi có ảnh đúng vs ảnh tự tìm, và hỏi cả khung vs hỏi từng người (câu 'đang cầm gì'). Giới hạn: `bench/README.md`.
- `bench/people_proxy.py`: đo gộp nhầm / tách nhầm của gom người mà không cần nhãn.
- `python bench/count_bench.py`: YOLO đếm người so với 22 ảnh đếm bằng mắt (`bench/count_gt.jsonl`). Ngưỡng hiện tại
  (conf 0.3, không bỏ người nhỏ) đúng 20/22; ngưỡng cũ (0.4, bỏ người < 60 px) 16/22 — cell 4b tự phát hiện lại 1 lần.

### Không chạy cell 4b có được không?
Được. Khi chưa có `index/people/`, app tự chạy YOLO **chỉ trên ảnh bạn bấm vào** (+ ±3 khung lân cận; lần đầu tải
model ~40 MB) → đếm, khung bằng chứng, **👥 Hỏi VLM từng người** vẫn dùng được; 📈 xếp hạng được *trong kết quả tìm
cảnh* hoặc *trong giờ đã lọc* (YOLO chạy ngay trên các ảnh đó). Chỉ 3 thứ cần cell 4b: 📈 trên **toàn bộ dữ liệu**, số
đếm hiện sẵn trên mọi ảnh của lưới kết quả, và tab 👥 Người. `--skip-embed` = chỉ chạy phần YOLO (phần lâu nhất là
embedding từng người). Cell 4b chạy tiếp được nếu Colab ngắt giữa chừng.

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

## Cải tiến sau buổi thi — đã đo, kể cả cái KHÔNG dùng

Mọi quyết định bật/tắt dựa trên số đo: chọn trọng số trên **bộ chỉnh** (`bench/kis_all.jsonl`, 24 câu tự gán), rồi báo
số của đúng cấu hình đó trên **đề thi thật** (`bench/kis_official.jsonl`, 16 câu × 6 mốc gợi ý = 96 truy vấn). Bảng số
và cách tái lập: `docs/ket_qua_ablation.md`.

> Số trong hai bảng dưới đo trên chỉ mục ảnh ở máy cá nhân (mốc cấu hình chốt 0.353, hoặc 0.350 khi MRR chỉ tính trong top-30). Chạy lại trên Colab ra 0.348 (KIS11 có 7 ảnh giống hệt nhau, chỉ 6 ảnh là đáp án, ảnh nào đứng đầu tuỳ máy) — **không cộng dồn** số của hai máy.

| Thành phần | Kết quả trên đề thi thật | Trạng thái |
|---|---|---|
| Ô ảnh (8 ô/ảnh, vật nhỏ) + giờ đọc từ câu + ưu tiên số người khớp câu (`bench/ablation.py`) | MRR 0.245 → **0.353**, R@10 0.32 → 0.42; RBP/nDCG@10 cùng chiều | ✅ bật (`tile_weight 0.5, hour_hint 2, count_prior 1`) |
| Bản dịch VI→EN có bảng thuật ngữ dữ liệu (`repair_glossary`) | cấu hình chốt: MRR 0.320 → 0.353; hệ thống lúc thi: vẫn 0.245 | ✅ bật |
| 👍/👎 phản hồi của người dùng (relevance feedback) | mô phỏng 1 lần 👍: top-5 38% → 52% | ✅ bật |
| Gộp sự kiện ±30 frame | sự kiện R@10 0.53 → 0.58 | ✅ bật |
| Tìm chuỗi ATLAS (`src/chain.py`) | 4 chuỗi tự gán: R@1 0.50 → 1.00; 4 câu "sau đó" của đề: không chứng minh được | ✅ nút riêng, không thay tìm thường |
| Bộ điều phối luật (`src/router.py`): nhận câu chuỗi / ảnh đầu-cuối / phủ định → gợi ý thao tác | chỉ gợi ý, không đổi xếp hạng | ✅ gợi ý + nút "🔗" |
| Dải thời gian kết quả theo giờ (`src/timeline.py`) | chỉ hiển thị | ✅ |
| Ô chọn **buổi** (Sáng/Trưa/Chiều/Tối) + ô **🕒 giờ** chọn nhiều (thay ô gõ tay `11,13`) | lọc tay, không đổi xếp hạng khi để trống | ✅ |
| Trọng số "người khớp mô tả" | đề thi 0.353 vs 0.354 (nhiễu), bộ chỉnh −0.04 | ❌ tắt (`person_weight: 0`) |
| Kiểm chứng VLM top-10 (Qwen2.5-VL-3B) | MRR sự kiện 0.396 → 0.376, 22 s/câu | ❌ chỉ còn là nút tham khảo |
| PRF tự động, làm mượt thời gian | tệ hơn | ❌ tắt |
| Gộp sự kiện theo nội dung ảnh | không hơn ±30 frame | ❌ |
| Mô tả ảnh (Florence-2) + BM25 | mô tả quá chung trong 1 căn bếp, không gọi tên đồ vật nhỏ | ❌ dừng sau thử nhỏ |
| LLM viết lại câu truy vấn | Qwen 1.5B (3B hết RAM Colab) đổi sai đồ vật / màu chính ở 7/16 câu đề thi (dứa → xoài, nước cam → nước lọc, thớt → dao) — định tính, chưa đo MRR | ❌ dừng |

**Đợt 2 (12/12)** — model vài tỷ tham số, luật, gắn nhãn, router.

| Thành phần | Kết quả trên đề thi thật | Trạng thái |
|---|---|---|
| Cửa sổ đếm người [n−1, n] thay [n−3, n+1] (theo bộ đếm tay `bench/count_gt.jsonl`) + đọc số lớn nhất trong câu | MRR 0.353 → **0.360**, R@1 0.312 → 0.323, h6 0.478 → 0.510; không lượt nào tụt | ✅ bật (`count_window: [1, 0]`) |
| **Qwen3-VL-Reranker-2B xếp hạng lại top-10** (`bench/rerank_qwen3vl.py`) | bộ chỉnh 0.631 → 0.718, đề thi 0.350 → **0.371**, R@1 0.312 → 0.333 | ✅ qua cả 2 bộ; có trong app dạng tuỳ chọn, cần GPU (đợt 3) |
| Qwen3-VL-Embedding-2B xếp hạng lại top-30 | bộ chỉnh 0.631 → 0.681 nhưng đề thi 0.350 → 0.274 | ❌ |
| MetaCLIP 2 làm model thứ 3 | bộ chỉnh chọn trọng số 0; ép ×0.5: 0.350, R@30 0.521 → 0.479 | ❌ |
| Nhãn người SigLIP2 (giới tính, màu áo) + luật (`src/rules.py`) | bộ chỉnh +0.02, đề thi 0.341–0.350 | ❌ tắt (`rule_weights: {}`) |
| Nhãn vật YOLOE 4.585 lớp + luật vật | bộ chỉnh −0.02, đề thi 0.358 | ❌ tắt |
| Chuẩn hoá hubness NNN; bỏ câu "Sau đó" trước khi đưa vào CLIP | 0.307; 0.347 (R@30 +0.04) | ❌ / ➖ |
| Router chọn trọng số theo câu — trần oracle + router luật cho ô ảnh | trần: luật 0.363, ô ảnh + luật 0.419; router luật thật: bộ chỉnh chọn lại trọng số chung | ❌ (chỉ phân tích) |

Sau đợt 2 (25/12): **Qwen3-VL-Embedding-2B trên cả 5.000 ảnh** làm model thứ 3 → đề thi 0.348 → **0.386**, bộ chỉnh 0.632 → 0.670 (`bench/qwen_test_results.txt`).

Đo gộp 28/12 trên cùng một chỉ mục: 3 model + cửa sổ đếm mới + reranker top-10 → đề thi 0.348 → **0.414** (`bench/combined_results.txt`).

**Đợt 3 (28/12)**: đo lại trên 3 bộ câu, đưa Qwen embedding + reranker top-20 vào app dạng tuỳ chọn. MRR mức sự kiện: đề thi 0.421 → **0.497**,
135 câu mới 0.216 → **0.288**. Bảng đầy đủ, 14 hướng không có lợi (gồm cả CLIP cỡ tỷ tham số) ở `docs/nang_cap_dot3.md`; bản 8B và model hỏi đáp ở `docs/nang_cap_dot4.md`.

## Cấu trúc

```
config.yaml            cấu hình data / model / DRES / định dạng nộp
build_index.py         mã hoá ảnh -> index/emb/<model>/part_*.npy + index/meta.csv
build_people.py        phát hiện người (YOLO) -> index/people/
build_tiles.py         mã hoá 8 ô ảnh/ảnh (vật nhỏ: chai nước cam…) -> index/tiles/<model>/ (Colab cell 4c)
app.py                 giao diện Gradio
submit.py              nộp bài / thử định dạng từ dòng lệnh (qua lớp bảo vệ, --force để bỏ qua cảnh báo)
benchmark.py           đo R@K / MRR / mức sự kiện trên bộ test có đáp án
src/guard.py           lớp bảo vệ nộp bài + sổ ghi
src/qa_match.py        đáp án QA cùng nghĩa (số ↔ chữ, "3 người" ↔ "3", màu Việt ↔ Anh, có/không ↔ yes/no)
src/chain.py           chuỗi k sự kiện theo thời gian: ATLAS DP + bảng cụm từ nối + đọc đề E1/E2/…
src/router.py          bộ điều phối luật: câu gợi ý -> kế hoạch (chuỗi sự kiện, ảnh đầu/cuối, phủ định, tên riêng)
src/timeline.py        dải thời gian kết quả theo giờ (SVG)
src/rules.py           luật đọc từ câu (giới tính, màu áo, vật) — mặc định tắt
bench/ablation.py      thử mọi tổ hợp trọng số trên bộ chỉnh, báo số trên đề thi thật (text_cache, không GPU)
bench/rerank_qwen3vl.py  Qwen3-VL-Reranker xếp lại top-K
bench/final_table.py   bảng số cuối của đợt 3, 3 bộ câu (~1 phút, không cần GPU)
bench/qa_text_eval.py  tab QA: tìm ảnh bằng cách viết câu nào, model nào (~10 giây, không cần GPU)
bench/smoke_qwen_t4.py chạy thử cả cấu hình Qwen trên GPU: thời gian, VRAM, nhường chỗ cho model hỏi đáp
tests/                 pytest (không cần model/ảnh): pip install pytest && python -m pytest
src/objects.py         đếm người/vật trên 1 ảnh (YOLO) có khung
src/qa.py              loại câu QA, tách mô tả cảnh, xếp ảnh đông nhất, chuẩn hoá/so khớp đáp án
bench/explore.py       báo cáo khám phá dữ liệu (HTML)
bench/qa_bench.py      benchmark QA (tìm bằng chứng / đếm YOLO / VLM)
colab_build_index.ipynb
src/encoders.py        open_clip wrapper
src/search.py          tìm kiếm, gộp điểm, truy vấn thời gian, frame lân cận
src/dres.py            client DRES API v2 + Formatter
src/translate.py       dịch VI->EN (bảng thuật ngữ dữ liệu + Google, dự phòng opus-mt-vi-en offline, loại bản dịch hỏng)
src/timehint.py        đọc giờ ('buổi tối', '3h chiều') và số người ('8-12', '≥8') từ chữ
bench/dres_export.py   phân tích file evaluation xuất từ DRES: bảng điểm 16 đội, nhật ký vs đáp án, điểm bị mất
bench/replay_log.py    chạy lại các câu đã gõ lúc thi trên hệ thống mới -> ảnh đúng lên hạng mấy
src/vlm.py             trợ lý QA (Qwen2.5-VL, tuỳ chọn Qwen3.5-9B)
src/qwen_vl.py         (tuỳ chọn, GPU) Qwen3-VL-Embedding + reranker xếp lại top-20
src/gpu.py             chia VRAM: model nào cần thì model khác tạm nhường chỗ
src/people.py          chỉ mục người: tìm, người giống, gom nhóm đếm người
```

## Kiểm chứng số liệu trong báo cáo

Các lệnh dưới chạy lại đúng các bảng số trong báo cáo cuối kỳ, trên 96 truy vấn của đề thi (`bench/kis_official.jsonl`).
Cần `index/` (vector ảnh, ô ảnh, `index/people/people.csv`); vector câu đã lưu sẵn trong file `text_cache` nên không cần GPU.
Notebook `colab_verify.ipynb` chạy cả 3 bước trên Colab (không nộp gì lên DRES).

| Số liệu | Lệnh | Kết quả đã lưu |
|---|---|---|
| Từng cải tiến, cấu hình chốt (MRR 0.245 → 0.348) | `python bench/ablation.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz` | `bench/ablation_recheck.csv` |
| Lọc theo buổi, tua frame, mô phỏng 👍 | `python bench/verify_ui.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz` | `bench/verify_ui_results.txt` |
| Thử Qwen3-VL-Embedding-2B thay/thêm cho DFN | `python bench/qwen_embed.py --repo <thư mục clone QwenLM/Qwen3-VL-Embedding>` (dựng chỉ mục ảnh, GPU) rồi `python bench/qwen_test.py --text-cache bench/text_cache_qwen.npz --no-model` | `bench/qwen_test_results.txt` |
| Đo lại trên 3 bộ câu, mức sự kiện (đợt 3) | `python bench/final_table.py` | `docs/nang_cap_dot3.md` |

Ghi chú: ở KIS11 có 7 ảnh giống hệt nhau nên bằng điểm, trong đó chỉ 6 ảnh nằm trong danh sách đáp án. Ảnh nào đứng đầu tuỳ máy,
nên MRR của cấu hình chốt ra 0.348 hoặc 0.353.

## Đo và nhật ký

- `benchmark.py` (cell 7): KIS trên `bench/kis_all.jsonl` (24 câu, 3 batch), thêm `--vlm-rerank 20` để đo
  kiểm chứng VLM, `--snapshot` / `--compare` để biết câu nào tốt lên / tệ đi giữa 2 lần sửa.
- `bench/qa_bench.py` (cell 7b) chạy trên `bench/qa_all.jsonl`: 36 câu QA (25 câu Batch3 + 11 câu Batch1/2), mỗi câu chỉ tìm trong batch của nó.
- `query_log.jsonl` (cạnh sổ ghi nộp bài trên Drive): app ghi mỗi lần tìm (câu VI/EN, top-30) và mỗi lần nộp
  (ảnh nộp, hạng của nó trong kết quả, số giây từ lần tìm, kết quả DRES). Sau buổi thi, đối chiếu với
  CORRECT/WRONG để có bộ benchmark thật.
