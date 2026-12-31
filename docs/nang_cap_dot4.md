# Nâng cấp đợt 4 — LLM API, tab hỏi đáp, bản 8B (30/12/2026)

_Tiếp nối `docs/nang_cap_dot3.md`. Không nộp gì lên DRES. Khoảng trong ngoặc vuông là khoảng 90% khi rút lại theo câu hoặc theo cảnh. Bảng thứ hai của mục 3.1 chạy lại được trên máy
không có GPU, khoảng 10 giây: `python bench/qa_text_eval.py`._

## 0. Tóm tắt

- **Cấu hình tìm ảnh tốt nhất vẫn là cấu hình D của đợt 3** (SigLIP2 + DFN + Qwen3-VL-Embedding-2B, rồi Qwen3-VL-Reranker-2B xếp lại
  20 sự kiện đầu): MRR theo sự kiện trên đề thi 0,497, so với 0,421 của cấu hình đang bật.
- **Cấu hình đó đã chạy trọn trên T4 thật**, gồm cả lúc nhường GPU cho model hỏi đáp (mục 1). Phép thử gọi thẳng các hàm của app; giao diện trên Colab (cell 3b rồi cell 6) thì chưa bấm thử.
- **Dùng Claude Opus 5.6 qua API để mô tả ảnh rồi tìm bằng chữ: không giúp.** Mức tăng chưa vượt được mô tả gán ngẫu nhiên. Hướng này dừng (mục 2).
- **Tab hỏi đáp có một lỗi tách câu, đã sửa.** Câu "Tổng cộng bao nhiêu lát bánh mì…" trước đây chỉ còn chữ "Tổng cộng" khi đem đi tìm. Trên 30 câu tự soạn, MRR tìm đúng ảnh tăng 0,370 → 0,417 (mục 3.1).
  Thêm Qwen vào tab này không giúp, nên không thêm.
- **Trả lời khi được đưa đúng ảnh: Qwen2.5-VL-3B đúng 21/36 câu, Qwen3.5-9B nén 4-bit đúng 28, Claude Opus 5.6 qua API đúng 34** (mục 3.2). Qwen3.5-9B miễn phí, có trong app ở dạng tuỳ chọn (cell 3c). Mô hình qua API tốn tiền nên không đưa vào app.
- **Bản 8B nén 4-bit của Qwen: không hơn bản 2B** ở cả vai trò tìm ảnh lẫn xếp lại, theo luật đã chốt trước khi có điểm (mục 4, 5). Giữ bản 2B.
- **Đợt đo cuối (mục 8): cả bốn hướng còn lại đều không hơn rõ** — ảnh 1280 px, bản 8B không nén, Qwen3.5-9B chấm có/không, lớp thích nghi học từ mô tả ảnh.
  Phần nâng cấp model dừng ở đây; cấu hình D là cấu hình cuối.

## 1. Chạy thử trên T4

`bench/smoke_qwen_t4.py`, 6 câu đề thi ở mốc gợi ý cuối. Log: `bench/dot4/ket_qua_gpu_30-12.txt`, phần 3.

| Việc | Kết quả |
|---|---|
| Nạp chỉ mục và 3 model tìm ảnh | 105 s |
| Tìm một câu | 0,5–0,7 s (câu đầu 6,6 s) |
| Xếp lại 20 sự kiện | 5,1–5,5 s (câu đầu 38,3 s vì phải nạp reranker) |
| Chuyển sang model hỏi đáp, lần đầu | 50,6 s, gồm cả nạp model |
| Quay lại reranker sau khi hỏi đáp | 24,0 s, gồm nạp lại model và chấm 5 ảnh |
| VRAM cao nhất | 12,0 GB khi tìm và xếp lại, 13,6 GB khi hỏi đáp |

- Hạng của sự kiện đúng trước → sau khi xếp lại: KIS02 3 → 5, KIS03 8 → 2, KIS05 và KIS06 giữ hạng 1, KIS01 và KIS04 vẫn ngoài top-20.
  Sáu câu là quá ít để kết luận; số đo đầy đủ nằm ở đợt 3.
- **Lần chạy trọn đầu tiên bị dừng vì hết RAM hệ thống** (12,7 GB, chỉ còn trống khoảng 0,6 GB sau khi nạp chỉ mục). `src/gpu.py` nay trả lại RAM cho hệ điều hành sau mỗi
  lần nạp model, và lần chạy sau đó qua hết. Lần sau đó cũng có sẵn model trên đĩa, nên chưa tách được riêng tác dụng của bản sửa.

## 2. Mô tả ảnh bằng Claude Opus 5.6 (API) rồi tìm bằng chữ — không dùng

Claude Opus 5.6 (`claude-opus-5-6`, gọi qua API của Anthropic) viết mô tả có cấu trúc cho từng ảnh (số người, từng người, đồ vật kèm chữ đọc được, bối cảnh), chạy theo lô nên giá còn
một nửa. **Hết 14,7 USD cho 1.483 ảnh** thì tài khoản hết tiền, chưa đủ 3.617 ảnh đại diện. Vì vậy chỉ xếp hạng trong 2.140 ảnh có mô tả (tính cả khung hình
gần y hệt) và chỉ đo 60 câu có đáp án nằm trong đó: dev 33 câu / 11 cảnh, tune 3 câu, đề thi 24 câu / 4 cảnh.

| MRR mức ảnh | dev | đề thi |
|---|---|---|
| 3 model, chưa có mô tả | 0,324 | 0,521 |
| Cộng điểm mô tả (cách tốt nhất trên dev + tune) | 0,345 | 0,531 |
| Mức tăng | +0,020 [−0,001; +0,044] | +0,010 [0,000; +0,028] |
| Mô tả gán **ngẫu nhiên**, 40 lần: mức "tăng" cao nhất | **+0,076** | +0,007 |

- Trên dev, mô tả thật còn thua lần may mắn nhất của mô tả ngẫu nhiên. Luật đặt trước là phải vượt mức nhiễu trên cả hai bộ, nên **không dùng**.
- Mẫu nhỏ (15 cảnh), nên kết luận đúng là "chưa thấy lợi ích đủ lớn", không phải "chắc chắn vô ích". Mô tả nốt phần còn lại tốn thêm khoảng 21 USD
  (ước tính theo giá đã trả) và không có dấu hiệu nào cho thấy đáng.
- Hai lần thử trước theo hướng này cũng không có lợi: Florence-2 + BM25 (04/12) và nhãn mở YOLOE (12/12).

## 3. Tab hỏi đáp (QA)

Bộ đo: `bench/qa_all.jsonl`, 36 câu soạn có công cụ AI hỗ trợ và kiểm bằng mắt, 30 câu có cảnh cụ thể.
**Bộ này không giống đề thi.** Cả 6 câu QA lúc thi đều là câu **đếm**, trong đó có câu phải đếm qua cả ngày ("cả ngày hôm đó uống bao nhiêu chai nước lớn?").
Loại này máy không tự trả lời được từ một ảnh; lúc thi nhóm đúng 6/6 chủ yếu nhờ người xem ảnh. Vì vậy số dưới đây chỉ để so các cách làm với nhau.

### 3.1 Tìm ảnh để trả lời

Tab QA tự lấy phần tả cảnh trong câu hỏi rồi mới tìm ảnh. **Cách tách cũ cắt từ chữ để hỏi tới hết câu**, nên mất luôn phần tả cảnh đứng sau chữ đó.
Lỗi này lộ ra khi thử với đề thi thật; cách mới chỉ bỏ đúng các chữ để hỏi (`src/qa.py`, `scene_query`):

| Câu QA lúc thi | Cách cũ còn lại | Cách mới còn lại |
|---|---|---|
| QA03 "Cả ngày hôm đó uống bao nhiêu chai nước lớn?" | Cả ngày hôm đó uống | uống chai nước lớn |
| QA06 "Tổng cộng bao nhiêu lát bánh mì được nướng cho bữa sáng?" | Tổng cộng | lát bánh mì được nướng cho bữa sáng |

Với QA06, 6 kết quả đầu của cách cũ đều là ảnh bảng màu thử camera, còn của cách mới đều có máy nướng bánh mì, 4 ảnh có bánh trên đĩa (xem bằng mắt;
file xuất của DRES không có ảnh đáp án cho câu QA).

Đo trên 30 câu có cảnh cụ thể, mức sự kiện, mỗi câu tìm trong batch của nó:

| Câu chữ đem đi tìm | R@1 | R@5 | R@10 | MRR, 2 CLIP (đang dùng) | MRR, thêm Qwen 2B |
|---|---|---|---|---|---|
| Máy tách, cách cũ | 0,30 | 0,43 | 0,50 | 0,370 | 0,369 |
| **Máy tách, cách mới** | 0,33 | 0,50 | 0,60 | **0,417** | 0,407 |
| Nguyên câu hỏi | 0,33 | 0,47 | 0,57 | 0,401 | 0,427 |
| Người tự gõ cảnh, tiếng Việt | 0,43 | 0,70 | 0,80 | 0,550 | 0,476 |
| Người tự gõ cảnh, tiếng Anh | 0,40 | 0,67 | 0,73 | 0,543 | 0,501 |

- **Cách mới hơn cách cũ 0,047 [+0,009; +0,105]**: 7 câu tốt lên, 1 câu kém đi (hạng 53 → 55), nên đã thay. Luật được viết khi đã đọc 36 câu này và 6 câu đề thi, nên con số
  hơi lạc quan. So với dùng nguyên câu hỏi thì chưa phân biệt được (+0,017 [−0,028; +0,063]).
- **Thêm Qwen embedding không giúp** (−0,010 [−0,028; +0,005] với cách tách mới), nên tab QA giữ 2 model CLIP như đang chạy.
- **Người tự gõ cảnh vẫn tốt hơn máy tách: R@5 0,70 so với 0,50.** Câu tự gõ có thêm chi tiết nhìn thấy trong ảnh, có câu chứa cả đáp án, nên đây là mức trần. Khi thi, nếu ảnh máy tìm
  không đúng cảnh thì mở "🔧 Công cụ thủ công" và tự gõ cảnh.

### 3.2 Trả lời khi đã có ảnh

Số câu đúng trên 36 câu, T4, cách tách câu mới (`python bench/qa_vlm.py cham bench/dot4/qa_vlm/*.json --chi-tiet`):

| Model | Đúng ảnh bằng chứng | Ảnh đầu tiên tìm được | 3 ảnh đầu | Giây/câu | VRAM |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B (mặc định) | 21 | 17 | 13 | 1,3–1,5 | 7,9 GB |
| Qwen3-VL-4B | 27 | 19 | 16 | 1,1–1,2 | 9,4 GB |
| Qwen3-VL-8B nén 4-bit | 27 | 20 | 20 | 1,7–1,9 | 8,1 GB |
| Qwen3.5-4B | 25 | 21 | 22 | 1,4 | 9,4 GB |
| Qwen3.5-4B nén 4-bit | 25 | 18 | 20 | 1,4–1,6 | 4,3 GB |
| **Qwen3.5-9B nén 4-bit** (tuỳ chọn, cell 3c) | **28** | **22** | **22** | 1,9 | 9,3 GB |
| Claude Opus 5.6 qua API (tốn tiền) | 34 | chưa đo | chưa đo | 1,7 | – |

- **Qwen3.5-9B nén 4-bit tốt nhất trong các model miễn phí.** So với bản 3B: đúng ảnh thêm 9 câu, mất 2 (kiểm định dấu p = 0,065); ảnh đầu tiên thêm 5, mất 0 (p = 0,062);
  3 ảnh thêm 9, mất 0 (p = 0,004). Với 1 ảnh thì chưa chắc chắn, và đây là model tốt nhất trong 5 lựa chọn nên con số hơi lạc quan. Vì vậy để ở dạng tuỳ chọn.
- **Đã chạy thử trong app trên T4** cùng 3 model tìm ảnh và reranker (`bench/smoke_qwen_t4.py`, log `bench/dot4/thu_app_qwen35_9b.txt`): không lỗi, VRAM cao nhất 12,8 GB.
  Cell 3c nén model một lần (khoảng 4 phút, gồm tải 19 GB) rồi lưu ra đĩa, vì T4 không giữ được cùng lúc model hỏi đáp và reranker:

  | Thời gian chờ | Nạp từ bản gốc | Nạp từ bản nén sẵn (cell 3c) |
  |---|---|---|
  | Riêng việc nạp model hỏi đáp | 90 s | 21 s |
  | Chuyển từ KIS sang hỏi đáp, lần đầu | 336 s, gồm tải model | 48 s |
  | Quay lại hỏi đáp các lần sau | chưa đo | 33 s |

  Bản nén sẵn trả lời giống hệt ở cả 108 lượt hỏi (36 câu × 3 cách đưa ảnh). Số đo lấy trên Kaggle; đĩa của Colab có thể nhanh hoặc chậm hơn.
- **Đã sửa lỗi chạy chậm:** trên T4, `torch.cuda.is_bf16_supported()` trả True dù card chỉ giả lập kiểu bf16. App vì thế chạy bf16; đổi sang fp16 thì cùng model 3B giảm từ 6,7 còn 1,3 giây mỗi câu,
  số câu đúng 20 và 21.
- Đưa 3 ảnh làm bản 3B tệ hơn (17 → 13); Qwen3.5-9B thì không đổi. App vẫn chỉ đưa ảnh đầu tiên.
- Lần đo sáng 30/12 với cách tách câu cũ: bản 3B đúng 21, 16, 12 câu.
- Phần lớn câu và đáp án cũng do Claude soạn (bản cũ hơn), nên con số 34/36 có thể thiên vị cho mô hình này. Chênh lệch 13 câu thì khó chỉ do thiên vị.
- **Đếm người bằng YOLO đúng 6/6** trên ảnh bằng chứng ở ngưỡng 0,3 và 0,4. Qwen2.5-VL-3B và Qwen3.5-9B đều đếm thiếu ở 3/6 câu, không câu nào đếm thừa. Luật "lấy số lớn hơn giữa YOLO và VLM" của app vì vậy
  cho đúng 6/6. Lấy số lớn nhất của ±3 khung lân cận thì còn 5/6.
- Hỏi riêng từng người cho câu "đang cầm gì": Qwen đúng 3/7, không hơn cách hỏi cả ảnh (4/7).

## 4. Nén 4-bit làm lệch điểm reranker, và cách trộn chịu được độ lệch đó

T4 (15 GB VRAM) chỉ chứa được bản 8B khi nén 4-bit. Đo trước trên bản 2B, cùng thư viện, 4 cặp câu–ảnh:

| | Điểm (0–1) |
|---|---|
| Không nén, GPU | 0,578 · 0,486 · 0,576 · 0,404 |
| Nén 4-bit | 0,245 · 0,180 · 0,247 · 0,129 |

- Mọi điểm tụt mạnh, nhưng quy ra logit thì gần như trừ đi cùng một lượng (1,42 đến 1,52). Hai ảnh đầu vốn gần bằng điểm thì đổi chỗ cho nhau.
- App trộn điểm tìm kiếm với điểm reranker sau khi chuẩn hoá z-score. Z-score của **logit** không đổi khi mọi điểm cùng dịch một lượng; z-score của **xác suất** thì đổi.
  Giả lập độ lệch 1,44 trên điểm 2B đã lưu, top-20, β = 0,6, mức sự kiện:

| Cách trộn | dev | tune | đề thi |
|---|---|---|---|
| Xác suất, không lệch (đang dùng) | 0,288 | 0,838 | 0,497 |
| Logit, lệch hay không đều như nhau | 0,297 | 0,838 | 0,497 |
| Xác suất, bị lệch 1,44 | 0,297 | 0,804 | 0,485 |

- **Bản nén thì trộn theo logit**: `rerank.logit` tự bật khi có `rerank.quant`. Bản 2B không nén giữ cách trộn cũ, vì logit chỉ hơn 0,009 trên dev và 0,001 trên đề thi, nằm trong nhiễu.

## 5. Bản 8B nén 4-bit — đã đo, không thay bản 2B

Chạy ngày 30/12 trên Kaggle (2 GPU T4, 72 phút cho cả ba phần). Mức sự kiện, đủ 255 câu và 5.000 ảnh:

| Reranker, xếp lại 20 sự kiện, β = 0,6 | dev | tune | đề thi |
|---|---|---|---|
| Chưa xếp lại | 0,216 | 0,797 | 0,470 |
| **2B không nén (cấu hình D)** | **0,288** | **0,838** | 0,497 |
| 8B nén 4-bit, trộn logit (phép thử chính) | 0,258 | 0,808 | **0,510** |
| 8B nén 4-bit, trộn xác suất (phép thử phụ) | 0,250 | 0,812 | 0,502 |
| Chênh của phép thử chính so với 2B | −0,030 [−0,062; +0,000] | −0,030 [−0,108; +0,049] | +0,014 [−0,026; +0,053] |

| Embedding, chưa xếp lại | dev | tune | đề thi |
|---|---|---|---|
| 2 CLIP | 0,216 | 0,725 | 0,421 |
| **2 CLIP + Qwen 2B (đang dùng trong D)** | **0,216** | **0,797** | **0,470** |
| 2 CLIP + Qwen 8B nén 4-bit | 0,207 | 0,722 | 0,455 |
| 2 CLIP + cả hai bản Qwen | 0,198 | 0,775 | 0,459 |

- **Giữ bản 2B ở cả hai vai trò.** Luật chốt trước khi có điểm: chỉ thay nếu khoảng 90% của mức chênh nằm trên 0 ở cả dev lẫn đề thi. Reranker 8B hơn chút ít trên đề thi
  nhưng nằm trong nhiễu, và kém đi trên dev lẫn tune. Embedding 8B không hơn ở bộ nào.
- Reranker 8B còn chậm hơn: 0,79 s mỗi ảnh, tức khoảng 16 s cho 20 sự kiện, so với khoảng 5,3 s của bản 2B.
- Bảng trên là của **bản nén 4-bit**. Reranker 8B không nén chạy được khi chia ra 2 GPU T4, đo sau đó ở mục 8: cũng không hơn. Embedding 8B không nén thì chưa đo.
- Gộp và đo lại: `python bench/gop_8b.py <thư mục chứa zip kết quả>`. Kết quả in ra: `bench/dot4/do_8b_reranker.txt`, `do_8b_embedding.txt`.

**Lưu ý khi tải model:** kho `Qwen/Qwen3-VL-Reranker-8B` trên Hugging Face khai báo thư mục `1_CausalScoreHead` nhưng lại chứa `1_LogitScore`, nên nạp thẳng sẽ tải 17 GB rồi báo lỗi.
`src/qwen_vl.py` (`reranker_path`) sửa chỗ này, và lần chạy trên Kaggle đã qua đúng chỗ đó.

## 6. Còn gì để làm nữa không

| Hướng | Trạng thái |
|---|---|
| Dò trọng số, luật, cách gộp | dừng: mức tăng còn lại nhỏ hơn nhiễu (đợt 3, mục 1.2) |
| CLIP lớn hơn, reranker xuống 40 sự kiện | đã đo, không giúp (đợt 3, mục 3) |
| Mô tả ảnh bằng Claude Opus 5.6 (API) | đã đo, không giúp (mục 2) |
| Bản 8B nén 4-bit | đã đo, không giúp (mục 5) |
| Ảnh 1280 px, reranker 8B không nén, Qwen3.5-9B có/không, lớp thích nghi | đã đo, không hướng nào hơn rõ (mục 8). **Cấu hình D là điểm dừng** |
| Model hỏi đáp mạnh hơn cho tab QA | Qwen3.5-9B miễn phí, có ích, đã có trong app (mục 3.2). Claude Opus 5.6 đúng nhiều hơn nữa nhưng tốn tiền |
| Thêm câu hỏi thật có đáp án, luyện 👍 và nộp sớm | không cần model mới, vẫn là việc có ích nhất |

## 7. Dữ liệu đi kèm

`bench/dot4/`: `ket_qua_gpu_30-12.txt` (kết quả in ra của lần chạy T4 sáng 30/12: mô tả ảnh, tab QA, chạy thử), `qa_cau.json` (5 cách viết của 36 câu + 6 câu đề thi và bản dịch
opus-mt), `qa_vectors.npz` (vector của các câu đó cho 3 model), `qa_vlm/` (câu trả lời của 6 cách chạy model hỏi đáp + bản bf16), `rerank_scores_8b_vi.json` (điểm reranker 8B),
`do_8b_*.txt` (kết quả so bản 8B), `rerank_scores_2b_1280_vi.json`, `rerank_scores_8b_fp16_vi.json`, `vlm_qwen35_9b_co_khong_vi.json` và `do_dot_cuoi.txt` (đợt đo cuối, mục 8), `thu_app_qwen35_9b.txt` (chạy thử app với Qwen3.5-9B). Test tự động: 190, đều qua.

## 8. Đợt đo cuối trước khi đóng — luật chốt lúc 19:17 ngày 30/12, trước khi có điểm nào

Bốn hướng cuối cùng còn chưa thử mà có thể chạy trong hạn mức Kaggle. Mốc so là cấu hình D (reranker 2B, ảnh 896 px, 20 sự kiện, β = 0,6): 0,288 | 0,838 | 0,497 (dev | tune | đề thi).
Mỗi hướng có đúng **một phép thử chính**, không dò lại K hay β. Luật như mọi lần: chỉ đổi nếu khoảng 90% của mức chênh nằm trên 0 ở **cả dev lẫn đề thi**.

| Hướng | Cách làm | Phép thử chính | Vì sao đáng thử |
|---|---|---|---|
| a. Reranker 2B, ảnh gốc 1280 px | cùng 20 sự kiện, chỉ đổi cạnh dài 896 → 1280 | trộn xác suất, như D | từ 640 lên 896 px cả ba bộ đều tăng |
| b. Reranker 8B không nén | fp16, chia ra 2 GPU T4, ảnh 896 px | trộn logit, như bản 8B nén ở mục 5 | bản nén 4-bit có thể đã làm lệch điểm (mục 4) |
| c. Qwen3.5-9B trả lời có/không | "ảnh có khớp MỌI chi tiết không", 20 sự kiện, 896 px | trung bình z của logit reranker 2B và logit Qwen3.5-9B | trước đây chỉ thử bản 3B |
| d. Lớp thích nghi cho vector câu | học từ câu dựng bằng luật từ 1.483 mô tả ảnh ở mục 2; bỏ mọi ảnh trong ±30 frame quanh đáp án của cả ba bộ câu; siêu tham số chọn bằng kiểm tra chéo trên chính các mô tả | áp cho cả ba model, so trước khi xếp lại (mốc 0,216 \| 0,797 \| 0,470) | dùng lại mô tả đã trả tiền; dữ liệu nhiều gấp hàng chục lần bộ chỉnh |

Không thử nữa, và lý do: ô ảnh 3×3 (đang dùng lưới 4×2 có 8 ô, gần như cùng cỡ); đưa thêm frame lân cận cho reranker (chỉ 4/16 câu đề thi có "trước đó / sau đó", bộ dev không có câu nào nên luật
trên không kiểm được).

### Kết quả (00:40 ngày 31/12)

MRR mức sự kiện. Chạy lại bảng này: `python bench/dot_cuoi.py` (CPU, khoảng 12 giây).

| Cách xếp lại 20 sự kiện đầu | dev | tune | đề thi | Chênh trên dev | Chênh trên đề thi |
|---|---|---|---|---|---|
| **D: 2B, 896 px (giữ nguyên)** | 0,288 | 0,838 | 0,497 | | |
| a. 2B, 1280 px | 0,262 | 0,778 | 0,482 | −0,026 [−0,051; −0,003] | −0,015 [−0,039; +0,006] |
| b. 8B không nén | 0,251 | 0,781 | 0,506 | −0,037 [−0,067; −0,009] | +0,010 [−0,030; +0,050] |
| c. 2B + Qwen3.5-9B có/không | 0,301 | 0,842 | 0,491 | +0,013 [−0,011; +0,037] | −0,005 [−0,041; +0,023] |

| Trước khi xếp lại | dev | tune | đề thi | Chênh trên dev | Chênh trên đề thi |
|---|---|---|---|---|---|
| Ba model, điểm gộp hiện tại | 0,216 | 0,797 | 0,470 | | |
| d. Thêm lớp thích nghi | 0,231 | 0,784 | 0,430 | +0,015 [−0,026; +0,056] | −0,040 [−0,110; +0,029] |

- **Không hướng nào qua được luật, nên không đổi gì trong app.** Hai hướng a và b còn kém rõ trên dev.
- **a.** Ảnh lớn hơn không phải lúc nào cũng tốt hơn: từ 640 lên 896 px thì tăng, lên 1280 px thì giảm.
- **b.** Bản 8B không nén cho kết quả gần như bản nén (0,258 | 0,808 | 0,510), nên việc nén 4-bit không phải lý do bản 8B thua. Chạy 67 phút, 0,75 giây mỗi ảnh.
- **c.** Hướng gần có lợi nhất, nhưng mức tăng trên dev nằm trong nhiễu và đề thi không tăng. Chỉ dùng Qwen3.5-9B: 0,308 | 0,810 | 0,488. Mỗi ảnh khoảng 1 giây, tức khoảng 20 giây cho 20 sự kiện, so với 5,3 giây của bản 2B.
- **d.** Trong kiểm tra chéo trên các câu dựng từ mô tả, MRR tăng 0,171 → 0,233, nhưng không chuyển được sang câu thật. Câu dựng bằng luật khác cách người ra đề viết. Học lại 5 trọng số gộp từ cùng dữ liệu còn kém hơn: 0,188 | 0,726 | 0,463.
- Các cách trộn phụ (gộp hai hoặc ba nguồn điểm) nằm trong `bench/dot4/do_dot_cuoi.txt`. Không cách nào hơn rõ trên cả hai bộ.

## 9. Kiểm nốt sáng 31/12: giảm hoặc tắt ô ảnh ở câu ngắn — không đổi

Ở mốc gợi ý đầu của đề thi, ô ảnh làm MRR mức ảnh giảm từ 0,255 xuống 0,234. Ngày 03/12 chưa kiểm được luật "câu ngắn thì tắt ô ảnh" vì bộ tune không có câu ngắn.
Bộ dev có 31/135 câu dưới 12 từ nên nay kiểm được, không cần GPU: `python bench/cau_ngan.py` (~20 giây). Thử 8 luật (dưới 8 / 10 / 12 / 16 từ, ô ảnh 0 hoặc 0,25 thay cho 0,5), chọn trên dev + tune.

| Cấu hình | Thước đo | Luật được chọn | Chênh trên dev | Chênh trên đề thi |
|---|---|---|---|---|
| 2 model (mặc định) | sự kiện | dưới 10 từ, ô ảnh 0,25 | −0,000 [−0,002; +0,001] | −0,008 [−0,024; −0,000] |
| 2 model (mặc định) | ảnh | dưới 12 từ, ô ảnh 0,25 | +0,000 [−0,000; +0,001] | −0,009 [−0,026; +0,008] |
| + Qwen embedding, chưa xếp lại | sự kiện | dưới 10 từ, ô ảnh 0,25 | +0,001 [−0,001; +0,004] | +0,006 [+0,000; +0,016] |
| + Qwen embedding, chưa xếp lại | ảnh | dưới 10 từ, ô ảnh 0,25 | +0,001 [−0,000; +0,004] | +0,005 [+0,000; +0,016] |

Không luật nào hơn rõ trên cả hai bộ, nên giữ ô ảnh 0,5 cho mọi câu.
