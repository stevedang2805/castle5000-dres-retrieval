# Nâng cấp đợt 3 — rà hết các hướng còn lại (28–29/12/2026)

_Các bảng ở mục 2, 4 và dòng "xáo điểm reranker" ở mục 1.2 chạy lại được trên máy không có GPU, khoảng một
phút: `python bench/final_table.py`. Không nộp gì lên DRES._

## 0. Tóm tắt

- **Cấu hình tốt nhất đã đo: SigLIP2 + DFN + Qwen3-VL-Embedding-2B, rồi Qwen3-VL-Reranker-2B xếp lại 20 sự kiện đầu.**
  MRR theo sự kiện (danh sách app hiển thị) trên đề thi: **0,421 → 0,497**. Trên 135 câu mới: **0,216 → 0,288**.
- App đã chạy được cấu hình này, **ở dạng tuỳ chọn**: bật bằng cell **3b** của `colab_build_index.ipynb`. `config.yaml` chưa đổi,
  nên không bật thì app chạy y như trước.
- Thao tác lợi nhất vẫn là của người dùng: thấy đúng cảnh thì bấm **👍** một lần rồi tìm lại. Mô phỏng: đáp án vào top-5 từ
  56% lên 71% số lượt trên đề thi. Bấm nhầm cảnh thì hại nhiều (mục 4).
- 14 hướng khác đo trong đợt này, gồm cả ba CLIP cỡ tỷ tham số, đều hoà hoặc tệ hơn (mục 3). Phần tinh chỉnh nên dừng ở đây: các mức tăng còn lại nhỏ hơn
  mức nhiễu của thước đo (mục 1.2, 6).
- Hai thí nghiệm cần GPU còn dở lúc viết tài liệu này. Tình trạng mới nhất ở `docs/nang_cap_dot4.md`: mô tả ảnh rồi tìm bằng chữ và bản 8B nén 4-bit đều đã đo, **không có lợi**.

## 1. Thước đo — đọc trước khi trích số

### 1.1 Ba bộ câu

| Bộ | File | Dùng để | Lưu ý |
|---|---|---|---|
| dev | `bench/kis_dev45.jsonl`: 45 cảnh × 3 mốc gợi ý = 135 câu | **chọn** cấu hình | Soạn bằng công cụ AI khi xem ảnh lấy ngẫu nhiên, trước khi xem kết quả của hệ thống. Nhóm **chưa soát lại**. Tìm trên cả 5.000 ảnh |
| tune | `bench/kis_all.jsonl`: 24 câu cũ | đối chiếu | Dễ hơn: chỉ tìm trong batch của câu. **3/24 câu có cùng ảnh đáp án với đề thi** (`testcard`–KIS11, `qr_laptop`–KIS09, `face_closeup`–KIS06) |
| test | `bench/kis_official.jsonl`: đề thi, 16 câu × 6 mốc = 96 lượt | **chỉ báo cáo** | Không dùng để chọn trong đợt này |

- Vì có 3 câu trùng, không được viết là bộ chỉnh và đề thi "tách biệt hoàn toàn". Bỏ 3 câu đó thì thứ tự các cấu hình trên
  bộ tune vẫn giữ nguyên: 0,686 → 0,768 → 0,811 → 0,815.
- Hai cách tính: **mức ảnh** (đúng tấm ảnh đáp án) và **mức sự kiện** (ảnh đại diện cách đáp án tối đa 30 frame, đúng như danh sách
  app hiển thị). Khi trích số phải ghi rõ mức nào; không so số mức sự kiện với số mức ảnh ở các báo cáo trước.
- Khoảng [ ] trong các bảng là khoảng 90%, rút lại theo cảnh vì các mốc gợi ý của một cảnh không độc lập.
- Cấu hình được chọn bằng MRR trung bình trên dev + tune, **mỗi cảnh một phiếu** (45 cảnh + 24 câu), để cảnh có 3 mốc gợi ý không nặng
  gấp 3 lần.

### 1.2 Mức nhiễu của việc "chọn cách tốt nhất"

Thử nhiều cách rồi lấy cách cao nhất thì luôn có phần may rủi. Đo bằng cách thay tín hiệu thật bằng tín hiệu vô nghĩa rồi chọn lại
y như vậy:

| Tín hiệu vô nghĩa | Số cách thử | Mức "tăng" MRR trên dev | trên đề thi |
|---|---|---|---|
| Xáo điểm reranker trong từng câu (100 lần) | 10 | trung bình −0,001, cao nhất **+0,011** | cao nhất +0,010 |
| Lấy 45 mô tả ảnh do Qwen3-VL-4B viết, gán cho ảnh ngẫu nhiên (40 lần) | 37 | trung bình +0,013, cao nhất **+0,042** | cao nhất +0,013 |
| **Reranker thật** | 10 | **+0,072** | **+0,027** |

Reranker vượt xa mức nhiễu. Ngược lại, một "cải tiến" tăng 0,02–0,03 sau khi thử vài chục cách thì chưa nói lên điều gì.

## 2. Kết quả chính

**Mức sự kiện (danh sách app hiển thị):**

| Cấu hình | dev MRR | tune MRR | đề thi MRR | R@1 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| A. 2 model (config hiện tại) | 0,216 | 0,725 | 0,421 | 0,36 | 0,46 | 0,58 |
| B. A + Qwen3-VL-Embedding-2B | 0,216 | 0,797 | 0,470 | 0,41 | 0,55 | 0,59 |
| C. B + reranker top-10, β = 0,6 | 0,260 | 0,835 | 0,495 | 0,43 | 0,54 | 0,59 |
| **D. B + reranker top-20, β = 0,6** | **0,288** | **0,838** | **0,497** | **0,43** | **0,56** | **0,61** |

(R@1, R@5, R@10 là của đề thi.)

| So sánh | dev | đề thi |
|---|---|---|
| Thêm Qwen embedding (B − A) | +0,001 [−0,024; +0,025] | **+0,048 [+0,011; +0,093]** |
| Thêm reranker (D − B) | **+0,072 [+0,036; +0,109]** | +0,027 [−0,001; +0,060] |
| **Cả hai (D − A)** | **+0,072 [+0,029; +0,118]** | **+0,075 [+0,029; +0,128]** |

- Mỗi phần chỉ thắng rõ trên một bộ: Qwen embedding thắng trên đề thi, reranker thắng trên dev. **Gộp cả hai thì thắng rõ trên cả hai bộ.**
- Mức ảnh: A 0,168 | 0,632 | 0,361 → D 0,219 | 0,738 | 0,415 (dev | tune | đề thi). Top-10 nhỉnh hơn trên đề thi (0,422) nhưng
  chênh lệch nằm trong nhiễu.
- Vì sao gốc là 0,361 chứ không phải 0,355 như bảng đo trên Colab ở đợt 2: ở KIS11, mốc 100 giây, có 7 ảnh giống hệt nhau nên bằng điểm,
  trong đó chỉ 6 ảnh là đáp án; ảnh nào đứng hạng 1 tuỳ máy (+0,005). Phần còn lại (0,001) do vector câu được mã hoá lại.
- **Tính theo câu thi, không phải theo lượt, mức tăng nhỏ hơn:** số câu có đúng cảnh trong top-5 ở ít nhất một mốc tăng từ 12 lên 13/16;
  ở hạng 1 tăng từ 9 lên 11/16. Được thêm KIS12 và KIS15 nhưng **mất KIS08** (đúng cảnh ở mốc cuối tụt từ hạng 4 xuống 36 do Qwen
  embedding). KIS01 và KIS04 vẫn ngoài top-30.
- Reranker có lợi nhất khi gợi ý đã dài. Đề thi, trước → sau: h1 0,303 → 0,309 · h2 0,446 → 0,454 · **h3 0,493 → 0,442** ·
  h4 0,471 → 0,558 · h5 0,507 → 0,575 · h6 0,597 → 0,641. Riêng h3 giảm.
- **Lợi ích của reranker trên đề thi phụ thuộc trọng số β.** Với β từ 0,2 đến 0,7, MRR đề thi là 0,481 đến 0,497, đều hơn 0,470 khi không có
  reranker; β = 0,8 cho 0,469 và β = 1 cho 0,438. β = 0,6 được chọn theo cảnh (mục 1.1), cũng là giá trị đã chọn
  ở đợt 2. Nếu đếm theo lượt (135 + 24 câu) thì β = 0,8 thắng, và khi đó reranker không giúp gì trên đề thi. Quy tắc "mỗi cảnh một phiếu"
  được thống nhất cho mọi script sau khi đã thấy bảng này, nên không phải là chọn mù. Vì vậy nên coi mức tăng của riêng reranker trên
  đề thi là chưa chắc chắn.
- Thời gian: 0,27 s mỗi ảnh trên T4, tức khoảng 5,4 s cho top-20. App hiện kết quả ngay như cũ rồi mới xếp lại, nên không phải chờ.
  Trên CPU mất khoảng 72 s mỗi ảnh, không dùng được.

## 3. Đã đo và KHÔNG dùng

Gốc để so ở mức ảnh, 3 model: dev 0,173 | tune 0,670 | đề thi 0,394.

| Hướng | Kết quả | Kết luận |
|---|---|---|
| Bản dịch tốt hơn (Qwen3-VL-4B thay opus-mt), hoặc gộp hai bản | 0,166 \| 0,646 \| 0,405 | hoà |
| Đổi câu lệnh của Qwen embedding sang "tìm ảnh theo mô tả cảnh" | 0,181 \| 0,611 \| 0,396 | hoà |
| Ô ảnh khớp theo từng câu con | 0,192 \| 0,685 \| 0,395; với 2 model: đề thi −0,006 | không chắc, không dùng |
| Cách gộp câu khác: chỉ câu con, chỉ cả câu, z-score từng câu, "mọi chi tiết đều phải khớp" | phần lớn thấp hơn trên đề thi | không dùng |
| Mượn điểm của khung lân cận ±15 / 30 / 60 s | đề thi −0,008 đến −0,016 | hại |
| Luật số người cho nhóm nhỏ và "một mình" | đề thi tối đa +0,011, dev 0 | trong nhiễu |
| Dò lại cả 7 trọng số | trọng số đang dùng đã ở vùng phẳng nhất | giữ nguyên |
| Thay DFN bằng một bản SigLIP2 khác | hoà | không cần |
| Cách trộn reranker khác (cộng xác suất, RRF) | không hơn | giữ β = 0,6 |
| β = 0,8 thay cho 0,6 | dev +0,019, tune −0,060, đề thi −0,028 | giữ β = 0,6 |
| β thay đổi theo độ dài câu | dev −0,021 đến +0,015, đề thi −0,012 đến −0,002 | không dùng |
| Lấy ảnh reranker tin nhất để tìm thêm ứng viên | đáp án trong 40 ứng viên: dev 0,689 → 0,696, đề thi 0,771 → 0,792 | hoà |

### 3.1 CLIP cỡ tỷ tham số (29/12, T4)

MRR mức sự kiện, chưa tính reranker, dev | tune | đề thi. Gốc: bộ 3 model 0,216 | 0,797 | 0,470.

| CLIP lớn | Thêm vào bộ 3 | Thay SigLIP2 | Thay DFN | Thay Qwen |
|---|---|---|---|---|
| PE-Core-bigG-14-448 (2,4 tỷ) | 0,229 \| 0,687 \| 0,460 | 0,237 \| 0,661 \| 0,433 | 0,228 \| 0,667 \| 0,466 | 0,247 \| 0,676 \| 0,412 |
| MetaCLIP 2 bigG-378 đa ngôn ngữ (3,6 tỷ) | 0,218 \| 0,707 \| 0,422 | 0,234 \| 0,676 \| 0,440 | 0,210 \| 0,665 \| 0,480 | 0,208 \| 0,728 \| 0,413 |
| SigLIP2 giant-384 (1,9 tỷ) | 0,219 \| 0,782 \| 0,455 | 0,221 \| 0,720 \| 0,433 | 0,223 \| 0,748 \| 0,480 | 0,211 \| 0,709 \| 0,417 |
| Thêm cả ba | 0,225 \| 0,708 \| 0,418 | | | |

- **Không cách nào thắng rõ, nên giữ SigLIP2 so400m + DFN.** Cách tốt nhất trên đề thi chỉ hơn 0,010, trong mức nhiễu, và kém trên bộ tune.
- **Thay hẳn 2 model cũ bằng ba model lớn:** 0,215 | 0,622 | 0,422 nếu giữ Qwen, 0,233 | 0,617 | 0,390 nếu chỉ dùng CLIP lớn. Hai cách này cũng bỏ
  luôn phần ô ảnh, vì chưa dựng ô ảnh cho model lớn, nên chưa phải so ngang.
- Đứng một mình thì PE-Core tốt nhất trên đề thi (mức ảnh 0,321; SigLIP2 0,250; Qwen 0,255; DFN 0,214), nhưng trên dev nó kém SigLIP2
  (0,098 so với 0,112). Model đơn mạnh hơn không kéo theo bộ gộp mạnh hơn.
- Tốc độ mã hoá ảnh trên T4: 0,28 / 0,18 / 0,09 s mỗi ảnh.

### 3.2 Reranker xếp lại 40 sự kiện (29/12, T4)

Đáp án nằm trong top-20 ở 66% lượt của đề thi và trong top-40 ở 77%, nên về lý thuyết còn chỗ để tăng. Mức sự kiện, dev | tune | đề thi:

| Cách chấm | Kết quả |
|---|---|
| Đang dùng: top-20, ảnh 896 px, β = 0,6 | 0,288 \| 0,838 \| **0,497** |
| Top-40, ảnh 640 px, β = 0,8 (tốt nhất ở 640 px) | 0,304 \| 0,740 \| 0,465 |
| Top-20, ảnh 640 px, β = 0,6 | 0,266 \| 0,744 \| 0,468 |
| Top-40 trộn: 896 px cho ứng viên đã có, 640 px cho phần còn lại, β = 0,6 | 0,306 \| 0,784 \| 0,497 |

- **Ảnh 640 px làm reranker kém đi**: cùng top-20, cùng β = 0,6 mà đề thi 0,497 → 0,468. Không nên thu nhỏ ảnh để chạy nhanh hơn.
- **Thêm ứng viên thì không giúp đề thi**: top-40 trộn so với đang dùng là dev +0,017 [+0,005; +0,034], đề thi 0,000 [−0,013; +0,014], trong khi
  thời gian chờ tăng gấp đôi. Giữ top-20.
- Chạy lại, không cần GPU: `python bench/rerank_k40.py`. Lưu ý: phần 640 px trong bản trộn là ước lượng thay cho điểm 896 px thật.

### 3.3 Bản 8B

**Cập nhật 30/12: đã đo đủ 5.000 ảnh, không hơn bản 2B** (`docs/nang_cap_dot4.md` mục 5). Phần dưới là số đo dở của ngày 28/12.

**Bản 8B so với 2B** mới đo được trên 1.536 ảnh đầu (49 câu). Cộng vào 2 model CLIP, mức ảnh: bộ tune 0,860 với bản 2B và 0,715 với bản 8B;
đề thi 0,552 và 0,613. Hai bộ trái chiều nên chưa kết luận được, cần dựng đủ 5.000 ảnh.

Các hướng đã loại ở đợt trước (NNN, MetaCLIP 2 B/16, YOLOE, nhãn người, PRF, làm mượt, RRF, VLM trả lời có/không, viết lại câu bằng LLM,
Florence-2 + BM25…): bảng tóm tắt cũ đã bỏ khỏi kho, xem lịch sử git (commit dc0cb0f, `docs/HUONG_DAN_CHI_TIET.md`).

## 4. Nút 👍: có lợi nhất, nhưng phải bấm đúng

Mô phỏng: khi đáp án chưa ở top-5 mà trong 20 sự kiện đầu có ảnh cùng cảnh (cách đáp án tối đa 120 frame), người dùng bấm 👍 ảnh đó một lần.
Đây là người dùng lý tưởng, nên là mức trần. Số ở mức sự kiện:

| | dev MRR | dev R@5 | đề thi MRR | đề thi R@5 |
|---|---|---|---|---|
| Cấu hình D, chưa bấm | 0,288 | 0,33 | 0,497 | 0,56 |
| **Bấm đúng cảnh, trọng số 1,5 (đang dùng)** | **0,393** | **0,51** | **0,555** | **0,71** |
| Bấm **nhầm** cảnh, trọng số 1,5 | 0,123 | 0,24 | 0,144 | 0,27 |
| Bấm đúng cảnh, trọng số 3 | 0,409 | 0,56 | 0,559 | 0,72 |
| Bấm **nhầm** cảnh, trọng số 3 | 0,103 | 0,22 | 0,105 | 0,18 |

- **Giữ trọng số 1,5.** Tăng lên 3 chỉ thêm 0,004–0,016 khi bấm đúng, nhưng mất thêm 0,020–0,039 khi bấm nhầm.
- **Chỉ bấm 👍 khi chắc là đúng cảnh.** Lỡ nhầm thì bấm "Xoá hết" rồi tìm lại.
- **Đã có 👍 thì app không tự xếp lại bằng reranker nữa**, vì reranker không biết ảnh vừa chọn. Đo trong phạm vi ảnh đã có điểm
  (32 câu, mẫu nhỏ): xếp lại tiếp làm MRR giảm 0,670 → 0,373 (dev) và 0,485 → 0,347 (đề thi). Nút "🔁 Xếp lại" bấm tay vẫn dùng được.

## 5. Đã đưa vào app, và phần còn dở lúc đó

**Đã làm** (chạy thử giao diện thật trên máy bằng kết quả model lưu sẵn; ngày 30/12 phần model đã chạy trọn trên T4, xem `docs/nang_cap_dot4.md` mục 1):

- `src/qwen_vl.py`: nhánh câu của Qwen embedding và reranker. Thiếu GPU, thiếu chỉ mục hay lỗi nạp thì app báo rõ rồi chạy tiếp bằng 2 model cũ.
- `src/gpu.py`: T4 không chứa cùng lúc reranker và model hỏi đáp, nên model nào cần dùng thì model kia tạm nhường chỗ, lần sau tự nạp lại.
  Lần đầu chuyển sang tab QA vì vậy chờ thêm khoảng 50 giây, quay lại tab KIS khoảng 24 giây (đo trên T4 ngày 30/12).
- Tab QA vẫn dùng đúng 2 model cũ như lúc đo.
- Xếp lại nhiều lần cho cùng một kết quả, và mỗi cặp câu–ảnh chỉ chấm một lần.
- Kiểm tra: chạy các hàm của app cho cả 255 câu ra đúng bảng mục 2 (0,216 | 0,725 | 0,421 và 0,288 | 0,838 | 0,497). Reranker chạy trên máy
  cho điểm lệch tối đa 0,02 so với Colab và cùng thứ tự (3 ảnh). 143 test tự động đều qua.

**Bật cấu hình mới:**

1. Chép bản `dres_retrieval.zip` mới lên `MyDrive/dres/` (cell 2 lấy code từ đó) và mở bản `colab_build_index.ipynb` mới.
2. Chạy cell 1 → 2 → 3 → **3b** → 6. Lần đầu cell 3b tải khoảng 9 GB model.
3. Muốn tắt thì chạy lại cell 3 rồi cell 6.

Hai phần còn dở lúc đó (bản 8B đủ 5.000 ảnh; mô tả ảnh rồi tìm bằng chữ) đã đo xong ở đợt 4, không phần nào có lợi: `docs/nang_cap_dot4.md` mục 2 và 5.

## 6. Khi nào thì dừng

- **Tinh chỉnh trọng số và luật: dừng.** Với 135 + 24 + 96 câu, các mức tăng dưới khoảng 0,03 không phân biệt được với may rủi (mục 1.2);
  chỉnh tiếp chỉ là khớp theo bộ câu.
- **Đổi model tìm ảnh: dừng.** CLIP lớn hơn, mô tả ảnh bằng chữ, bản 8B và bốn hướng cuối (`docs/nang_cap_dot4.md` mục 5, 8) đều đã đo, không giúp. Cấu hình D là điểm dừng của hệ thống này.
- **Việc có ích nhất ngoài model:** thêm câu hỏi thật đã biết đáp án (để đo được khác biệt nhỏ hơn), và luyện thao tác 👍 cùng việc nộp sớm.
  Lúc thi có 3 câu máy đã đưa ảnh đúng lên top-5 mà nhóm không nộp hoặc nộp nhầm.

## 7. Dữ liệu đi kèm

`bench/dot3/`: `text_vectors.npz` (vector câu của 3 model), `translations.json` (bản dịch opus-mt), `rerank_scores_2b_vi.json` (điểm reranker cho
255 câu, ảnh 896 px), `rerank_scores_2b_vi_640.json` (40 sự kiện mỗi câu, ảnh 640 px), `ket_qua_gpu_29-12.txt` (kết quả in ra của lần chạy 29/12). Chỉ mục ảnh Qwen: `index/emb/qwen3vl` (ảnh thu về cạnh dài 960 px, dựng khoảng 25 phút trên T4).
