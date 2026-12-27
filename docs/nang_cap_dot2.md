# Nâng cấp đợt 2 — model vài tỷ tham số, luật, gắn nhãn, định tuyến (12/12/2026)

_Tiếp nối `docs/nghien_cuu_toi_uu.md` (03/12): file đó đã tổng hợp tài liệu cho encoder, câu dài, vật nhỏ, đếm/phủ định,
gộp điểm, VLM rerank, relevance feedback. File này chỉ thêm **cái mới**: (1) model nhúng/rerank dựa trên MLLM vài tỷ
tham số, (2) bộ chấm theo luật + nhãn người, (3) định tuyến câu, (4) chuẩn hoá hubness, (5) các hệ thống mới nhất cùng
bộ dữ liệu CASTLE. Mọi con số "đo" là trên đề thi thật (16 câu KIS × 6 mốc gợi ý), chọn tham số trên bộ chỉnh 24 câu._

## 0. Tóm tắt kết quả

Mọi dòng: chọn trọng số trên bộ chỉnh (24 câu), số báo là của **đề thi thật** (16 câu KIS × 6 mốc gợi ý = 96 lượt).

| # | Kỹ thuật (module) | Nguồn | Đề thi: MRR · R@1 · R@10 · R@30 | Kết luận |
|---|---|---|---|---|
| 0 | Cấu hình đang dùng (SigLIP2 + DFN, ô ảnh, giờ, số người) | — | 0,353 · 0,312 · 0,417 · 0,521 | gốc |
| 1 | Chuẩn hoá hubness NNN | EMNLP'24 | 0,307 · 0,250 · 0,396 · 0,479 | ❌ âm |
| 2 | Luật định tuyến câu cho CLIP: bỏ câu "Sau đó/Trước đó" + câu giờ | ý Adaptive-RAG | 0,347 · 0,302 · 0,438 · 0,562 | ➖ đổi R@1 lấy R@30 |
| 3 | Luật đồ vật YOLO-COCO + "1 mình" | metadata kiểu SOICT'25 | 0,353 · 0,312 · 0,417 · 0,521 | ➖ không đổi |
| 4 | MetaCLIP 2 worldwide B/16 làm model thứ 3 (×0,5, câu Việt) | MetaCLIP 2 | 0,350 · 0,312 · 0,417 · 0,479 | ❌ bộ chỉnh chọn trọng số 0 |
| 5 | Qwen3-VL-Embedding-2B xếp hạng lại top-30 (cascade) | arXiv 2601.04720 | 0,274 · 0,198 · 0,448 · — (bộ chỉnh 0,631 → 0,681) | ❌ hợp bộ chỉnh, hỏng đề thi |
| 6 | **Luật đếm người [n−1, n]** (theo bộ đếm tay 22 ảnh) | — | **0,360 · 0,323 · 0,427 · 0,521** (h6 0,478 → 0,510) | ✅ **đã bật** |
| 7 | Nhãn người SigLIP2 zero-shot + luật giới tính / màu áo | prompt ensembling (CLIP) | 0,341 · 0,302 · 0,406 · 0,521 (bộ chỉnh +0,02) | ❌ không bật |
| 8 | Nhãn vật từ vựng mở YOLOE + luật vật | YOLOE (2503.07465) | 0,358 · 0,323 · 0,406 · 0,490 (bộ chỉnh −0,02) | ❌ không bật |
| 9 | Router: trần oracle (luật / ô ảnh + luật) và router luật thật cho ô ảnh | Adaptive-RAG (ý) | trần 0,363 / 0,419; router thật: bộ chỉnh chọn "không định tuyến" | 📐 / ❌ |
| 10 | **Qwen3-VL-Reranker-2B xếp hạng lại top-10** (cross-encoder) | arXiv 2601.04720 | **0,371 · 0,333 · 0,417 · —** (bộ chỉnh 0,631 → **0,718**) | ✅ qua cả 2 bộ — chưa tích hợp app |
| 11 | **Qwen3-VL-Embedding-2B nhúng cả 5.000 ảnh, làm model thứ 3** (25/12, Colab; gốc của lần đo 0,348) | arXiv 2601.04720 | **0,386 · 0,33 · 0,47 · 0,55** (bộ chỉnh 0,632 → **0,670**) | ✅ qua cả 2 bộ — chưa tích hợp app |
| 12 | **Gộp: SigLIP2 + DFN + Qwen embedding + cửa sổ đếm mới + Qwen reranker top-10** (28/12, gốc 0,348) | — | **0,414 · 0,365 · 0,479 · —** (bộ chỉnh 0,632 → **0,758**) | ✅ cấu hình tốt nhất đã đo — chưa tích hợp app |

**Phần chạy trên GPU**: Qwen3-VL-Embedding-2B toàn bộ 5.000 ảnh đã đo (mục 3.11). Bản 8B, VLM gắn nhãn JSON,
MetaCLIP 2 giant: script và cell 7h đã sẵn (mục 4), chưa có số.

**Kết luận chính (đưa vào báo cáo):**
1. **2 nâng cấp có lợi**: (a) luật đếm người [n−1, n] (MRR +0,007, R@1 +0,011, h6 +0,032; không lượt nào tụt) — đã
   đặt trong `config.yaml`; (b) **Qwen3-VL-Reranker-2B xếp lại top-10**: bộ chỉnh 0,631 → 0,718, đề thi 0,350 → 0,371
   (R@1 +0,021) — tăng trên cả hai bộ; ~60 s/câu trên CPU, ~2,6 s trên T4, chưa đưa vào app. **Gộp tất cả với Qwen
   embedding: đề thi 0,348 → 0,414** (mục 3.12).
2. Qwen3-VL-Embedding-2B có lợi khi **nhúng cả kho** làm model thứ 3 (mục 3.11: 0,348 → 0,386), nhưng hỏng đề thi khi
   chỉ xếp lại top-30 (mục 3.5). MetaCLIP 2 và nhãn tự động (thuộc tính người SigLIP2,
   YOLOE 4.585 lớp) **không thắng trên đề thi**; Qwen và luật áo còn làm bộ chỉnh tăng nhưng đề thi giảm. Giao thức "chọn
   trên bộ chỉnh, kiểm trên đề thật" đã chặn việc bật nhầm — đây chính là điểm nên nhấn trong báo cáo.
3. Nút thắt còn lại: **cảnh gần trùng** (cùng người, cùng áo, cách vài phút — mục 3.8) và **recall** (46/96 lượt đáp án
   nằm ngoài top-30). Trần router: chỉnh trọng số luật chỉ +0,010, chỉnh trọng số ô ảnh +0,066 → hướng tiếp theo là
   đọc số người / vị trí chính xác hơn và router chọn trọng số ô ảnh, không phải thêm model lớn.

**Lưu ý khi đọc số:** đề thi chỉ có 16 câu × 6 mốc = 96 lượt; 1 câu đổi hạng 1 → 2 làm MRR đổi ~0,005. Chênh lệch
< ~0,02 MRR nên coi là ngang nhau. Bộ chỉnh 24 câu cũng nhỏ nên trọng số được chọn có thể chưa tối ưu.

## 1. Cách đo (giữ nguyên giao thức cũ)

- **Cấu hình gốc của đợt 2** = cấu hình đang dùng: SigLIP2 + DFN gộp z-score, ô ảnh 0,5, giờ 2,0, số người 1,0 —
  đo lại khớp đúng số cũ: MRR 0,353 · R@1 0,312 · R@5 0,375 · R@10 0,417 · R@30 0,521 (h1…h6 0,234 / 0,375 / 0,329 /
  0,307 / 0,394 / 0,478).
- Mỗi kỹ thuật mới = 1 thành phần điểm cộng thêm (hoặc thay thế), trọng số chọn trên `bench/kis_all.jsonl` (24 câu),
  báo số trên `bench/kis_official.jsonl` (không chọn trên đề thi). Script: `bench/upgrade_v2.py`, `bench/nnn_eval.py`,
  `bench/clean_query_eval.py`, `bench/rerank_qwen3vl.py`, `bench/build_qwen3vl.py`, `bench/build_metaclip2.py`,
  `bench/person_attrs.py`, `bench/yoloe_tags.py`, `bench/count_window_eval.py`, `bench/tile_router_eval.py` (hướng dẫn
  chạy: `bench/README.md`).
  Hạng của đáp án ở từng lượt được ghi kèm (`bench/upgrade_v2/*_ranks.csv`) để phân tích câu nào được/mất.
- Phần cần GPU (model 8B, reranker, VLM gắn nhãn) đã viết sẵn script + cell Colab 7h (mục 4); phần chạy được trên CPU
  của máy cá nhân (i7-13700H, 32 GB RAM, không GPU rời) đã chạy và có số ở mục 3.

## 2. Nghiên cứu theo module

### 2.1 Model nhúng vài tỷ tham số (MLLM embedder) — "nâng cấp model"

CLIP/SigLIP có phía chữ nhỏ (SigLIP2: 64 token; CLIP/DFN: 77 token) và học kiểu "túi từ" — khó gắn đúng thuộc tính cho
đúng người ("áo xanh" của A, "áo xám" của B; Yuksekgonul et al., ICLR'23). Thế hệ mới dùng **cả một MLLM làm bộ nhúng**:
câu đi qua LLM vài tỷ tham số, ảnh đi qua ViT của MLLM, lấy trạng thái ẩn cuối làm vector.

| Model | Cỡ | Điểm mạnh liên quan | Giấy phép / chạy được ở đâu |
|---|---|---|---|
| **Qwen3-VL-Embedding** (arXiv 2601.04720, 01/2026) | 2B, 8B | MMEB-V2 tổng 73,2 (2B) / 77,8 (8B, hạng 1 lúc công bố); truy hồi ảnh 74,8 / 80,2; **33 ngôn ngữ có tiếng Việt**; câu tới 32K token; vector 64–2048 chiều (MRL) | Apache-2.0; sentence-transformers ≥ 5.4; 2B chạy được CPU (chậm), T4 fp32; 8B cần 4-bit trên T4 |
| GME-Qwen2-VL (arXiv 2412.16855) | 2B, 7B | UMRB 64,5 / 67,4; tác giả lưu ý đa ngôn ngữ "không đảm bảo" | Apache-2.0 |
| jina-embeddings-v4 (arXiv 2506.18902) | 3,8B (Qwen2.5-VL-3B) | "30+ ngôn ngữ" (không nêu tiếng Việt), vector đơn + đa vector; mạnh ở tài liệu có hình | Qwen Research License (model card: bản đầu ghi nhầm CC-BY-NC) — chỉ dùng nghiên cứu |
| WeMM-Embedding (arXiv 2608.24053), RzenEmbed (arXiv 2510.27350) | 2B–9B | số MMEB-V2 do tác giả tự báo | cần kiểm tra trọng số công khai |

**Chọn Qwen3-VL-Embedding-2B để đo trước** (nhỏ nhất, có tiếng Việt, Apache-2.0, có reranker cùng họ). Lưu ý: MMEB
là ảnh mạng/ảnh tài liệu, khác ảnh camera cố định trong nhà của CASTLE → phải đo trên đề thật mới biết.
Cách dùng: model thứ 3 trong phép gộp z-score (cần GPU cho 5.000 ảnh — cell 7h) hoặc **tầng xếp hạng lại top-K**
(chạy được trên CPU — đã đo, mục 3.5: bộ chỉnh tăng, đề thi giảm).

### 2.2 Reranker đa phương thức (cross-encoder)

- **Qwen3-VL-Reranker** (2B/8B, cùng paper): đọc cùng lúc câu + ảnh, điểm = sigmoid(logit "yes" − logit "no"); trên
  MMEB-V2 phần truy hồi tăng 73,4 → 75,2 (2B) / 79,2 (8B) so với chỉ dùng bộ nhúng 2B.
- jina-reranker-m0 (Qwen2-VL-2B, CC-BY-NC-4.0): có chế độ xếp hạng ảnh theo câu, nhưng model card không công bố số đo
  chữ→ảnh (chỉ ViDoRe/MBEIR/Winoground dạng hình) → chọn Qwen3-VL-Reranker có số đo rõ hơn.
- Khác với VLM hỏi có/không đã thử (Qwen2.5-VL-3B, kết quả âm: sự kiện MRR 0,396 → 0,376, 21,8 s/câu): reranker được
  huấn luyện riêng cho xếp hạng và chỉ 1 lượt forward/cặp. Đề thi: **50/96 lượt có đáp án trong top-30** của cấu hình
  hiện tại → trần của rerank top-30 là R@30 = 0,521; nhóm lỗi "đúng sự kiện, sai frame / hạng thấp" (4/16 câu) là mục tiêu.

### 2.3 Gắn nhãn ảnh / đồ vật / người bằng model mạnh

| Cách | Gắn được gì | Chi phí | Trạng thái |
|---|---|---|---|
| Zero-shot SigLIP2 trên **từng người đã cắt** (13.028 người, prompt ensembling — Radford et al. 2021) | giới tính, 15 màu áo, hoạ tiết (kẻ ô/sọc/trơn) | 1–2 phút CPU (dùng lại embedding người đã có) | **đã làm** (`bench/person_attrs.py`) |
| YOLO11m (đã có) | 80 lớp COCO: người, chai, ly, tủ lạnh, laptop… | — | đã có (85.843 vật) |
| YOLOE-11L prompt-free (arXiv 2503.07465; Ultralytics: 4.585 tên) | vật ngoài COCO: dứa, ấm trà, thớt, chảo, khăn, tạp dề, sọt rác… | 0,5 s/ảnh CPU (~45 phút khi chạy một mình) | **đã chạy** (`bench/yoloe_tags.py`, `OpenObjectScorer`) |
| **VLM Qwen3-VL-4B/8B-Instruct → JSON** (`bench/vlm_label.py`) | nơi chốn, số người, từng người (giới tính, màu/kiểu áo, hành động, đeo camera), đồ vật, hoạt động, chữ, mô tả | ~1,5–2 giờ T4 cho 5.000 ảnh | script sẵn, cell 7h |

Bằng chứng mô tả do VLM viết dùng được để TÌM: *Vision-Free Retrieval* (arXiv 2509.19203) — bỏ hẳn bộ mã hoá ảnh, chỉ
nhúng mô tả có cấu trúc do VLLM viết, đạt/vượt model đa phương thức trên nhiều benchmark truy hồi và compositional. Thử
nghiệm caption cũ của nhóm (Florence-2 + BM25) âm vì caption quá chung chung — mô tả JSON theo từng người là khác.
Cảnh báo đã đo trước đây: VLM đếm thiếu ở cảnh đông (HoloCount, Can VLMs Count?) → số người vẫn ưu tiên YOLO.

### 2.4 Luật (rule-based) + bộ định tuyến (router)

Nhiều đội AI Challenge / lifelog dùng **bộ lọc metadata theo luật**: hệ SOICT'25 (arXiv 2512.06334) gộp BEiT3/CLIP +
OCR + phát hiện vật + màu thành metadata có cấu trúc, tìm theo metadata + mở rộng câu bằng Gemini; LifeInsight 2.0,
MemoriEase 2.0–4.0 (LSC) có bộ phân tích câu tự động (thời gian, nơi chốn, khái niệm). Lý do luật hiệu quả ở thể thức
KIS: câu của BTC có **khuôn cố định** (số người, nam/nữ, màu áo, đồ vật, giờ) và CLIP yếu đúng ở các ràng buộc đó
(đếm, gắn thuộc tính, phủ định — NegBench CVPR'25).

Đã cài `src/rules.py` (không model, chạy tức thì):
- Đọc từ câu: số **nữ / nam** ("1 nữ và 4 nam", "có 2 nữ", "người phụ nữ"), **cụm áo** gắn với giới tính đứng trước
  ("anh áo xanh", "người đàn ông mặt áo sơ mi kẻ ô" — chịu được lỗi gõ "mặt áo", "sám"), **đồ vật** → lớp COCO,
  **"1 mình / không có ai"**; bỏ phần "Sau đó …/Trước đó …" (sự kiện khác).
- Chấm mềm từng ảnh: phạt ảnh THIẾU nữ/nam (máy hay đếm thiếu nên không phạt thừa), cộng điểm khi có người khớp màu áo
  (+ giới tính), có vật (trọng số IDF: "chai" có ở gần hết ảnh bếp nên gần như không phân biệt).
- **Định tuyến theo nội dung câu:** mỗi đặc trưng chỉ bật khi câu nhắc tới (câu không nói màu áo → không cộng gì) — đây là
  dạng router "theo khe thông tin" (giống Adaptive-RAG, NAACL'24: chọn đường xử lý theo loại câu), không cần model.
- Router mức 0 có sẵn (`src/router.py`): tách chuỗi "sau đó", ảnh đầu/cuối, phủ định, tên riêng.

Router bằng model (SLM điền JSON, mức 1 trong `docs/doi_chieu_bai_giang.md`) **không ưu tiên**: thử Qwen2.5-1.5B viết lại
câu trước đây sai màu/vật 7/16 câu; GRAPE/TIGeR cũng cho thấy LLM nhỏ viết lại câu cho CLIP thường hại.

### 2.5 Chuẩn hoá điểm — hubness

*Nearest Neighbor Normalization* (NNN, EMNLP'24, arXiv 2410.24114) và *QB-Norm* (CVPR'22, arXiv 2112.12777): trừ cho mỗi
ảnh "độ phổ biến" của nó với một ngân hàng câu tham chiếu — tăng truy hồi cho CLIP/BLIP/SigLIP mà không huấn luyện.
Rẻ (chỉ cần vector câu) nên đã đo (mục 3).

### 2.6 Dịch và đa ngôn ngữ

Lỗi dịch là nguyên nhân trượt đã ghi nhận (KIS16 'quả thơm' → 'scented fruit', 'Thầy Linh' → 'The priest'). Hai hướng:
(a) bỏ bớt phụ thuộc dịch bằng model hiểu tiếng Việt trực tiếp — Qwen3-VL-Embedding (có tiếng Việt), MetaCLIP 2
worldwide (đã ghi ở tài liệu 03/12); (b) dịch tốt hơn — vinai-translate-vi2en-v2 (448M, INTERSPEECH'22; **AGPL-3.0**,
cần code MBart mới).

### 2.7 Gộp đặc trưng / learning-to-rank

Khi đã có nhiều tín hiệu (SigLIP2, DFN, ô ảnh, giờ, số người, luật, Qwen3-VL, reranker), cộng tay trọng số dễ quá khớp
với 24 câu chỉnh. Hướng chuẩn: **LambdaMART** (LightGBM — đã cài trên máy) học trên **câu giả** do VLM viết từ chính ảnh
(kiểu InPars / Promptagator: sinh câu hỏi từ tài liệu để có dữ liệu huấn luyện miễn phí) — mỗi ảnh có nhãn VLM thì sinh
được 1–3 câu kiểu đề thi, đủ vài nghìn câu để học trọng số. Đề xuất, chưa làm (cần nhãn VLM ở 2.3 trước).

### 2.8 Hệ thống mới nhất cùng bộ dữ liệu / cùng thể thức

| Hệ thống | Kỹ thuật chính | Bài học cho nhóm |
|---|---|---|
| multiXview — **thắng** CASTLE Grand Challenge MM'25 (interactive) | nhúng ảnh + lời nói (ASR) + mô tả cảnh; trình phát đồng bộ nhiều camera; dòng thời gian | bộ đề của nhóm là ảnh tĩnh (không có âm thanh) nên phần ASR không áp dụng; phần dòng thời gian + mô tả cảnh thì có |
| CASTLE @ EgoVis CVPR'26 (QA 4 lựa chọn, 185 câu): WDL hạng 1 (0,58), MARS hạng 2, CuriosAI hạng 4 (0,50) | lời thoại + tìm ảnh + lấy mẫu frame dày; vòng lặp agent chọn nguồn bằng chứng; Search–Verify–Answer | "kỷ luật kiểm chứng quan trọng hơn đổi cấu trúc tìm kiếm" (CuriosAI) — khớp với bài học nộp sai của nhóm |
| EgoLife (CVPR'25) | 6 người sống chung 1 tuần (giống CASTLE), EgoGPT + EgoRAG | RAG theo thời gian cho câu hỏi dài ngày |
| MemoriEase 4.0 (LSC'26, hạng 3/15, truy hồi ad-hoc mạnh nhất) | CLIP/BLIP-2 + cross-encoder rerank + LLM đọc | cùng hướng 2.1–2.2 |
| PraK V4 — thắng VBS 2026; "Can Agents Win the VBS?" (arXiv 2609.07311) | agent chạy model cục bộ 1 GPU, dùng chung backend PraK | tác giả tự nhận agent được lợi thế (đọc đề ngay từ đầu) — so sánh chưa ngang |
| AIC 2025 (Vortex, U-CESE, MADTempo) | CLIP + SigLIP2 gộp RRF, tìm đa sự kiện | giống kiến trúc hiện tại của nhóm |

## 3. Kết quả đo chi tiết

### 3.1 Chuẩn hoá hubness NNN (`bench/nnn_eval.py`) — ÂM

Ngân hàng câu = câu của bộ chỉnh (đo trên bộ chỉnh thì bỏ chính câu đang đo); thử α ∈ {0,25…1}, k ∈ {4, 8, 16, 32}.
Trên bộ chỉnh không cấu hình nào vượt rõ gốc (tốt nhất 0,634 vs 0,632 — nhiễu). Cấu hình được chọn (α = 1, k = 8) trên
đề thi: **MRR 0,353 → 0,307**, R@1 0,312 → 0,250, R@30 0,521 → 0,479 → không bật. Giải thích: ngân hàng nhỏ (24 câu)
nên ước lượng "độ phổ biến" của ảnh nhiễu; ảnh CASTLE cùng 1 căn bếp, các ảnh "hub" lại thường chính là cảnh đông người
mà đề hay hỏi. (Paper dùng ngân hàng hàng trăm nghìn caption COCO — không có ở bài toán này.)

### 3.2 Định tuyến câu theo luật cho CLIP (`bench/clean_query_eval.py`) — TRUNG TÍNH

Bỏ khỏi phần đưa vào CLIP các câu con "Sau đó …/Trước đó …" và câu chỉ nói giờ (giờ đã có bộ lọc riêng). Bộ chỉnh
không có câu loại này nên đây là quy tắc thiết kế, chỉ báo trên đề thi:

| Biến thể | MRR | R@1 | R@5 | R@10 | R@30 | h1…h6 |
|---|---|---|---|---|---|---|
| Đang dùng (trung bình mọi câu con) | 0,353 | 0,312 | 0,375 | 0,417 | 0,521 | 0,234 / 0,375 / 0,329 / 0,307 / 0,394 / 0,478 |
| Bỏ câu "Sau đó/Trước đó" + câu giờ | 0,346 | 0,302 | 0,375 | 0,427 | 0,542 | … / 0,400 / 0,434 |
| + bỏ vector câu đầy đủ khi có câu bị loại | 0,347 | 0,302 | 0,385 | 0,438 | 0,562 | … / 0,402 / 0,432 |

Kéo được thêm đáp án vào top-10/30 (+2–4 điểm) nhưng hạng 1 giảm nhẹ (h6 0,478 → 0,432) → không bật mặc định; hợp làm
nút "tìm lại chỉ với sự kiện chính" cho người dùng.

### 3.3 Luật đồ vật (YOLO/COCO) và "1 mình" (`bench/upgrade_v2.py --only obj,alone`) — KHÔNG ĐỔI

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 |
|---|---|---|---|---|---|
| Đang dùng | 0,632 | 0,353 | 0,312 | 0,417 | 0,521 |
| + vật COCO ×0,5 | 0,626 | 0,352 | 0,312 | 0,417 | 0,510 |
| + "1 mình" ×1,0 | 0,632 | 0,353 | 0,312 | 0,417 | 0,531 |

Vật mà đề nhắc và YOLO biết (tủ lạnh, laptop, bồn rửa, chai, ly, sofa) thì CLIP vốn đã nhận ra; vật quyết định thắng
thua (dứa, ấm trà, thớt, đĩa cheese, gói trà Barry) nằm NGOÀI 80 lớp COCO → cần nhãn mở (YOLOE / VLM, mục 2.3; đã thử
YOLOE ở mục 3.8).

### 3.4 MetaCLIP 2 worldwide B/16 làm model thứ 3 (`bench/build_metaclip2.py` + `upgrade_v2.py --only q3`) — ÂM

Model CLIP đa ngôn ngữ (300+ thứ tiếng, đọc thẳng câu tiếng Việt). Nhúng 5.000 ảnh trên CPU ~10 phút. Từng model đứng
một mình (cosine thô, chưa có ô ảnh / giờ / số người):

| Model (đứng một mình) | Bộ chỉnh MRR: câu Việt / câu dịch Anh | Đề thi MRR: câu Việt / câu dịch Anh |
|---|---|---|
| SigLIP2 so400m (đang dùng) | 0,303 / 0,288 | 0,176 / 0,211 |
| DFN ViT-H (đang dùng, chỉ tiếng Anh) | — / 0,322 | — / 0,224 |
| MetaCLIP 2 worldwide B/16 | 0,250 / 0,157 | 0,098 / 0,155 |

Gộp vào cấu hình đang dùng (trọng số chọn trên bộ chỉnh):

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 |
|---|---|---|---|---|---|
| Đang dùng | **0,632** | 0,353 | 0,312 | 0,417 | 0,521 |
| + MetaCLIP 2 (câu Việt) ×0,5 | 0,553 | 0,350 | 0,312 | 0,417 | 0,479 |
| + MetaCLIP 2 (câu dịch) ×0,5 | 0,531 | 0,352 | 0,312 | 0,427 | 0,500 |
| + MetaCLIP 2 (cả hai) ×0,5 | 0,540 | 0,346 | 0,302 | 0,427 | 0,490 |

Bộ chỉnh chọn trọng số 0 (mọi mức đều kéo MRR chỉnh 0,632 → ≤ 0,55) → không bật. Bản B/16 yếu hơn hẳn 2 model đang
dùng; câu tiếng Việt của đề có lỗi gõ ("mặt áo", "sám") nên đọc thẳng tiếng Việt (0,098) còn thua đọc bản dịch (0,155).
Bản lớn (giant-378) để ở cell 7h phần E.

### 3.5 Qwen3-VL-Embedding-2B — model nhúng 2 tỷ tham số làm tầng xếp hạng lại (`bench/build_qwen3vl.py cand`) — ÂM

Máy không có GPU nên không nhúng cả 5.000 ảnh (≈ 7 giờ CPU); thay vào đó dùng đúng thiết kế **cascade**: cấu hình
đang dùng lấy top-K, Qwen3-VL-Embedding chấm lại các ảnh đó (hợp của top-30 cho 120 câu = 1.309 ảnh, cạnh dài 640 px,
trung bình 5,3 s/ảnh trên CPU khi chạy song song với YOLOE — ~2 giờ). Điểm cuối trong top-K = (1−β)·z(điểm cũ) + β·z(cosine Qwen), β chọn trên bộ chỉnh.
MRR ở bảng này tính trong top-30 nên cột "trước" là 0,350 (thay vì 0,353).

| Top-K | Câu đưa vào Qwen | β | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|
| — | (trước khi xếp lại) | 0 | 0,631 | **0,350** | 0,312 | 0,375 | 0,417 |
| 10 | tiếng Việt | 0,8 | 0,640 | 0,235 | 0,146 | 0,365 | 0,417 |
| 10 | bản dịch Anh | 0,7 | 0,639 | 0,232 | 0,156 | 0,344 | 0,417 |
| 20 | tiếng Việt | 0,7 | 0,674 | 0,258 | 0,177 | 0,365 | 0,417 |
| 30 | tiếng Việt | 0,7 | **0,681** | 0,274 | 0,198 | 0,375 | 0,448 |
| 30 | bản dịch Anh | 0,6 | 0,665 | 0,273 | 0,188 | 0,375 | 0,438 |

Theo mốc gợi ý (top-30, tiếng Việt): h1…h6 = 0,132 / 0,260 / 0,277 / 0,302 / 0,303 / 0,369, so với gốc 0,232 / 0,371 /
0,326 / 0,303 / 0,392 / 0,474. **Bộ chỉnh tăng mạnh (0,631 → 0,681) nhưng đề thi giảm mạnh (0,350 → 0,27)** → không bật.
Hai lý do đọc được từ số: (1) câu bộ chỉnh là mô tả đầy đủ, sạch, viết sau khi xem ảnh; đề thi là gợi ý cắt dần (h1 rất
ngắn) và có lỗi gõ — Qwen sụp nhất ở h1 (0,23 → 0,13); (2) ở đề thi, ảnh đúng và ảnh sai trong top-K thường là **cùng
một cảnh vài phút trước/sau** (cùng người, cùng áo — xem 3.8), thứ model nhúng "hiểu ngữ nghĩa" không tách được.
Bài học cho báo cáo: điểm MMEB cao không chuyển thành điểm trên camera cố định; luôn kiểm trên đề thật.

### 3.6 Luật đếm người chặt hơn (`bench/count_window_eval.py`) — DƯƠNG, ĐÃ BẬT

Ca KIS04 ("5 người… 1 nữ và 4 nam") trượt vì ảnh hạng 1 là cùng nhóm người 23 phút trước nhưng **6 người**: cửa sổ cũ
[n−3, n+1] = [2, 6] không phân biệt 5 với 6. Bộ đếm tay độc lập `bench/count_gt.jsonl` (22 ảnh, không trùng đáp án đề
thi) cho thấy YOLO (conf 0,3) đúng 20/22 và **chỉ đếm thiếu, tối đa 1** → cửa sổ [n−1, n]. Bộ chỉnh 24 câu không có câu
nói số người nên không phân xử được. **Nói rõ trong báo cáo:** nhóm đã xem số đề thi của vài cửa sổ trước khi lấy bộ
đếm tay ra đối chiếu; [n−1, n] được giữ vì khớp bộ đếm tay, không phải vì cao nhất trên đề thi (cao nhất là [n, n]):

| Cửa sổ "n người" (n ≥ 4) | Đề thi MRR | R@1 | R@10 | R@30 | h1…h6 |
|---|---|---|---|---|---|
| [n−3, n+1] (cũ) | 0,353 | 0,312 | 0,417 | 0,521 | 0,234 / 0,375 / 0,329 / 0,307 / 0,394 / 0,478 |
| **[n−1, n] (mới, theo bộ đếm tay)** | **0,360** | **0,323** | **0,427** | 0,521 | 0,234 / 0,375 / 0,334 / 0,315 / 0,394 / **0,510** |
| [n, n] (tham khảo — nhìn đề thi mới biết) | 0,373 | 0,344 | 0,427 | 0,521 | 0,265 / 0,406 / 0,335 / 0,325 / 0,394 / 0,510 |

Đã bật: `config.yaml` → `search.count_window: [1, 0]` (app đọc ở `do_search`). Chỉ 6 lượt đổi hạng và **không lượt nào
tụt**: KIS02 ("10 người") h3 15 → 7, h4 5 → 3, h6 2 → **1**; KIS04 ("5 người") h2 208 → 124, h6 110 → 70.
Kèm theo: bộ đọc số `mentioned_count` trước lấy **số đầu tiên** trong câu (KIS09: "1 người đàn ông nâng 1 cái máy
tính… Có 4 người trong bức ảnh" → 1), nay lấy **số lớn nhất** (→ 4; nhóm con không thể đông hơn cả ảnh) — có test.
Không đổi số đo (2 lượt bị ảnh hưởng, KIS09 h5/h6, vốn đã hạng 1). Chính ảnh đó cho thấy giới hạn của cả hai phía:
đề nói 4 người, ảnh thấy 5 (1 người sát mép phải), YOLO đếm 6 (2 khung chồng lên cùng 1 người — kiểu khung trùng này
có ở 244/3.769 ảnh có người; bỏ khung trùng không đổi kết quả trên bộ đếm tay nên chưa áp dụng).

### 3.7 Nhãn người bằng SigLIP2 + luật giới tính / màu áo (`bench/person_attrs.py`, `src/rules.py`) — KHÔNG CÓ LỢI

Trọng số SigLIP2 tải về máy cho vector câu trùng 100% với bản mã hoá trên Colab (cosine = 1,000 trên 12 câu mẫu).
Nhãn zero-shot cho 13.028 người: 14,9% được đoán là nữ; màu áo hay gặp: xanh navy 3.708, xám 2.464, trắng 1.419, xanh
dương 1.315, đỏ 1.047. Hoạ tiết **lệch nặng**: "checkered" 6.912 người (hơn nửa) — câu mẫu "a person wearing a
checkered shirt" hút mọi người → nhãn hoạ tiết gần như vô dụng.

| Cấu hình (lưới 576, chọn trên bộ chỉnh) | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 | sự kiện R@10 |
|---|---|---|---|---|---|---|
| Đang dùng | 0,632 | 0,353 | 0,312 | 0,417 | 0,521 | 0,583 |
| + giới tính (phạt ảnh thiếu nam/nữ) ×1 | 0,632 | 0,343 | 0,302 | 0,406 | 0,521 | 0,594 |
| + màu/hoạ tiết áo theo người ×1 | 0,652 | 0,350 | 0,312 | 0,417 | 0,521 | 0,583 |
| + giới tính ×1 + áo ×1 (tốt nhất trên bộ chỉnh) | **0,653** | 0,341 | 0,302 | 0,406 | 0,521 | 0,594 |

Luật áo giúp bộ chỉnh (+0,02, câu chỉnh tả áo rất kỹ) nhưng đề thi không đổi / giảm nhẹ → **không bật**
(`rule_weights: {}`; code + nút bật đã có trong app, `src/rules.py RuleBoost`). Hạng ở h6 của các câu khó có nhích
(KIS04 110 → 67 với luật giới tính, KIS01 216 → 180 với luật áo, KIS08 78 → 66) nhưng không câu nào vào top-10, và có
câu tụt (KIS12 144 → 173 với luật áo; KIS02 2 → 4).

Thử thêm **hiệu chỉnh xác suất** ("calibrate before use": chia xác suất mỗi lớp cho tần suất trung bình của lớp đó rồi
chuẩn hoá lại; `upgrade_v2.py --calib`): phân bố bớt lệch (checkered 6.912 → 2.573 người, navy 3.708 → 1.987) nhưng số
đo gần như không đổi — luật áo bộ chỉnh 0,652, đề thi 0,350, R@30 0,521 → 0,510 → giữ kết luận không bật.

### 3.8 Nhãn vật từ vựng mở YOLOE (`bench/yoloe_tags.py`, `OpenObjectScorer`) — KHÔNG CÓ LỢI

YOLOE-11L prompt-free gắn 418.820 nhãn trên 5.000 ảnh (512 tên khác nhau, ~84 nhãn/ảnh ở conf ≥ 0,1; 0,5 s/ảnh CPU).
Phủ được vật ngoài COCO (số ảnh có nhãn ở conf ≥ 0,15): dứa 498, thớt 306, ấm trà 118, chảo 287, tạp dề 53 — nhưng vật
quyết định của các câu khó thì **không thấy**: phô mai, giấy bạc, mã QR, nước cam (0 ảnh), gói trà (2 ảnh); còn khăn
(3.322 ảnh), tủ lạnh (3.040), đĩa (4.029) có ở gần hết ảnh nên không phân biệt được gì.

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 |
|---|---|---|---|---|---|
| Đang dùng | 0,632 | 0,353 | 0,312 | 0,417 | 0,521 |
| + vật YOLOE ×1 (IDF, độ tin cậy mềm) | 0,609 | 0,358 | 0,323 | 0,406 | 0,490 |

Bộ chỉnh giảm → không bật. Quan sát chung cho 3.5–3.8: **các ca trượt còn lại là "cảnh gần trùng"** — ví dụ KIS04:
ảnh hạng 1 (08_2064) và đáp án (08_3472) cùng căn bếp, cùng nhóm người, cùng áo, cách nhau 23 phút; khác nhau ở số người
(6 vs 5) và vị trí đứng. Nhãn thuộc tính (giới tính, màu áo, vật) giống hệt nhau giữa 2 ảnh nên luật không tách được;
thứ tách được là **đếm chính xác** (3.6) và **quan hệ vị trí** ("đứng giữa 2 người") — chưa có công cụ.

### 3.9 Bộ định tuyến (router): trần "biết trước đáp án" (`upgrade_v2.py --oracle [--oracle-tile]`)

Router chọn trọng số theo từng câu. Để biết router **tốt nhất có thể** được bao nhiêu, cho mỗi lượt đề thi tự chọn cấu
hình tốt nhất (gian lận có chủ đích = giới hạn trên của mọi router chỉ chọn trong cùng lưới cấu hình, kể cả router
bằng LLM; nền ở bảng này là cửa sổ đếm cũ nên gốc 0,353):

| Router được chỉnh gì | Số cấu hình/câu | Đề thi MRR tối đa | Số lượt có cấu hình tốt hơn |
|---|---|---|---|
| Không (cấu hình cố định) | 1 | 0,353 | — |
| Trọng số MetaCLIP 2 (model thứ 3) | 6 | 0,377 | 17/96 |
| Trọng số 5 luật (giới tính, áo, vật COCO, 1 mình, vật YOLOE) | 576 | 0,363 | 39/96 |
| Trọng số ô ảnh + giới tính + áo + vật YOLOE | 256 | **0,419** | 55/96 |

→ Định tuyến **trọng số luật** gần như vô ích (trần +0,010); núm đáng định tuyến là **trọng số ô ảnh** (trần +0,066,
khớp đo cũ +0,053 ở `bench/router_probe.py`).

Thử router **không nhìn đáp án** cho trọng số ô ảnh (`bench/tile_router_eval.py`; lưới a, b ∈ {0; 0,25; 0,5; 1; 2},
chọn trên bộ chỉnh; nền đã có cửa sổ đếm mới nên gốc là 0,360):

| Router | Nhánh a (bộ chỉnh / đề thi) | Bộ chỉnh chọn | Bộ chỉnh MRR | Đề thi MRR |
|---|---|---|---|---|
| Không router (ô 0,5 mọi câu) | — | — | 0,632 | 0,360 |
| R-vật: câu nhắc đồ vật → a, còn lại → b | 12/24 · 63/96 | a = b = 0,5 (không định tuyến) | 0,632 | 0,360 |
| (hạng 2 trên bộ chỉnh: a = 0,5, b = 0,25) | | | 0,624 | 0,364 |
| R-người: câu tả người, không nhắc vật → a | 10/24 · 23/96 | a = b = 0,5 | 0,632 | 0,360 |

Bộ chỉnh chọn lại đúng trọng số chung → **router luật không thắng cấu hình cố định**; khoảng cách tới trần 0,419 là của
thông tin "câu nào cần ô ảnh" mà nội dung câu không lộ ra. Câu ngắn (< 8 từ, nơi ô ảnh hay hại) chỉ có ở đề thi (12/96)
nên luật "câu ngắn tắt ô" không chọn được trên bộ chỉnh. Muốn học router cần nhiều câu có nhãn hơn — để ở hướng phát
triển; router luật hiện có (`src/router.py`: chuỗi, ảnh đầu/cuối, phủ định) vẫn là gợi ý thao tác cho người dùng.

### 3.10 Qwen3-VL-Reranker-2B (cross-encoder) xếp hạng lại top-10 — DƯƠNG trên cả bộ chỉnh lẫn đề thi

`bench/rerank_qwen3vl.py score --device cpu --k 10 --max-side 640 --lang vi`: 120 câu × 10 ảnh = 1.200 cặp, 6,0 s/cặp
trên CPU (~2 giờ). Điểm cuối trong top-10 = (1−β)·z(điểm cũ) + β·z(điểm reranker), β chọn trên bộ chỉnh. Top-10 lấy
từ cấu hình lúc tạo `rerank_candidates.json` (cửa sổ đếm cũ) nên mốc "trước" là 0,350.

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@5 | R@10 | h1…h6 |
|---|---|---|---|---|---|---|
| Trước khi xếp lại | 0,631 | 0,350 | 0,312 | 0,375 | 0,417 | 0,232 / 0,371 / 0,326 / 0,303 / 0,392 / 0,474 |
| **Reranker β = 0,7 (chọn trên bộ chỉnh)** | **0,718** | **0,371** | **0,333** | **0,406** | 0,417 | 0,221 / 0,360 / 0,350 / **0,390** / **0,429** / 0,474 |
| Chỉ điểm reranker (β = 1) | 0,680 | 0,364 | 0,333 | 0,396 | 0,417 | 0,169 / 0,347 / 0,350 / 0,393 / 0,461 / 0,464 |

Đây là **kỹ thuật model lớn duy nhất của đợt 2 tăng trên cả hai bộ**: bộ chỉnh +0,087, đề thi +0,021, R@1 +0,021,
R@5 +0,031. Mức tăng tập trung ở gợi ý giữa và dài (h4 0,303 → 0,390, h5 0,392 → 0,429); h1 giảm nhẹ (0,232 → 0,221,
trong mức nhiễu). R@10 không đổi vì chỉ xếp lại bên trong top-10. Khác với model nhúng Qwen3-VL (mục 3.5, âm): cross-
encoder đọc câu và ảnh **cùng lúc**, nên so được chi tiết (ai đứng đâu, cầm gì) giữa các cảnh gần trùng.

Chưa bật trong app: trên CPU mất ~60 s/câu (10 cặp) — quá chậm khi thi. Trên Colab T4 cần đo lại tốc độ (kế hoạch:
`docs/ke_hoach_nang_cap_model_truy_van.md`). Đề xuất tích hợp: nút / tuỳ chọn "xếp lại top-10 bằng reranker", chạy sau
lượt tìm đầu, β = 0,7. Nên thử thêm top-20/30 trên GPU (trần R@30 = 0,521).

### 3.11 Qwen3-VL-Embedding-2B trên toàn bộ 5.000 ảnh (`bench/qwen_embed.py`, `bench/qwen_test.py`, 25/12) — DƯƠNG

Thành viên trong nhóm chạy trên Colab T4: nhúng cả 5.000 ảnh ở cạnh dài 960 px (~25 phút), mã hoá một câu 8 ms. Cùng bộ
chỉnh, đề thi, vector câu SigLIP2/DFN và quy tắc chọn như các mục trên; số gốc trong lần chạy đó là **0,348** (không
phải 0,353 — một lượt gần hoà điểm, khác máy). Số đầy đủ: `bench/qwen_test_results.txt`.

| Cấu hình đầy đủ (ô ảnh 0,5 + giờ 2 + số người 1) | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 |
|---|---|---|---|---|---|
| SigLIP2 + DFN (đang dùng) | 0,632 | 0,348 | 0,30 | 0,42 | 0,52 |
| **SigLIP2 + DFN + Qwen ×1,0 (bộ chỉnh chọn)** | **0,670** | **0,386** | 0,33 | 0,47 | 0,55 |
| SigLIP2 + Qwen, bỏ DFN (ô ảnh chỉ của SigLIP2) | 0,621 | 0,404 | 0,38 | 0,46 | 0,55 |

- Thêm Qwen làm model thứ 3 tăng trên cả bộ chỉnh lẫn đề thi (37 lượt đáp án lên hạng, 12 tụt, 47 giữ nguyên).
- Bỏ DFN cho đề thi cao hơn (0,404) nhưng bộ chỉnh thấp hơn gốc → không chọn theo quy tắc.
- Trái với mục 3.5: cascade trên top-30 (640 px) không kéo được ảnh ngoài top-30 vào; nhúng cả kho ở 960 px thì được.
- Chưa đưa vào app và `config.yaml`. Số đo chung với reranker và cửa sổ đếm mới: mục 3.12.

### 3.12 Đo gộp trên cùng một chỉ mục (`bench/combined_eval.py`, Colab T4, 28/12) — DƯƠNG

Chạy lại từ đầu trên Colab: nhúng 5.000 ảnh 25 phút, số ở mục 3.11 tái lập đúng (0,348 / 0,386 / 0,404). Số đầy đủ:
`bench/combined_results.txt`.

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@5 | R@10 |
|---|---|---|---|---|---|
| SigLIP2 + DFN, cửa sổ đếm cũ (gốc) | 0,632 | 0,348 | 0,302 | 0,375 | 0,417 |
| + cửa sổ đếm mới [n−1, n] | 0,632 | 0,355 | 0,312 | 0,375 | 0,427 |
| + Qwen embedding ×1 | 0,670 | 0,388 | 0,333 | 0,427 | 0,479 |
| **+ Qwen reranker top-10, β = 0,6** | **0,758** | **0,414** | **0,365** | **0,448** | 0,479 |

- Độ sâu top-10 và β = 0,6 đều chọn trên bộ chỉnh (top-20: 0,737, top-30: 0,746). Dòng cuối tính MRR trong top-30 (trước khi
  xếp lại là 0,385 theo cách tính này), nên mức tăng do reranker là 0,385 → 0,414.
- Khi đã có Qwen, cửa sổ đếm mới chỉ thêm 0,002 (0,386 → 0,388), coi như ngang nhau.
- Chọn lại trọng số ô ảnh / giờ / số người cho 3 model: bộ chỉnh 0,692 nhưng đề thi 0,373, thấp hơn giữ nguyên trọng số
  (0,388) → dấu hiệu khớp quá mức với 24 câu. Giữ trọng số cũ là quyết định có trước lần đo (ghi trong script), nhưng
  nếu áp quy tắc "chọn trên bộ chỉnh" cho cả các trọng số này thì số phải báo là 0,373.
- Từng mốc gợi ý sau rerank: 0,263 / 0,442 / 0,328 / 0,469 / 0,473 / 0,506; h3 giảm (0,358 → 0,328), h1 và h6 không đổi.
- Tốc độ trên T4 (fp16): 0,26 s/cặp, tức khoảng 2,6 s cho top-10. Chưa đưa vào app.

## 4. Phần cần GPU — cell 7h trên Colab

Máy cá nhân không có GPU rời nên model 2B chỉ chạy được ở ảnh 640 px (chậm) và không chạy nổi bản 8B / reranker /
VLM gắn nhãn cho 5.000 ảnh. Cell **7h** trong `colab_build_index.ipynb` gom hết phần GPU, kết quả ghi vào
`MyDrive/dres/upgrade_v2/` (mỗi file < 10 MB để đọc lại từ máy, không cần tải tay):

| Phần | Lệnh (đã viết sẵn trong cell) | Thời gian T4 | Ra file |
|---|---|---|---|
| A. Qwen3-VL-Embedding-2B, ảnh 896 px + vector câu | `bench/build_qwen3vl.py images … --key qwen3vl2b_896`, `… texts` | ~25–35 phút | `emb_qwen3vl2b_896/`, `qwen3vl_text_cache.npz` |
| B. Qwen3-VL-Reranker-2B chấm top-30 của 120 câu | `bench/rerank_qwen3vl.py score …` | ~20–30 phút | `rerank_scores_Qwen3-VL-Reranker-2B.json` |
| C. (tuỳ chọn) Qwen3-VL-Embedding-8B nén 4-bit | `build_qwen3vl.py … --quant 4bit --model Qwen/Qwen3-VL-Embedding-8B` | ~60–90 phút | `emb_qwen3vl8b/` |
| D. (tuỳ chọn) VLM Qwen3-VL-4B gắn nhãn JSON | `bench/vlm_label.py …` (đo bằng `bench/labels_eval.py`) | ~1,5–2 giờ | `qwen3vl4b_labels.jsonl` |
| E. (tuỳ chọn) MetaCLIP 2 worldwide **giant-378** (ViT-bigG, đa ngôn ngữ) | `bench/build_metaclip2.py --model facebook/metaclip-2-worldwide-giant-378 …` | ~30–45 phút | `emb_metaclip2g378/`, `metaclip2g378_text_cache.npz` |

Sau khi có file, đo trên máy (CPU, vài phút):
`python bench/upgrade_v2.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz --q3-key qwen3vl2b_896 --q3-cache <…>/qwen3vl_text_cache.npz`
và `python bench/rerank_qwen3vl.py eval --scores <…>/rerank_scores_Qwen3-VL-Reranker-2B.json`.
Danh sách ứng viên top-30 cho reranker (`bench/upgrade_v2/rerank_candidates.json`) đã tạo sẵn trên máy từ cấu hình đang
dùng — trên đề thi 50/96 lượt có đáp án trong top-30 (= trần của rerank).

## 5. Đưa vào báo cáo / slide như thế nào

- **Mục "Nâng cấp sau cuộc thi" của báo cáo** nên có 1 bảng duy nhất: kỹ thuật → paper → đo trên đề thật (MRR, R@1,
  R@10, R@30) → bật/không bật. Kết quả âm (NNN, bỏ câu "Sau đó") giữ lại trong bảng — thầy hỏi "đã thử gì" thì có số.
- **Câu trả lời cho "sao không dùng model vài tỷ tham số?"**: đã đo Qwen3-VL-Embedding-2B. Nhúng cả kho và làm model
  thứ 3 thì có lợi (0,348 → 0,386, mục 3.11); chỉ xếp lại top-30 hoặc MetaCLIP 2 B/16 thì không. Nói rõ là chưa đưa
  vào app.
- **Câu trả lời cho "rule-based?"**: hiện bộ luật (`src/rules.py`) như một tầng trung gian giữa câu tiếng Việt và
  nhãn máy gắn: câu nói gì thì kiểm đúng cái đó, giải thích được từng điểm cộng; định tuyến = chỉ bật luật khi câu nhắc.
- **Câu trả lời cho "dùng model mạnh gắn nhãn ảnh / đồ vật / người?"**: đã gắn nhãn toàn bộ 5.000 ảnh bằng YOLOE
  (4.585 lớp, 418.820 nhãn) và 13.028 người bằng SigLIP2 zero-shot (giới tính, màu áo, hoạ tiết). Nhãn phủ được vật lạ
  (dứa, thớt, ấm trà) nhưng không tách được "cảnh gần trùng" — đây là kết quả âm có giá trị, nên trình bày kèm ví dụ
  KIS04 (2 ảnh cùng bếp, cùng người, cách 23 phút, chỉ khác 5/6 người).
- **Câu trả lời cho "router?"**: trình bày bảng trần oracle (mục 3.9) — cho thấy nhóm đã đo xem router *có thể* được bao
  nhiêu trước khi xây, và vì sao chọn router luật (gợi ý thao tác) thay vì router học máy với 24 câu chỉnh.
- **Bài học phương pháp** (nên có 1 đoạn riêng): 3 kỹ thuật (Qwen3-VL-Embedding, luật áo, giới tính) làm bộ chỉnh tăng
  nhưng đề thi giảm. Giao thức "chọn trên bộ chỉnh, chỉ báo đề thi" + ghi rõ khi đã lỡ nhìn đề thi (mục 3.6) là thứ giữ
  cho bảng số trung thực.
- Không trình bày số của paper (MMEB, NNN trên COCO…) như số của nhóm — chỉ dùng làm lý do chọn thử.

## 6. Nguồn (bổ sung cho `docs/nghien_cuu_toi_uu.md`)

- Model nhúng/rerank MLLM: [Qwen3-VL-Embedding & Reranker (arXiv 2601.04720)](https://arxiv.org/abs/2601.04720) ·
  [model card 2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) · [Reranker 2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) ·
  [GitHub](https://github.com/QwenLM/Qwen3-VL-Embedding) · [GME (arXiv 2412.16855)](https://arxiv.org/abs/2412.16855) ·
  [jina-embeddings-v4 (arXiv 2506.18902)](https://arxiv.org/abs/2506.18902) · [jina-reranker-m0](https://huggingface.co/jinaai/jina-reranker-m0) ·
  [WeMM-Embedding (arXiv 2608.24053)](https://arxiv.org/pdf/2608.24053) · [RzenEmbed (arXiv 2510.27350)](https://arxiv.org/html/2510.27350v1)
- VLM gắn nhãn: [Qwen3-VL Technical Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631) ·
  [Vision-Free Retrieval (arXiv 2509.19203)](https://arxiv.org/abs/2509.19203) · [YOLOE (arXiv 2503.07465)](https://arxiv.org/abs/2503.07465) ·
  [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe) · CLIP prompt ensembling: [Radford et al. 2021 (arXiv 2103.00020)](https://arxiv.org/abs/2103.00020)
- Túi từ / gắn thuộc tính: [Yuksekgonul et al., ICLR'23 (arXiv 2210.01936)](https://arxiv.org/abs/2210.01936)
- Hubness: [NNN, EMNLP'24 (arXiv 2410.24114)](https://arxiv.org/abs/2410.24114) · [QB-Norm, CVPR'22 (arXiv 2112.12777)](https://arxiv.org/abs/2112.12777)
- Định tuyến: [Adaptive-RAG, NAACL'24 (arXiv 2403.14403)](https://arxiv.org/abs/2403.14403)
- Học xếp hạng với câu giả: [InPars (arXiv 2202.05144)](https://arxiv.org/abs/2202.05144) · [Promptagator (arXiv 2209.11755)](https://arxiv.org/abs/2209.11755)
- Dịch: [vinai-translate-vi2en-v2](https://huggingface.co/vinai/vinai-translate-vi2en-v2) · [VinAI_Translate (GitHub)](https://github.com/VinAIResearch/VinAI_Translate)
- CASTLE: [multiXview, MM'25](https://dl.acm.org/doi/10.1145/3746027.3760243) · [CASTLE MM'25 challenge](https://castle-dataset.github.io/challenges/mm25) ·
  [Kết quả CASTLE @ EgoVis CVPR'26 (arXiv 2608.22914)](https://arxiv.org/abs/2608.22914) · [WDL (arXiv 2606.00712)](https://arxiv.org/abs/2606.00712) ·
  [CuriosAI (arXiv 2605.27800)](https://arxiv.org/abs/2605.27800) · [EgoLife, CVPR'25 (arXiv 2503.03803)](https://arxiv.org/abs/2503.03803)
- LSC / VBS / AIC: [MemoriEase 4.0, LSC'26](https://doi.org/10.1145/3810984.3817080) · [LSC review (arXiv 2506.06743)](https://arxiv.org/abs/2506.06743) ·
  [VBS hall of fame](https://videobrowsershowdown.org/hall-of-fame/) · [Can Agents Win the VBS? (arXiv 2609.07311)](https://arxiv.org/abs/2609.07311) ·
  [SOICT'25 query expansion + metadata (arXiv 2512.06334)](https://arxiv.org/abs/2512.06334) · [MADTempo (arXiv 2512.12929)](https://arxiv.org/abs/2512.12929) ·
  [Vortex (arXiv 2606.19682)](https://arxiv.org/abs/2606.19682)
