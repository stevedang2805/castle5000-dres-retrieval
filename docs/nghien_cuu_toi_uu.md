# Nghiên cứu tối ưu theo từng module — chắt lọc + tài liệu tham khảo

_Soạn 03/12/2026. Mọi con số "đo trên bài thi" lấy từ `Thi Chinh Thuc.json`, `bench/kis_official.jsonl` (16 câu KIS × 6 mức gợi ý)
và nhật ký app lúc thi. Con số của paper là trên bộ dữ liệu của paper đó — **không so trực tiếp** với số của mình._

## 0. Tóm tắt — sắp theo yêu cầu báo cáo của thầy

Thầy yêu cầu nhấn mạnh 3 phần: **so sánh với các đội khác**, **vì sao câu X không làm được**, **hệ thống thiếu chức năng gì**.
"Thiếu chức năng gì" là phần *đề xuất* — không cần cài hết. Nên chia việc thành 3 nhóm:

**A. Đã cài sau buổi thi — chỉ cần đo (1 lượt Colab: cell 4c + 7c).** Mỗi tính năng gắn với một lý do trượt cụ thể:

| Câu trượt (số đội khác làm được) | Nguyên nhân (log thi) | Tính năng đã thêm |
|---|---|---|
| KIS02 (10/16), KIS10 (13/16) | Ảnh đúng đã ở top-5 (KIS02: hạng 1 ở giây 15) mà người không chọn / không nộp | Số người hiện trên từng ảnh + lọc số người (KIS02 "10 người"), ô ảnh cho vật nhỏ (KIS10) |
| KIS03 (11/16), QA01 | 18 lần bấm nộp bị chặn: chưa tick quyền / chưa chọn evaluation (KIS03 mất ~1 phút, giây 80–134), nộp sai giờ 2 lần | Tự kết nối + chọn evaluation khi mở app, biểu ngữ "CHỈ XEM", tự đọc giờ |
| KIS13 (10/16), KIS15 (9/16), KIS05 (8/16) | Đúng sự kiện nhưng lệch frame / hạng thấp | Thanh tua, nút ±, phím ← →, nhảy đầu/cuối đoạn khớp |
| KIS16 (15/16), KIS10 | Đúng sự kiện nhưng hạng 14; các lần tìm sau bị dịch hỏng ('quả thơm' → 'scented fruit', 'trái thơm' → "yeah, yeah…", 'nước cam hộp hay cam chai' → 'orange juice or orange juice') | Bảng thuật ngữ + loại bản dịch hỏng |
| KIS10 (chai nước cam) | Vật quá nhỏ khi ảnh bị thu về 384 px | Chỉ mục ô ảnh 4×2 (chờ benchmark) |
| QA: 34 lần nộp sai | Đoán liên tiếp khi bài trước chưa chấm | Chặn đáp án cùng nghĩa + cảnh báo bài đang chờ chấm |
| KIS01 (2/16), KIS04 (5/16) | Câu khó với mọi đội (câu ghép nhiều người) | — (đưa vào hướng phát triển) |

**B. So sánh với 15 đội — dữ liệu đã đủ, chỉ cần làm bảng/biểu đồ** (mục 4).

**C. Hướng phát triển — trình bày, không cài trước buổi báo cáo** (mỗi mục có bằng chứng từ bài thi + paper):

| Hướng | Vì sao cần (bằng chứng) | Paper |
|---|---|---|
| Relevance feedback 👍/👎 nhiều ảnh | Nhóm lỗi B: đúng cảnh, hạng thấp | Ma & Ngo ICMR'25; PicHunter; SOMHunter; Exquisitor |
| Tự tìm lại khi có gợi ý mới | Gợi ý hiện mỗi 50 s; đội khác giải phần lớn câu ở gợi ý 2–4 | VBS 2025 (KIS chữ hiện dần) |
| Tự phân tích câu (số người, "sau đó", phủ định) | Số người có ở 8/16 câu ngay giây 0; tìm chuỗi dùng 0 lần | LifeInsight 2.0; NegBench (CVPR'25) |
| Model đa ngôn ngữ MetaCLIP 2 | Dịch hỏng ở KIS16, KIS03 | Meta CLIP 2 (NeurIPS'25) |
| Câu dài: gộp soft-AND / Long-CLIP | SigLIP2 chỉ đọc 64 token, 6/16 câu đầy đủ bị cắt | Long-CLIP, FG-CLIP |
| Phát hiện vật theo chữ tự do | Vật nhỏ, vật không có trong COCO (dứa, đĩa cheese) | YOLOE |
| Rerank bằng VLM chuyên dụng | VLM kiểm chứng hiện chậm | jina-reranker-m0, Rank-Nexus |
| Sinh ảnh từ câu rồi tìm ảnh-ảnh | Câu mô tả tư thế/bố cục khó viết bằng chữ | VisRet |

Nếu sau lượt Colab còn thời gian: thử MetaCLIP 2 (chỉ sửa config, ~20 phút build) để có thêm một dòng "đã thử" trong bảng ablation.

**Không làm:** ASR (dữ liệu là ảnh tĩnh, không có âm thanh), OCR (4/16 câu nhắc chữ, 3 câu đã làm đúng; chữ qua camera mắt cá rất
nhỏ), Milvus/Elasticsearch/FastAPI từ hệ AIC (5.000 ảnh tìm bằng numpy ~1 ms), fine-tune model (không đủ dữ liệu/thời gian),
đo "điểm kỳ vọng" và đồng hồ điểm (bảng thi đã hiện điểm; chọn cấu hình chỉ cần hạng ảnh đúng theo mức gợi ý).

## 1. Ràng buộc rút ra từ bài thi (dùng để chọn kỹ thuật)

| Ràng buộc | Số đo |
|---|---|
| Công thức điểm (khớp 275/275 lần đúng, sai lệch < 1 điểm) | `1000 − 500·giây/thời lượng − 100·số lần sai trước khi đúng`; KIS 300 s, QA 480 s; câu không đúng = 0 (không âm); thứ tự giữa các đội không ảnh hưởng |
| Gợi ý hiện dần | giây 0 / 50 / 100 / 150 / 200 / 250; câu đầy đủ chỉ ở giây 250 |
| Giờ trong câu | 0/16 câu ở h1–h3; 15/16 câu ở h6 → chỉ có ích sau giây 250 |
| **Số người trong câu** | **8/16 câu ở h1 (giây 0)**, 12/16 ở h3, 13/16 ở h6 |
| "Sau đó / trước đó" | 4/16 câu (KIS01, 03, 05, 16), chỉ ở gợi ý muộn |
| Phủ định ("1 mình", "không có ai") | 2/16 câu (KIS03, KIS11) |
| Độ dài câu | SigLIP2 giới hạn **64 token**: 6/16 câu tiếng Việt đầy đủ vượt giới hạn (TB 4,9 câu con/đề) |
| Nhóm lỗi KIS | A (máy đúng, người không nộp) 3 · B (đúng sự kiện, hạng thấp/lệch frame) 4 · C (máy không ra) 2 · đúng 7 |
| Nộp sai | mỗi lần −100 (= chậm 60 s ở KIS, 96 s ở QA) |

## 2. Theo từng module

Mỗi mục: **Hiện trạng · Vấn đề · Kỹ thuật từ tài liệu · Khuyến nghị và cách đo**.

### M1. Encoder ảnh–chữ (backbone)
- **Hiện trạng:** SigLIP2 SO400M (đa ngôn ngữ, câu VI + EN) + DFN ViT-H-14 (EN), gộp z-score.
- **Vấn đề:** dịch sai ('trái thơm' → chuỗi vô nghĩa, 'Thầy Linh' → 'The priest'); SigLIP2 đa ngôn ngữ bị "trôi" ở ngôn ngữ không phải tiếng Anh (Where Do Multilingual VLEs Fail…, 2026).
- **Tài liệu:**
  - *Meta CLIP 2: A Worldwide Scaling Recipe* (NeurIPS'25): học trực tiếp alt-text bản ngữ 300+ ngôn ngữ, ViT-H/14 vượt mSigLIP/SigLIP 2 trên XM3600, không mất điểm tiếng Anh. **Có sẵn trong open_clip** (`ViT-H-14-worldwide-378`, `metaclip2_worldwide`) — đã kiểm tra.
  - *Perception Encoder* (PE-Core, Meta 2025): mạnh nhất zero-shot tiếng Anh. Có sẵn `PE-Core-L-14-336`, `PE-Core-bigG-14-448`.
  - *FG-CLIP 2* (2025): song ngữ Anh–Trung, chi tiết + câu dài — không có tiếng Việt.
  - *ViCLIP-OT* (2026): CLIP cho tiếng Việt, vượt CLIP/SigLIP trên UIT-OpenViIC, KTVIC — dữ liệu chú thích kiểu khác, cần kiểm tra trọng số công khai.
  - Hệ thống AIC 2025 (Vortex, U-CESE): CLIP + SigLIP2 gộp RRF — giống hướng của mình.
- **Khuyến nghị:** thêm MetaCLIP 2 làm model thứ 3 (chỉ sửa `config.yaml` + build index ~15–20 phút trên T4), chạy benchmark 3 cấu hình: 2 model cũ / + MetaCLIP 2 / MetaCLIP 2 thay DFN. Giữ nếu hạng ảnh đúng ở h1–h3 tốt lên.

### M2. Câu dài, nhiều chi tiết
- **Hiện trạng:** `split=True`: mã hoá cả câu + từng câu con, lấy trung bình (`query_mode: avg`); có sẵn `multi` (z-score từng câu rồi trung bình).
- **Vấn đề:** 64 token SigLIP2 / 77 token CLIP; trung bình 5 câu con làm loãng chi tiết quan trọng.
- **Tài liệu:** *Long-CLIP* (ECCV'24, +25% recall câu dài), *FG-CLIP* (ICML'25), *Fix-CLIP* (2025) — đều cần trọng số mới và chủ yếu tiếng Anh.
- **Khuyến nghị (không cần model mới):** thêm cách gộp **soft-AND** (ảnh phải khớp *mọi* câu con: lấy trung bình của các z-score thấp nhất / log-sum-exp âm) và đo cùng `avg`, `multi` theo từng mức gợi ý. Long-CLIP/FG-CLIP ghi vào "hướng phát triển".

### M3. Vật nhỏ (chai nước cam, đĩa cheese…)
- **Hiện trạng:** ô ảnh 4×2 (448 px) — `build_tiles.py`, cell 4c, `tile_weight` đang 0 chờ benchmark.
- **Tài liệu:** *DetailCLIP* ("Complete Cover": chia ảnh thành ô nhiều tỉ lệ — cách của mình là bản không cần huấn luyện); *SORCE* (2025) và *Find your Needle / MaO* (2025): CLIP giảm mạnh khi vật nhỏ — xác nhận vấn đề; *MRD*, *RAP* (2025): phóng to theo vùng cho MLLM — app đã làm ở tab QA (cắt người phóng to hỏi VLM).
- *YOLOE* (2025, "Real-Time Seeing Anything"): phát hiện vật theo **chữ tự do** ("pineapple", "orange juice bottle"), nhanh hơn YOLO-World 1,4× trên T4, +3,5 AP LVIS.
- **Khuyến nghị:** đo ô ảnh trước (đã có). YOLOE để sau: dùng làm bộ lọc "ảnh có vật X" cho vài vật hay hỏi.

### M4. Đếm người, phủ định, thuộc tính người
- **Hiện trạng:** YOLO đếm người (conf 0,3), ô "👤 Số người" lọc theo khoảng, gợi ý khi câu nhắc "N người"; tab Người gom nhóm đếm người khác nhau.
- **Tài liệu:**
  - *HoloCount* (2026), *Can VLMs Count?* (2025): Qwen2.5-VL **đếm thiếu**, chính xác khi < 10 vật, sụp ở cảnh đông → hợp với KIS02 "10 người" (máy đếm thiếu).
  - *Vision-Language Models Do Not Understand Negation* (CVPR'25, NegBench): CLIP gần như không phân biệt câu khẳng định/phủ định → "nấu ăn 1 mình, không có ai nấu cùng" không nên để CLIP xử lý.
  - Đếm người khác nhau trong video: gom tracklet + re-ID; rủi ro chính ở camera cố định là đếm trùng người ra vào lại.
- **Khuyến nghị:** (a) số người là tín hiệu **có từ giây 0** ở 8/16 câu → tự áp bộ lọc dạng **cận dưới** `≥ N−1` (câu "2 người đàn ông…" không có nghĩa là ảnh chỉ có 2 người; YOLO đếm thiếu), chỉ dùng cả cận trên khi câu nói tổng ("Có N người trong ảnh"); (b) "1 mình / không có ai khác" → số người ≤ 1–2 thay vì đưa chữ phủ định cho CLIP; (c) đo bật/tắt theo mức gợi ý.

### M5. Gộp điểm nhiều model
- **Hiện trạng:** z-sum (mặc định) hoặc RRF (`search.fusion`).
- **Tài liệu:** kết quả không thống nhất — gộp theo điểm có chuẩn hoá thắng RRF khi ghép CLIP + SigLIP (Mixpeek), RRF an toàn hơn khi thang điểm khác nhau; ablation đa phương thức: không quy tắc nào thắng mọi nơi.
- **Khuyến nghị:** benchmark đã có 2 biến thể — chỉ cần đọc số. Ưu tiên thấp.

### M6. Hiểu câu và viết lại câu
- **Hiện trạng:** bảng thuật ngữ + Google/opus-mt, loại bản dịch hỏng; đọc giờ, số người.
- **Tài liệu:**
  - *GRAPE* (2025): LLM viết lại câu cho CLIP **thường không hiệu quả** vì LLM không biết phân phối dữ liệu của CLIP; *TIGeR* (2024): LLM yếu còn làm hại → với Qwen 3B trên T4, kỳ vọng thấp.
  - *VisRet* (2025): sinh ảnh từ câu bằng text-to-image rồi tìm ảnh-ảnh, +24–33% NDCG@10 trên benchmark của họ (nhiều thực thể, nhiều tư thế). Tốn 1–3 s/ảnh trên T4 — đáng thử như thí nghiệm, không nên bật lúc thi.
  - *LifeInsight 2.0* (LSC'24): **bộ tự phân tích câu** + tìm theo thời gian + ghép CLIP/BLIP-2; *MADTempo* (2025): LLM tăng cường câu + tìm nhiều sự kiện.
- **Khuyến nghị:** làm bộ phân tích câu bằng luật (rẻ, chắc, giải thích được): số người, phủ định, "sau đó/trước đó", giờ (đã có). Mỗi tín hiệu hiện trên thanh trạng thái, tắt được. LLM viết lại câu / VisRet → thí nghiệm phụ.

### M7. Tìm theo thời gian, chuỗi sự kiện
- **Hiện trạng:** ATLAS DP (lấy từ hệ AIC), ô "sự kiện xảy ra SAU", đề E1/E2; gom sự kiện; tua frame + nhảy đầu/cuối đoạn.
- **Tài liệu:** Myscéal / E-Myscéal / MyEachtra (LSC: cơ chế truy vấn theo thời gian), VISIONE, PraK Tool (hoạt động cách xa nhau), ensemble CLIP+BEiT-3 với câu hỏi đầu/cuối đoạn (2025), AIO_Trình (gộp điểm các đoạn liên tiếp).
- **Vấn đề lúc thi:** tìm chuỗi dùng **0 lần**.
- **Khuyến nghị:** không cần thuật toán mới — cho bộ phân tích câu (M6) **tự tách** "… Sau đó …" thành chuỗi khi câu có cụm này (4/16 câu), hiện cả kết quả 1 câu và kết quả chuỗi để người chọn.

### M8. Xếp hạng lại / kiểm chứng bằng VLM
- **Hiện trạng:** Qwen2.5-VL-3B hỏi có/không cho top-N (`--vlm-rerank`).
- **Tài liệu:** *jina-reranker-m0* (Qwen2-VL-2B, hỗ trợ chữ→ảnh, đa ngôn ngữ, giấy phép CC-BY-NC — dùng cho đồ án được), *Rank-Nexus* (2026, xếp hạng danh sách bằng VLM 2B), *MM-R5* (2025).
- **Khuyến nghị:** đọc số biến thể `--vlm-rerank 10` trong cell 7c trước; nếu VLM kiểm chứng có lợi mà chậm → thử jina-reranker-m0 (một lượt forward, không sinh chữ, nhanh hơn).

### M9. Relevance feedback (phản hồi của người dùng)
- **Hiện trạng:** chỉ có "🧲 Tìm ảnh giống" với 1 ảnh, bỏ ngữ cảnh câu chữ.
- **Tài liệu:**
  - *Robust Relevance Feedback for Interactive Known-Item Video Search* (Ma & Ngo, ICMR'25): đánh giá đúng thể thức **câu hiện dần 3 vòng**, đưa 16/17 câu t-KIS của VBS lên hạng 1; vượt PicHunter.
  - *PicHunter* (Bayes), *SOMHunter* (ACM MM'20; Lokoč: người dùng thật thành công 70% câu khó), *Exquisitor* (LSC'24, VBS'25: phản hồi + hội thoại).
- **Khuyến nghị (ưu tiên cao):** cho bấm 👍/👎 nhiều ảnh → câu truy vấn mới = câu chữ + α·trung bình 👍 − β·trung bình 👎 (Rocchio, từng model riêng, embedding ảnh có sẵn) → tìm lại. Đánh giá bằng **người dùng giả lập** như các paper trên: mỗi vòng gợi ý, "người giả" bấm 👍 ảnh giống đáp án nhất trong top hiển thị. Nhắm nhóm lỗi B.

### M10. Tương tác / giao diện
- **Hiện trạng (sau nâng cấp):** tua frame, phím ← →, nhảy đầu/cuối đoạn, biểu ngữ quyền nộp, tự kết nối, cảnh báo QA đang chờ.
- **Tài liệu:** Lokoč et al. 2023 (bài học VBS lần 11): CLIP + tương tác là nền; **người dùng và cách viết câu** ảnh hưởng lớn — khớp với log thi (nhóm A); Lokoč et al. MMM'23: viết lại câu tương tác; VBS 2025: câu known-item hiện dần (gợi ý ở giây 60/120).
- **Khuyến nghị:** tự tìm lại khi có gợi ý mới (hỏi DRES mỗi 10–15 s), giữ ảnh đang chọn, đánh dấu ảnh mới vào top. Ghi nhật ký để đo lại sau.

### M11. QA
- **Hiện trạng:** 6/6 câu QA đúng; mất điểm vì 34 lần nộp sai (đã có chặn cùng nghĩa + chờ chấm).
- **Tài liệu:** Memento 4.0, MemoriEase 2.0, MyEachtraX (LSC'24, NTCIR-18): tìm sự kiện rồi đưa cho LLM/VLM trả lời (RAG); MyEachtraX: **khâu tìm kiếm là yếu tố chính** quyết định độ chính xác.
- **Khuyến nghị:** giữ nguyên; đếm số lớn ưu tiên YOLO (VLM đếm thiếu ở cảnh đông — M4).

### M12. Đánh giá và thực nghiệm (cho báo cáo)
- **Tài liệu:** DRES — Rossetto et al. MMM'21 (*A System for Interactive Multimedia Retrieval Evaluations*), Sauter et al. TOMM'24 (*Performance Evaluation in Multimedia Retrieval*); VBS 2025 results (arXiv 2509.12000); LSC review 2022–24 (arXiv 2506.06743).
- **Khuyến nghị:** bảng ablation "kỹ thuật (lấy từ paper nào) → hạng ảnh đúng ở h1…h6" trên cùng 16 câu + chạy lại log thi; mục Related work đặt hệ thống cạnh VBS/LSC; so sánh định lượng chỉ với 15 đội cùng bài thi.

## 3. Chạy lại "pipeline SOTA" từ đầu tới cuối?

Không khả thi ở dạng nguyên hệ thống (vitrivr, VISIONE, Exquisitor, lifeXplore là cả bộ phần mềm lớn; thành phần quyết định là
người điều khiển). Khả thi và đáng tin: **tái hiện kỹ thuật cốt lõi** của mỗi paper thành biến thể trong `benchmark.py`, cùng dữ
liệu, cùng 16 câu × 6 mức gợi ý, cùng thước đo; tương tác thì dùng người dùng giả lập (M9).

| Biến thể | Đại diện cho | Trạng thái |
|---|---|---|
| 1 model CLIP | baseline kiểu VBS 2022 | thêm 1 dòng config |
| 2 model gộp (SigLIP2 + DFN) | LifeInsight / Vortex (ensemble) | có |
| + MetaCLIP 2 | Meta CLIP 2 (đa ngôn ngữ) | cần build index |
| avg / multi / soft-AND | câu dài (Long-CLIP — bản không huấn luyện) | avg, multi có; soft-AND cần thêm |
| + ô ảnh | DetailCLIP (Complete Cover) | có, chờ cell 4c |
| + bộ phân tích câu | LifeInsight 2.0 | giờ có; số người/phủ định/chuỗi cần thêm |
| + tìm chuỗi | VISIONE / MADTempo / ATLAS | có |
| + VLM kiểm chứng | reranking bằng VLM | có |
| + relevance feedback (người giả lập) | Ma & Ngo ICMR'25 / PicHunter | cần thêm |
| RRF vs z-sum | các nghiên cứu gộp điểm | có |

## 4. So sánh với các đội (số liệu từ `Thi Chinh Thuc.json` + bảng điểm)

| Hạng | Đội | Điểm TB | KIS đúng | QA đúng | Lần nộp sai | Trung vị thời gian tới đáp án đúng (s) | Điểm mất vì sai / câu | Tỉ lệ nộp đúng |
|---|---|---|---|---|---|---|---|---|
| 1 | SangeRen | 784 | 14 | 6 | 11 | 68 | 18 | 65% |
| 2 | ChickenGuy | 721 | 15 | 6 | 9 | 140 | 32 | 70% |
| 3 | ♈♈Aries♈♈ | 672 | 15 | 6 | 27 | 101 | 105 | 44% |
| 8 | UIA | 586 | 14 | 6 | 26 | 168 | 105 | 43% |
| 12 | MiguelMiguel | 461 | 8 | 6 | 35 | 147 | 55 | 29% |
| **13** | **RongChoiw** | **445** | **7** | 6 | 34 | 117 | 50 | 28% |
| 16 | DoubleH | 432 | 9 | 6 | 53 | 151 | 105 | 22% |

- **Yếu tố quyết định thứ hạng là số câu KIS làm được:** tương quan hạng (Spearman) giữa điểm TB và số KIS đúng = **0,90**;
  với số lần nộp sai = −0,52; với tốc độ = −0,51. QA gần như đội nào cũng 6/6 nên không tạo khác biệt.
- **RongChoiw:** khi làm được thì không chậm (trung vị 117 s, nhanh hơn 9 đội) và điểm mất vì nộp sai trước khi đúng (50/câu)
  thấp hơn 11/15 đội — vấn đề chính là **chỉ làm được 7/16 KIS** (thấp nhất, bằng Pandora) và tỉ lệ nộp đúng 28%.
- **Câu "dễ" mà mình trượt** (≥ 10 đội làm được, phần lớn ở gợi ý 2–3): KIS16 (15/16, chủ yếu gợi ý 2–3), KIS10 (13/16, 7 đội
  ở gợi ý 2), KIS03 (11/16, 6 đội ở gợi ý 2), KIS02 (10/16, 4 đội ngay gợi ý 1), KIS13 (10/16, 7 đội ở gợi ý 4).
  Đây là 5 câu nên phân tích kỹ trong phần "vì sao câu X không làm được" (bảng ở mục 0A).
- **Câu khó với mọi đội:** KIS01 (2/16), KIS04 (5/16) — trượt câu này không phải điểm yếu riêng.
- Biểu đồ nên làm cho slide: (1) cột điểm TB 16 đội, tô màu đội mình; (2) điểm TB theo số KIS đúng (ρ = 0,90);
  (3) bảng nhiệt câu × đội: ô = gợi ý thứ mấy thì đội đó làm đúng.

## 5. Nguồn

- CASTLE 2024: [arXiv 2503.17116](https://arxiv.org/pdf/2503.17116) · [castle-dataset.github.io](https://castle-dataset.github.io) · [CASTLE Grand Challenge MM'25](https://castle-dataset.github.io/challenges/mm25)
- VBS: [Results of VBS 2025 (arXiv 2509.12000)](https://arxiv.org/pdf/2509.12000) · [Lokoč et al. 2023, Multimedia Systems](https://iris.cnr.it/handle/20.500.14243/463462) · [Lokoč et al. MMM'23, CLIP + text query reformulation](https://dblp.org/rec/conf/mmm/LokocVDP23.html) · [IViSE CVPRW 2025](https://pure.uva.nl/ws/files/273967534/Rossetto_Overview_of_the_1st_International_Workshop_on_Interactive_Video_Search_CVPRW_2025_paper.pdf)
- LSC: [Review 2022–24 (arXiv 2506.06743)](https://arxiv.org/html/2506.06743v1) · [Exquisitor LSC'24](https://pure.uva.nl/ws/files/232504190/3643489.3661132-1.pdf) · [VISIONE LSC'24](https://iris.cnr.it/bitstream/20.500.14243/485022/3/2024-LSC1.pdf) · [PraK Tool](https://graphics.uni-konstanz.de/publikationen/Vopalkova2024SearchingTemporallyDistant/paper.pdf) · [Memento 4.0](https://doras.dcu.ie/30691/1/memento_4.pdf) · [E-Myscéal](https://doras.dcu.ie/27801/1/EMySce%CC%81al.pdf)
- Relevance feedback: [Ma & Ngo ICMR'25 (arXiv 2505.15128)](https://arxiv.org/abs/2505.15128v1) · [SOMHunter / Bayesian RF](https://www.aminer.cn/pub/636545f290e50fcafd6abf30/evaluating-a-bayesian-like-relevance-feedback-model-with-text-to-image-search)
- Encoder: [Meta CLIP 2 (arXiv 2507.22062)](https://arxiv.org/abs/2507.22062v3) · [Perception Encoder (arXiv 2504.13181)](https://arxiv.org/pdf/2504.13181) · [SigLIP 2 (arXiv 2502.14786)](https://arxiv.org/pdf/2502.14786) · [FG-CLIP 2 (arXiv 2510.10921)](https://arxiv.org/pdf/2510.10921) · [ViCLIP-OT (arXiv 2602.22678)](https://arxiv.org/abs/2602.22678) · [Multilingual VLE failures (arXiv 2608.30725)](https://arxiv.org/pdf/2608.30725)
- Câu dài: [Long-CLIP (arXiv 2403.15378)](https://arxiv.org/pdf/2403.15378) · [FG-CLIP (arXiv 2505.05071)](https://arxiv.org/pdf/2505.05071) · [Fix-CLIP (arXiv 2507.10095)](https://arxiv.org/html/2507.10095v2)
- Vật nhỏ: [DetailCLIP (arXiv 2208.14649)](https://arxiv.org/pdf/2208.14649) · [SORCE (arXiv 2505.24441)](https://www.arxiv.org/pdf/2505.24441) · [Find your Needle (arXiv 2503.07038)](https://arxiv.org/pdf/2503.07038v2) · [MRD (arXiv 2512.02906)](https://arxiv.org/abs/2512.02906v2) · [RAP (arXiv 2503.01222)](https://arxiv.org/html/2503.01222v2) · [YOLOE (arXiv 2503.07465)](https://arxiv.org/pdf/2503.07465)
- Đếm / phủ định: [NegBench, CVPR'25](https://openaccess.thecvf.com/content/CVPR2025/html/Alhamoud_Vision-Language_Models_Do_Not_Understand_Negation_CVPR_2025_paper.html) · [HoloCount (arXiv 2607.06420)](https://arxiv.org/pdf/2607.06420) · [Can VLMs Count? (arXiv 2511.17722)](https://arxiv.org/html/2511.17722v2) · [Tracklet re-ID (arXiv 2406.14261)](https://arxiv.org/pdf/2406.14261)
- Viết lại câu: [GRAPE (arXiv 2509.23370)](https://arxiv.org/pdf/2509.23370) · [TIGeR (arXiv 2406.05814)](https://arxiv.org/pdf/2406.05814) · [VisRet (arXiv 2505.20291)](https://arxiv.org/abs/2505.20291)
- Rerank: [jina-reranker-m0](https://huggingface.co/jinaai/jina-reranker-m0) · [Rank-Nexus (arXiv 2601.20623)](https://arxiv.org/abs/2601.20623) · [MM-R5 (arXiv 2506.12364)](https://arxiv.org/pdf/2506.12364)
- Gộp điểm: [Mixpeek: ghép 2 model embedding](https://mixpeek.com/guides/does-combining-two-embedding-models-improve-image-search) · [Pix2Evidence (arXiv 2610.41335)](https://arxiv.org/pdf/2610.41335)
- AIC Việt Nam: [Vortex (arXiv 2606.19682)](https://arxiv.org/html/2606.19682) · [U-CESE (arXiv 2605.23274)](https://arxiv.org/pdf/2605.23274) · [Multi-event temporal search (arXiv 2512.12929)](https://arxiv.org/pdf/2512.12929v1)
- DRES: [MMM'21](https://dbis.dmi.unibas.ch/publications/2021/MMM2021-DRES) · [TOMM'24 (arXiv 2410.06654)](https://arxiv.org/pdf/2410.06654)
