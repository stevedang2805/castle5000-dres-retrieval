# Đối chiếu hệ thống với bài giảng môn học + đề xuất "bộ điều phối" (router)

> Tạo 03/12/2026. Nguồn: 11 file trong `E:\HK5\IR\doan\slide` (Buổi 1-1, 1-2, 2-1, 3, 4, 5, 6, 7, Tuần 8, Tuần 9, `Reranking_method.pdf`).
> 3 file (Buổi 6, Buổi 7, Tuần 8) có lớp chữ bị lỗi mã font. Tôi giải mã bằng cách tra glyph id qua font Times New Roman của Windows, nên đã đọc được gần hết
> (vài ô code/prompt trong Tuần 8 vẫn lỗi, không ảnh hưởng nội dung chính).
> "B5 tr.58" = Buổi 5, trang 58 của file PDF.

**Quy ước:** ✅ đã áp dụng trong hệ thống (có code, phần lớn có số đo) · 🟡 đã áp dụng một phần / chưa có số đo thật ·
➕ chưa làm nhưng áp dụng được · ❌ không hợp với bài toán (có lý do)

## 1. Tóm tắt

- Bảng mục 2 có 58 dòng. Gộp các dòng trùng ý (cách gộp ở cuối mục 2) còn **54 kỹ thuật** trong bài giảng có liên quan tới một hệ thống truy vấn (bỏ phần lịch sử, định nghĩa, ứng dụng ngoài lề).
  - **29 ✅** đã áp dụng.
  - **7 🟡** áp dụng một phần hoặc chưa đo.
  - **9 ➕** áp dụng được.
  - **9 ❌** không hợp.
  - Tính trên những kỹ thuật **hợp với bài toán** (45, bỏ ❌): đã dùng 36/45 (80%) nếu tính cả 🟡, hoặc 29/45 (64%) nếu chỉ tính ✅.
  - Con số phụ thuộc cách tách kỹ thuật (tách mịn hay gộp). Khi trình bày nên nói "khoảng 2/3 kỹ thuật phù hợp trong bài giảng đã được áp dụng" và kèm bảng.
  - Cập nhật 03/12 khuya: sau khi làm router mức 0 (mục 3.5), 2 dòng đổi từ ➕ sang 🟡: #12 (tên riêng — bản dịch EN đã đổi thành "a person" từ trước,
    mình bỏ sót lúc đếm lần đầu) và #56 (router 1 lượt — mới làm bằng luật, chưa có SLM).
- Bài giảng **xác nhận** nhiều quyết định và kết quả của mình. Nên nói rõ khi thuyết trình:
  - **Công thức điểm KIS** mình tự suy ra từ bảng điểm (`1000 − 500·t/T − 100·sai`) có **cùng dạng** với công thức VBS trong B6 tr.57
    (`100 − 50·t/T − 10·w`), chỉ khác hệ số ×10.
  - **PRF tự động làm tệ hơn** (mục 8.7 file tổng hợp) đúng như cảnh báo ở B3 tr.56: phản hồi chỉ có ích khi
    "truy vấn ban đầu phải đủ tốt để có tài liệu liên quan ở vị trí cao". Hệ thống lúc thi chỉ đúng top-1 ở 21% truy vấn.
  - **👍/👎** của mình là Rocchio (B3 tr.57, có cả phần âm) và giống hệt cách "image-to-image" của MemoriEase (B5 tr.59:
    `q′ = α·q + (1−α)·trung bình ảnh đã chọn`).
  - **Ô ảnh** là một dạng **late interaction / multi-vector** (B7 tr.14–22): mỗi ảnh có nhiều vector, điểm = vùng khớp nhất (MaxSim), cùng ý với ColPali (B7 tr.34).
  - **Các câu trượt** rơi đúng vào **hạn chế của CLIP** mà B5 tr.38 liệt kê: đếm ("10 người", "5 người"), không gian ("bên phải" — KIS12),
    phủ định ("1 mình" — KIS03), chữ trong ảnh. Bài giảng gợi ý xử lý bằng "bộ lọc hoặc rerank bằng mô hình mạnh hơn", đúng hướng mình đã làm (lọc/ưu tiên số người, kiểm chứng VLM).
  - **18 truy vấn không thấy trong top-300** là giới hạn kiểu "recall do bước đầu quyết định" (T8 tr.41, B5 tr.62). Xếp hạng lại không cứu được, nên phải cải thiện biểu diễn hoặc nhờ người chỉ hướng.
  - **Người duyệt bước cuối** (chỉ người bấm nộp, máy không tự nộp) đúng lời khuyên ở T9 tr.33: "luôn có người duyệt trước hành động không đảo ngược được".
- Slide B5 tr.64 có **repo hệ thống mẫu cho chính cuộc thi này** (`github.com/linh222/castle5000_contest`). Chưa xem. Nếu có thời gian, nên
  so sánh với nó trong báo cáo (thầy sẽ quen hệ thống đó).
- **Hướng mới rút ra từ bài giảng, đáng làm nhất:** bộ điều phối trích bộ lọc / hành động từ câu hỏi (B2 tr.42, B5 tr.58, T8 tr.19, T9 tr.29) — mục 3.

## 2. Bảng đối chiếu

### Buổi 1-2 · Giới thiệu IR
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 1 | Truy vấn đa phương tiện, đa ngôn ngữ (B1-2 tr.35–38) | ✅ | Tìm ảnh bằng câu tiếng Việt: SigLIP2 đa ngữ + DFN với câu đã dịch |
| 2 | Tìm kiếm hội thoại (B1-2 tr.44–45) | 🟡 | Chỉ có dạng đơn giản: "➕ Gợi ý MỚI" nối gợi ý vào câu cũ rồi tìm lại; không có LLM viết lại (xem #39) |
| 3 | Lifelog retrieval, MemoriEase (B1-2 tr.46–49) | ✅ | Nhiều ý lấy từ đây: gom sự kiện, lọc theo giờ, tìm theo người |

### Buổi 2 · Rút trích thông tin (IE)
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 4 | Tiền xử lý: tách câu (B2 tr.13) | ✅ | Tách câu dài rồi lấy trung bình vector (`query_mode: avg`) vì SigLIP2 chỉ đọc 64 token |
| 5 | Regex trích thông tin có định dạng (B2 tr.17) | ✅ | `src/timehint.py`: giờ ("buổi tối", "3h chiều"), số người, cụm "sau đó"; cụm nối của tìm chuỗi |
| 6 | Phát hiện đối tượng (B2 tr.22) | ✅ | YOLO11m: 12.653 người, 85.843 vật; đếm người; tab 👥 |
| 7 | Metadata làm bộ lọc, "lọc trước, xếp hạng sau" (B2 tr.35) | ✅ | Lọc/ưu tiên theo giờ, batch, số người |
| 8 | Đánh giá IE bằng nhãn vàng (B2 tr.50) | ✅ | 22 ảnh đếm người bằng mắt → chọn ngưỡng YOLO (16/22 → 20/22) |
| 9 | **LLM chuyển câu tự nhiên thành bộ lọc JSON** (B2 tr.42) | ➕ | Đang làm bằng regex (#5). Đề xuất chính ở mục 3 |
| 10 | Structured output JSON + kiểm schema, trả `null` khi thiếu (B2 tr.47) | ➕ | Đi kèm #9 |
| 11 | Giảm ảo giác: so khớp lại chuỗi trích với văn bản gốc (span checking) (B2 tr.49) | ➕ | Đi kèm #9: giờ / số người LLM trả về phải có trong câu |
| 12 | NER — nhận diện tên riêng (B2 tr.14) | 🟡 | Câu đề có tên người ("Thầy Linh", "Florian", "Stevan"). Model ảnh không biết họ là ai. Lúc thi bản dịch biến "Thầy Linh" thành "The priest"; sau thi `translate.GLOSSARY` đổi tên thành "a person" **ở bản dịch tiếng Anh**. Câu tiếng Việt đưa cho SigLIP2 vẫn còn tên (chưa bỏ, chưa đo). `router.plan().names` chỉ phát hiện |
| 13 | Caption ảnh bằng mô hình ngôn ngữ–thị giác (B2 tr.24, B5 tr.24) | ➕ | **Đã thử nhỏ 04/12 (Florence-2, kết quả âm — mục 11.12 file tổng hợp): mô tả chung chung, không gọi tên đồ vật nhỏ.** Trước đó: chưa làm. MemoriEase dùng Qwen3-VL 4B viết mô tả từng sự kiện (B5 tr.57). Cho phép tìm bằng văn bản (#25) nhưng tốn vài giờ GPU cho 5.000 ảnh |
| 14 | OCR, ASR (B2 tr.21, 29) | ❌ | Đã cân nhắc và bỏ: ảnh tĩnh không có tiếng; 4/16 câu nhắc chữ nhưng chữ quá nhỏ qua camera mắt cá, 3/4 câu đó đã làm được |

### Buổi 3 · Truy vấn văn bản
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 15 | Truy vấn xuyên ngữ (B3 tr.28) | ✅ | Dịch Việt→Anh (Google → opus-mt offline); SigLIP2 dùng cả câu Việt lẫn câu dịch |
| 16 | Mở rộng / chuẩn hoá truy vấn bằng từ điển (B3 tr.54) | ✅ | `GLOSSARY` trong `src/translate.py` (dứa → pineapple, thớt → cutting board…) + `repair_glossary` |
| 17 | Khai thác log truy vấn (B3 tr.55) | ✅ | Khác mục đích: `query_log.jsonl` dùng để phân tích lỗi lúc thi và chạy lại (replay), không dùng để gợi ý |
| 18 | Phản hồi liên quan có người (B3 tr.56, tr.58 "với ảnh") | ✅ | 👍/👎, "🧲 tìm ảnh giống". Mô phỏng: top-5 36% → 52%. ⚠️ Slide nói cần ~3 tài liệu được đánh dấu; mô phỏng của mình mới bấm 1 ảnh |
| 19 | Rocchio có phần âm (B3 tr.57) | ✅ | `feedback_scores(pos, neg)` — làm ở mức điểm thay vì cộng vector, cùng ý |
| 20 | Phản hồi giả (PRF, phương pháp cục bộ) (B3 tr.53) | ✅ | **Đã đo: tệ hơn trên cả 2 bộ → tắt**. Đúng cảnh báo của slide (top đầu chưa đủ sạch) |
| 21 | Hợp nhất kết quả, RRF (B3 tr.59–60) | ✅ | Gộp 2 model bằng z-score; RRF đã thử, thua (0.227 < 0.245) |
| 22 | BM25 / TF-IDF / chỉ mục đảo; stop word, stemming (B3 tr.3–48) | ❌ | Kho là ảnh, không có văn bản. Chỉ dùng được nếu làm caption (#13) |

### Buổi 4 · Tìm kiếm ngữ nghĩa
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 23 | Dense retrieval, mã hoá kho trước / truy vấn lúc tìm, cosine trên vector chuẩn hoá (B4 tr.37, 44) | ✅ | Lõi hệ thống: index ảnh mã hoá 1 lần trên Colab |
| 24 | Không gian chung đa ngữ – đa phương thức (B4 tr.39) | ✅ | SigLIP2 (đa ngữ) + DFN |
| 25 | Hybrid sparse + dense (B4 tr.55, B7 tr.41) | ➕ | Chỉ làm được khi có văn bản cho từng ảnh (caption #13) |
| 26 | ANN: HNSW / IVF / FAISS (B4 tr.49–53) | ❌ | 5.000 ảnh (+40.000 ô): vét cạn bằng numpy vài ms, ANN không cần |
| 27 | Mở rộng truy vấn bằng láng giềng embedding (B4 tr.38) | ❌ | Dành cho BM25 trên văn bản; không hợp tìm ảnh |

### Buổi 5 · Truy vấn đa phương tiện
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 28 | Ba kiểu truy vấn: metadata / query-by-example / cross-modal (B5 tr.7) | ✅ | Đủ cả 3: lọc giờ–batch–số người; tìm ảnh giống, người giống; câu → ảnh |
| 29 | Nhiều vật thể trong ảnh: phát hiện vùng rồi nhúng từng vùng (B5 tr.15) | ✅ | Nhúng từng người (toàn thân + đầu) và **ô ảnh** (8 ô/ảnh) — ô ảnh là cải tiến lớn nhất (R@30 0.36 → 0.51) |
| 30 | Keyframe / gom khung liền kề thành đoạn, kết quả là một đoạn (B5 tr.21, 26) | ✅ | Gom sự kiện (cách nhau ≤ 30 frame); "nhảy tới đầu/cuối đoạn còn khớp" |
| 31 | Tách shot bằng cosine giữa hai khung liên tiếp (B5 tr.20) | ➕ | Đang gom theo khoảng cách frame cố định (30). Gom theo độ giống nội dung có thể sát ranh giới sự kiện hơn — liên quan nhóm lỗi B (lệch frame) |
| 32 | Hợp nhất điểm nhiều kênh có trọng số (B5 tr.25) | ✅ | chữ + ô ảnh + người + giờ + số người, trọng số chọn bằng ablation |
| 33 | CLIP / OpenCLIP / SigLIP2, mô hình ngôn ngữ–thị giác (B5 tr.31–45) | ✅ | SigLIP2 SO400M, DFN ViT-H, Qwen2.5-VL-3B |
| 34 | Xử lý hạn chế của CLIP: đếm, không gian, phủ định, chữ (B5 tr.38) | 🟡 | Đếm: có (YOLO + ưu tiên số người). **Phủ định ("1 mình") và không gian ("bên phải") chưa xử lý**. Chữ: bỏ |
| 35 | MemoriEase: LLM tách bộ lọc ra khỏi câu, phần ngữ nghĩa đưa vào SigLIP2 (B5 tr.58) | ➕ | = đề xuất router ở mục 3. Slide còn nêu ví dụ thiếu bộ lọc thì tìm đúng cảnh nhưng sai ngày |
| 36 | Hỏi đáp: retriever → reranker → LLM đọc; "LLM chỉ đếm được những gì truy xuất lấy về" (B5 tr.62) | 🟡 | Tab QA: tìm cảnh → YOLO/VLM đếm. Chưa đo VLM thật. Bài học recall khớp với việc đếm người khác nhau của mình (máy đếm dư, phải gộp tay) |

### Buổi 6 · Đánh giá
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 37 | Xây test collection kiểu Cranfield: dữ liệu + truy vấn + nhãn (B6 tr.10, 26–28) | ✅ | `kis_all` (24), `kis_official` (16×6), `qa_all` (36), `count_gt` (22), `chain_set` (4) |
| 38 | R@k / Success@k, MRR, chọn độ đo theo hành vi người dùng (B6 tr.41–48, 54) | ✅ | KIS chỉ có 1 đáp án → R@k (= Success@k) và MRR là đúng độ đo (slide: "MRR khi chỉ cần một đáp án đúng") |
| 39 | Gợi ý lộ dần (LSC), đánh giá theo mốc gợi ý (B6 tr.35) | ✅ | Đo MRR riêng cho h1…h6 — nhờ vậy mới thấy ô ảnh làm **tệ hơn ở giây 0** |
| 40 | Công thức điểm KIS của VBS/DRES (B6 tr.57) | ✅ | Đã suy ra và kiểm khớp 275/275 lần đúng; cùng dạng với slide |
| 41 | Độ trễ p50/p95, RBP (B6 tr.52, 56) | ➕ | Mới báo ms trung bình. Thêm p95 và RBP vào báo cáo là rẻ (không cần chạy lại model) |
| 42 | EM/F1 cho câu trả lời (B6 tr.59) | ✅ | `qa_bench.py` chấm "đúng" (khớp đáp án chấp nhận) và "nộp được" (đúng nguyên văn) |
| 43 | Pooling, LLM-as-a-judge (B6 tr.29–31, 61; T8 tr.53–57) | ❌ | Có đáp án BTC và nhãn tự gán đầy đủ, không cần |

### Buổi 7 · Truy vấn nâng cao
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 44 | Late interaction / MaxSim, multi-vector (B7 tr.14–22, ColPali tr.34) | ✅ | Ô ảnh: điểm ảnh = ô khớp nhất. ➕ Có thể làm "đúng nghĩa" hơn: **mỗi câu con khớp ô tốt nhất của nó rồi cộng** (MaxSim theo câu). Đo được ngay trên máy vì `text_cache` đã có vector từng câu con |
| 45 | Score fusion chuẩn hoá + chọn α trên tập validation (B7 tr.44) | ✅ | Đúng cách làm của `bench/ablation.py`: chọn trên 24 câu tự gán, báo số trên đề thi |
| 46 | Retrieve-then-rerank, mô hình đắt đặt cuối (B7 tr.49–50, 63; T8 tr.41) | 🟡 | Kiểm chứng VLM top-10 (pointwise) đã có code, **đang chờ đo** (cell 7e) |
| 47 | Cross-encoder đa phương thức huấn luyện trên OpenLifelogQA (B7 tr.56–59) | ❌ | Cần dữ liệu và thời gian huấn luyện. Bản không cần huấn luyện = VLM chấm từng ảnh (#46) |
| 48 | Learned sparse (SPLADE), BGE-M3, ColBERT trên văn bản (B7 tr.24–45) | ❌ | Dành cho kho văn bản |

### Tuần 8 · LLM cho truy vấn
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 49 | Dịch + "ngôn ngữ tự nhiên → truy vấn có cấu trúc", gộp truy vấn gốc với bản dịch (T8 tr.19) | ✅/➕ | Dịch + gộp câu gốc: ✅. Truy vấn có cấu trúc bằng LLM: ➕ (= #9) |
| 50 | LLM viết lại / mở rộng truy vấn; Query2doc, HyDE; "luôn giữ truy vấn gốc khi gộp" (T8 tr.13–16, 20, 62) | ➕ | Viết lại thành **1 câu mô tả hình ngắn bằng tiếng Anh**. Với ảnh, đây chính là kiểu HyDE: viết "caption giả định" rồi mã hoá |
| 51 | Phân rã câu hỏi nhiều bước (T8 tr.17) | 🟡 | Tìm chuỗi "A rồi B" (ATLAS) tách theo luật; đã đo (11.4: 4 chuỗi tự gán có lợi; 11.8: 4 câu đề thi không rõ lợi), lúc thi dùng 0 lần |
| 52 | Viết lại theo lịch sử hội thoại (T8 tr.45–47) | ➕ | = gộp các gợi ý lộ dần thành 1 câu gọn (hiện chỉ nối chuỗi) |
| 53 | LLM rerank pointwise / pairwise / listwise (T8 tr.34–40) | 🟡 | Kiểm chứng VLM là pointwise (= #46) |
| 54 | Làm rõ truy vấn — hỏi lại người dùng (T8 tr.18) | ❌ | Không hỏi lại được người ra đề; gợi ý tự lộ thêm theo thời gian |

### Tuần 9 · RAG và Agent
| # | Kỹ thuật (slide) | TT | Trong hệ thống |
|---|---|---|---|
| 55 | Người duyệt trước hành động không đảo ngược (T9 tr.33) | ✅ | Chỉ máy tick "🔓 Tôi là người nộp bài" mới nộp được, kèm các lớp chặn nộp sai (mục 3.3 file tổng hợp) |
| 56 | Agent: LLM trả lệnh gọi tool dạng JSON, tầng điều phối chạy (T9 tr.18–20) | 🟡 | Dạng **đơn giản, 1 lượt, không vòng lặp** = router ở mục 3. Mức 0 (luật, `src/router.py`) đã làm và nối vào app dưới dạng gợi ý; mức 1 (SLM điền JSON) chưa làm |
| 57 | Lifelog: agent tách câu theo thời gian, địa điểm, người (T9 tr.29) | ➕ | = router (giờ, số người, quần áo, thứ tự sự kiện) |
| 58 | Agentic RAG lặp nhiều vòng (T9 tr.22–23) | ❌ cho KIS | Mỗi giây ở KIS mất ~1,67 điểm; T9 tr.33 cũng ghi "LLM mất vài giây; agent gọi nhiều tool còn chậm hơn". Có thể cân nhắc cho QA (8 phút) |

`Reranking_method.pdf` là bài tổng quan về reranker (từ heuristic, cross-encoder, T5 đến LLM, chưng cất tri thức). Nó trùng nội dung #46–#48 và #53, nên không tính thêm.

**Cách đếm ở mục 1.** Đếm thẳng 58 dòng:

| ✅ | 🟡 | ➕ | ❌ | ✅/➕ |
|---|---|---|---|---|
| 29 | 8 | 11 | 9 | 1 (#49) |

Sau đó bỏ 4 dòng trùng ý, còn **54**:
- #49 trùng #15 (✅) và #9 (➕).
- #53 trùng #46 (🟡).
- #35, #57 cùng ý "LLM trích bộ lọc" của #9 (➕).

Kết quả: ✅ 29 · 🟡 7 · ➕ 9 · ❌ 9. Dòng đánh dấu ✅ mà có kèm gợi ý ➕ (như #44) vẫn tính là ✅.

## 3. Bộ điều phối (router) — "agent nhưng đơn giản"

### 3.1 Ý tưởng
Một bước **trước khi tìm**, đọc câu hỏi (đã gộp các gợi ý) và trả về **một kế hoạch dạng JSON**. Không có vòng lặp, không tự nộp:
```json
{"en": "a man holding a pineapple showing it to another man",
 "hours": [], "people": null, "negation": false,
 "sequence": ["2 pineapples on the kitchen counter", "a man cutting a pineapple"],
 "position": "none", "small_object": true, "clothing": false, "names": ["Florian"]}
```
Hệ thống đổi kế hoạch thành **trọng số và hành động** cố định (luật do mình viết, kiểm được):

| Trường | Hành động | Câu nào cần (đề thi) |
|---|---|---|
| `hours` | ưu tiên giờ (đã có) | 15/16 ở gợi ý cuối |
| `people` (≥ 4) / `negation` ("1 mình") | ưu tiên số người; phủ định → gợi ý lọc 1 người | KIS02, KIS04; KIS03 |
| `sequence` | **chạy thêm tìm chuỗi** song song và hiện cả 2 kết quả | KIS01, KIS03, KIS05, KIS16 (lúc thi dùng 0 lần) |
| `position` = đầu / cuối | đánh dấu và **nhảy tới ảnh đầu/cuối của đoạn** (đã có `extent`) | KIS08 "ảnh cuối cùng", KIS13 "tấm hình cuối cùng", KIS15 "ảnh đầu tiên" — cả 3 câu chỉ nhận **đúng 1 ảnh**, mình trượt KIS13 (nộp lệch 76 frame) và KIS15 |
| `small_object` / câu ngắn | bật / tắt ô ảnh | ô ảnh tệ hơn ở giây 0 (MRR 0.254 → 0.170) và ở KIS11 (test card, 1 → 24) |
| `names` | bỏ tên riêng khỏi câu đưa vào CLIP | Lúc thi "Thầy Linh" → "The priest"; sau thi bản dịch EN đã đổi thành "a person" (glossary). Còn lại: câu tiếng Việt cho SigLIP2 — chưa làm, chưa đo |
| `en` | thêm câu viết lại vào cùng câu gốc (không thay thế) | 6 bản dịch hỏng lúc thi |

**Hai mức làm:**
- **Mức 0 — luật (regex):** vài mili giây, không cần GPU. **Đã làm 03/12** (`src/router.py`, mục 3.5): chuỗi "sau đó/trước đó", ảnh đầu/cuối, phủ định, tên riêng; giờ và số người dùng lại code cũ. Luật "câu ngắn thì tắt ô ảnh" **không làm** (mục 3.2).
- **Mức 1 — SLM điền JSON:** dùng lại Qwen2.5-VL-3B đã có (chỉ cho đọc chữ), mất ~vài giây. Kiểm schema, so lại với câu gốc (span check), lỗi thì lùi về mức 0.
  Chỉ đáng làm nếu **đo ra tốt hơn mức 0**.
- **Không làm vòng lặp agent cho KIS:** quá chậm. T9 tr.32 cũng liệt kê nhiều kiểu agent làm sai (sai tool, dừng sai lúc, tin output sai).

### 3.2 Đo nhanh tiền đề (03/12, trên máy, không GPU) — `python bench/router_probe.py`
Câu hỏi: nếu mỗi câu được chọn trọng số ô ảnh riêng thì lợi bao nhiêu? (MRR mức ảnh)

| | Bộ chỉnh (24 câu) | Đề thi (96 truy vấn) |
|---|---|---|
| A. Cấu hình chốt (ô 0.5 cho mọi câu) | 0.629 | 0.333 |
| B. **Trần trên**: mỗi câu tự chọn ô ảnh tốt nhất (phải biết đáp án mới làm được) | 0.684 (+0.055) | **0.386 (+0.053)** |
| C. Luật: câu < 8 từ thì tắt ô ảnh | 0.629 (không đổi) | 0.346 (+0.013) |

- Lợi tối đa từ riêng trọng số ô ảnh là **+0.05 MRR**, tương đương thêm một tính năng cỡ "ô ảnh" hay "đọc giờ". Lợi tập trung ở KIS11 (24 → 1), KIS10, KIS02.
- Luật đơn giản (C) chỉ được **+0.013**. Bộ chỉnh không có câu ngắn nên **không kiểm được** luật này ngoài đề thi, tức có nguy cơ "chỉnh theo đề".
- **Kết luận:** router mà **chỉ chỉnh trọng số** thì lợi nhỏ. Giá trị thật của nó nằm ở **hành động** mà lúc thi người không làm:
  tự chạy tìm chuỗi khi có "sau đó", tự nhảy tới ảnh đầu/cuối, tự đọc giờ. Phần này chưa đo được bằng ablation, cần đo bằng benchmark trên 3 câu
  "đầu/cuối" + 4 câu "sau đó" và bằng thi thử có bấm giờ.

### 3.3 Paper liên quan
- **Trọng số theo loại câu (cùng ý tưởng router, làm cho TRECVID):** Yan, Yang & Hauptmann, *Learning query-class dependent weights in automatic video retrieval*, ACM MM 2004.
  Chia câu thành 4 lớp (người có tên, vật có tên, vật chung, cảnh), mỗi lớp một bộ trọng số. Kết quả tốt hơn rõ so với trọng số chung.
  Có các bài nối tiếp: query-adaptive fusion (Kennedy, Natsev, Chang; Proc. IEEE 2008), dynamic fusion (Xie, Natsev, Tešić; ICME 2007).
- **Router nhỏ chọn chiến lược truy vấn:** Adaptive-RAG (Jeong et al., NAACL 2024). Một bộ phân loại nhỏ (T5) đoán độ khó của câu rồi chọn
  không tìm / tìm 1 bước / tìm nhiều bước.
- **LLM trích bộ lọc trong lifelog:** MemoriEase 4.0 (LSC'26, có trong B5 tr.57–62); LifeInsight 2.0, MemoriEase 2.0, MyEachtraX (LSC'24);
  bài tổng quan LSC 2022–24 (arXiv 2506.06743).
- **LLM hỗ trợ KIS:** Ma & Ngo (MMM 2024); Quan et al. (CVPRW 2025); PlugIR (ACL 2024, gộp hội thoại thành 1 câu).
- **Agent đầy đủ, để so sánh:** *Can Agents Win the Video Browser Showdown?* (arXiv 2609.07311, Qwen3 27B trên 1 GPU, 81 task VBS) — quá lớn cho T4.

### 3.4 Kế hoạch và tiến độ
1. ✅ **Mức 0 (03/12 khuya):** luật chuỗi / đầu-cuối / phủ định / tên riêng + unit test + đo (mục 3.5). Luật bật-tắt ô ảnh theo độ dài câu **không làm** (+0.013, không kiểm được ngoài đề thi).
2. ✅ Kế hoạch hiện thành **dòng gợi ý ở trạng thái tìm kiếm** + nút "🔗 Tìm chuỗi theo gợi ý"; người vẫn quyết định, không tự nộp, không đổi điểm tìm thường.
3. ✅ **Đã đo chuỗi trên Colab** (03/12 đêm): không chứng minh được có lợi — mục 3.5 phần D, 11.8 file tổng hợp.
4. ⏳ **Mức 1 (SLM) chỉ khi mức 0 có ích** và còn thời gian: chạy Qwen trên Colab 1 lần cho 120 câu → lưu text_cache → so mức 0 với mức 1 trên máy.
5. Ghi số mới (kể cả không lợi) vào `docs/TONG_HOP_CHO_TEAM.md`.

### 3.5 Kết quả router mức 0 (03/12 khuya)
**Đã làm:** `src/router.py` (`plan(text)` → chuỗi sự kiện + cụm nối, ảnh đầu/cuối, phủ định, tên riêng, giờ, số người), `tests/test_router.py` (10 test, tổng 106 test pass),
nối vào `app.py` (gợi ý ở dòng trạng thái, nút 🔗, ghi `router` vào `query_log.jsonl`), `bench/router_eval.py` (đo), `translate.PERSON_NAMES` (dùng chung danh sách tên).
Không có model, không GPU; **không tự nộp, không đổi điểm của tìm thường**.

**A) Phát hiện** (nhãn tay đọc từng câu trước, so với router; 16 câu đề thi, mốc gợi ý cuối):

| Cụm | Nhãn tay | Router đúng | Báo thừa | Hiện ra từ mốc gợi ý |
|---|---|---|---|---|
| Chuỗi "sau đó / trước đó" | KIS01, 03, 05, 16 | 4/4 | 0 | KIS05 h3 · KIS16 h4 · KIS01, KIS03 h5 |
| Ảnh đầu/cuối | KIS08 (cuối), KIS13 (cuối), KIS15 (đầu) | 3/3 (đúng chiều) | 0 | KIS13, KIS15 h4 · KIS08 h6 |
| Phủ định "1 mình / không có ai" | KIS03 | 1/1 | 0 | KIS03 h2 |

- ⚠️ Nhãn tay và luật cùng được viết sau khi đã đọc 16 câu này → đây là **kiểm luật**, không phải ước lượng độ tổng quát. Trên bộ chỉnh 24 câu (tự viết, không có cụm này): router không báo gì (không báo thừa, nhưng cũng không kiểm được gì).
- Có chủ ý hẹp: "khi không có gì để chiếu" (KIS11) và "cuối xuống" (gõ sai "cúi xuống", KIS14) **không** bị bắt. Ưu tiên không báo thừa hơn là bắt đủ.
- Điểm yếu đã biết: câu tả "đáp án" nằm cuối đoạn (vd KIS16 "Tìm ảnh quả dứa đang được đưa lên…") bị gán vào sự kiện cuối chứ không phải sự kiện 1. Mức 1 (SLM) mới sửa được.

**B) Hành động "ảnh đầu/cuối"** (`bench/router_eval.py`, chỉ 3 câu): giả lập người chọn ảnh đại diện của sự kiện đầu bảng có chứa đáp án, rồi bấm "↤ Đầu / Cuối đoạn khớp ↦" như `jump_extent` của app.

| Độ rộng đoạn khớp | 0.5 | **1.0 (mặc định app)** | 1.5 | 2.0 |
|---|---|---|---|---|
| Ảnh đáp án đúng, trước khi nhảy | 3/7 | 3/7 | 3/7 | 3/7 |
| Sau khi nhảy | 5/7 | **6/7** | 3/7 | 3/7 |

- 7 = các mốc gợi ý (h4–h6) của KIS08, KIS13, KIS15 có cụm đó. **Không độc lập** (cùng 3 câu) → đọc là "nút này có ích trên 3 câu", không phải ước lượng cho câu mới.
- Độ rộng 1.0 là mặc định đã có từ trước (không chỉnh trên số này). Độ rộng ≥ 1.5 tệ hơn: đoạn khớp lan quá xa (KIS15 lệch −31…−80 frame).
- KIS08 vẫn lệch +28 frame ở mọi độ rộng: đoạn "thầy rửa chén" kéo dài hơn ảnh cuối mà đề muốn.
- "Trước khi nhảy" chỉ là ảnh đại diện của sự kiện; người thật còn có thanh tua nên đây không phải mức người thi đạt được. Lợi thật của nút là **nhanh hơn** (1 cú bấm thay vì tua), đáp án vẫn do người xác nhận.

**C) Phủ định** (KIS03 "1 mình mà không có ai"): máy đếm **1 người ở 31/32** ảnh đáp án, 2 người ở 1 ảnh → ô "👤 Số người = 1-2" giữ cả 32 ảnh đáp án. Hạng ảnh đáp án đầu tiên khi lọc:
h2 38→37 · h3 201→160 · h4 148→134 · h5 >300→>300 · h6 95→77. **Cải thiện nhỏ, không đổi kết luận từng câu.** (Số đếm của máy theo ngưỡng cũ — mục 14.11 file tổng hợp.)

**D) Chuỗi — ĐÃ đo (cell 7f, 03/12 đêm; `bench/router_chain_eval.py`, kết quả `bench/colab_20261203_v2/router_chain_v2.csv`).** Router nhận 11/96 truy vấn là chuỗi (4 câu KIS01/03/05/16).
Mức sự kiện: nguyên câu R@1 0.45 / R@5 0.64 / MRR 0.518 · ATLAS R@1 0.55 / R@5 0.55 / MRR 0.553 (nhờ 1 câu KIS05 h4: 5 → 1; **tệ đi ở KIS03**: hạng 4–7 → không dựng được chuỗi vì sự kiện 2 yếu).
Mức ảnh: cả hai R@1 0.27 (chỉ KIS16). **Không chứng minh được chuỗi tự tách có lợi** (4 câu); giữ nút như gợi ý chạy thêm. Chi tiết: mục 11.8 file tổng hợp.

**Chưa kiểm chứng:** giao diện Gradio **chưa được bấm thật** sau khi thêm gợi ý/nút (mới `py_compile` + unit test các hàm). Cần thử ở mục 11.7 file tổng hợp (cell 6 trên Colab).

### Nguồn (web)
[Yan et al. ACM MM 2004](https://www.ee.columbia.edu/~sfchang/course/spr/handout/query-class-weights-learning-acmmm04.pdf) ·
[Kennedy et al. Proc. IEEE 2008](https://www.ee.columbia.edu/~lyndon/pubs/pieee2008-queryadaptive.pdf) ·
[Xie et al. ICME 2007](https://users.cecs.anu.edu.au/~xlx/papers/icme07-fusion.pdf) ·
[Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389) ·
[Tổng quan LSC 2022–24](https://arxiv.org/abs/2506.06743v2) ·
[MemoriEase/LifeInsight (DCU)](https://doras.dcu.ie/30727/1/3643489.3661128%20%281%29.pdf) ·
[Ma & Ngo MMM 2024](https://zhixinma.github.io/papers/24-MMM.pdf) ·
[Quan et al. CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/IViSE/html/Quan_Toward_Automation_in_Text-based_Video_Retrieval_with_LLM_Assistance_CVPRW_2025_paper.html) ·
[PlugIR](https://aclanthology.org/2024.acl-long.46/) ·
[Can Agents Win the VBS?](https://arxiv.org/pdf/2609.07311)
