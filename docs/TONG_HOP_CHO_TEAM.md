# Tổng hợp toàn bộ công việc, thí nghiệm và kết quả — dành cho team soạn thuyết trình / báo cáo

> **Team RongChoiw** · Môn Rút trích & Truy vấn thông tin (IR) · Cuộc thi Castle5000 trên DRES 2.0.5
> Tạo ngày 03/12/2026. **File này được cập nhật liên tục** — các kết quả còn đang chạy nằm ở **mục 11** (ghi rõ ⏳) và
> sẽ được bổ sung khi có số; nhật ký thay đổi ở **mục 15**.
>
> **Nguyên tắc của file:** ghi hết, kể cả kết quả tệ và chỗ chưa chắc chắn. Mỗi con số đều có nguồn (file/lệnh) để kiểm lại.
> Đừng trích số nào ở đây lên slide mà chưa đọc **mục 14 (những chỗ cần cẩn thận khi trích số)**.

**Quy ước trạng thái:**
✅ đã đo thật, kết quả tốt · ❌ đã đo thật, kết quả tệ / không dùng · 🟡 đã cài đặt nhưng **chưa có số đo thật** · ⏳ đang chạy / chờ kết quả · ⚠️ lưu ý

## Mục lục

0. [Đọc nhanh trong 2 phút (cheat sheet)](#0-đọc-nhanh-trong-2-phút-cheat-sheet)
1. [Bối cảnh: cuộc thi, luật, tiêu chí chấm điểm môn học](#1-bối-cảnh-cuộc-thi-luật-tiêu-chí-chấm-điểm-môn-học)
2. [Dòng thời gian công việc](#2-dòng-thời-gian-công-việc)
3. [Hệ thống: kiến trúc và từng thành phần](#3-hệ-thống-kiến-trúc-và-từng-thành-phần)
4. [Kết quả buổi thi chính thức (01/12): 16 đội, từng câu](#4-kết-quả-buổi-thi-chính-thức-0112-16-đội-từng-câu)
5. [Vì sao từng câu không làm được](#5-vì-sao-từng-câu-không-làm-được)
6. [Điểm bị mất và "nếu như…"](#6-điểm-bị-mất-và-nếu-như)
7. [Những gì đã nâng cấp sau buổi thi](#7-những-gì-đã-nâng-cấp-sau-buổi-thi)
8. [Mọi kết quả đo (benchmark), kể cả kết quả tệ](#8-mọi-kết-quả-đo-benchmark-kể-cả-kết-quả-tệ)
9. [Đã cài đặt nhưng CHƯA có số đo thật](#9-đã-cài-đặt-nhưng-chưa-có-số-đo-thật)
10. [Hướng phát triển (đề xuất, có bằng chứng)](#10-hướng-phát-triển-đề-xuất-có-bằng-chứng)
11. [⏳ Đang chạy / chờ kết quả — nơi bổ sung số mới](#11--đang-chạy--chờ-kết-quả--nơi-bổ-sung-số-mới)
12. [Việc còn lại để nộp bài](#12-việc-còn-lại-để-nộp-bài)
13. [Bản đồ file và lệnh tái lập](#13-bản-đồ-file-và-lệnh-tái-lập)
14. [⚠️ Những chỗ cần cẩn thận khi trích số](#14-️-những-chỗ-cần-cẩn-thận-khi-trích-số)
15. [Nhật ký cập nhật file này](#15-nhật-ký-cập-nhật-file-này)

---

## 0. Đọc nhanh trong 2 phút (cheat sheet)

**Kết quả thi:** RongChoiw **hạng 13/16**, điểm trung bình **445.0** (đầu bảng SangeRen 784.4; cuối bảng DoubleH 432.2).
KIS đúng **7/16**, QA đúng **6/6**, nộp sai **34 lần**. Theo thang điểm môn học: top 12–15 → **0.5đ** phần thi.

**Vì sao hạng thấp:** thứ hạng gần như do **số câu KIS làm được** quyết định (tương quan hạng Spearman giữa điểm TB và số KIS đúng
= **0.90**); QA đội nào cũng gần 6/6 nên không tạo khác biệt. Mình làm được ít KIS nhất nhóm (7/16, cùng Pandora).
Khi làm được thì không chậm (trung vị 117 s, nhanh hơn 9 đội).

**Nguyên nhân trượt 9 câu KIS** (phân tích log lúc thi, mục 5): nhóm A — máy đã đưa ảnh đúng lên top-5 nhưng người không
nộp / nộp nhầm: **3 câu** (KIS02, KIS05, KIS10) · nhóm B — đúng sự kiện nhưng hạng thấp / lệch frame: **4 câu** (KIS03, KIS13,
KIS15, KIS16) · nhóm C — máy không đưa ảnh đúng vào top-30: **2 câu** (KIS01, KIS04).
Ngoài ra: **0 lần** dùng lọc giờ, **0 lần** dùng tìm chuỗi "sau đó", **18 lần** bấm nộp bị app chặn, **6 bản dịch hỏng**.

**Sau thi đã làm gì (đo trên đúng 16 câu × 6 mốc gợi ý của đề thi thật = 96 truy vấn, mức ảnh):**

| Chỉ số | Hệ thống lúc thi | Sau nâng cấp (cấu hình chốt) |
|---|---|---|
| MRR (ảnh) | 0.245 | **0.333** (+36%) |
| R@1 | 0.21 | 0.29 |
| R@10 | 0.32 | 0.41 |
| R@30 (ảnh đúng vào top-30) | 0.36 | **0.53** |
| Số câu KIS có ảnh đúng ở top-5 tại ≥ 1 mốc gợi ý | 6/16 | **8/16** (thêm KIS10, KIS16) |

Cấu hình chốt = ô ảnh ×0.5 + đọc giờ từ câu +2.0 + ưu tiên số người +1.0 (+ người khớp mô tả ×0.25 lúc chốt ban đầu; **đã tắt `person_weight: 0` ngày 03/12 đêm**, xem 11.6)
(chọn trên bộ 24 câu tự gán, **rồi mới** báo số trên đề thi thật — không chỉnh thẳng trên đề thi).

**Kết quả âm (đã đo, tệ hơn, đã tắt):** PRF tự động (kéo điểm về top đầu bảng), làm mượt điểm theo thời gian, RRF thay z-score,
chấm từng câu con rồi gộp, chỉ dùng 1 model, "chỉ câu tiếng Việt" (không nhất quán giữa 2 bộ test). Chi tiết mục 8.7.

**Chưa có số đo thật (mục 9):** kiểm chứng bằng VLM, tìm chuỗi ATLAS bằng model thật, QA bằng VLM thật, đếm người bản mới (det_v2),
dịch bản vá lỗi, 👍/👎 trên người dùng thật (mới mô phỏng), thi lại có bấm giờ. **Lượt Colab gộp (cell 7e) đã chuẩn bị, chờ chạy — mục 11.**

---

## 1. Bối cảnh: cuộc thi, luật, tiêu chí chấm điểm môn học

### 1.1 Cuộc thi
- Server **DRES 2.0.5** (`https://dres.2hbread.com`), bộ dữ liệu **Castle5000**: **5.000 ảnh** từ 1 camera cố định nhìn xuống căn bếp
  (Batch1 1.853 ảnh · Batch2 1.767 · Batch3 1.380), **13 giờ** trong ngày (08 → 20, tất cả "day1"). Tên file `HH_frame.jpg`
  (HH = giờ, frame ≈ giây trong giờ). Khoảng cách frame trung vị ~7 s, p90 ~21 s. Giờ 11 và 16 nằm ở 2 batch (không trùng tên).
  Màn hình test card "CASTLE 2024 Dataset" xuất hiện ở **3 giờ** (08, 13, 20).
- 2 loại task: **KIS** (Known-Item Search: tìm đúng 1 ảnh/sự kiện được mô tả, **5 phút**/task) và **QA** (trả lời câu hỏi bằng ≤ 5 từ,
  **8 phút**/task). Lúc thi chính thức: **16 KIS + 6 QA, 16 đội**.
- **Gợi ý hiện dần (KIS):** mô tả không hiện 1 lần mà lộ dần ở giây **0 / 50 / 100 / 150 / 200 / 250** (6 mức h1…h6); câu đầy đủ chỉ có ở
  giây 250. Số người thường có ngay từ gợi ý đầu (8/16 câu ở h1), **giờ trong ngày hầu như chỉ xuất hiện ở gợi ý cuối** (đếm bằng `parse_hours`:
  0/16 câu ở h1–h3, 1/16 ở h4, 2/16 ở h5, **15/16 ở h6**). Cụm "sau đó / trước đó" ở 4/16 câu (KIS01, 03, 05, 16); phủ định ở 2/16 câu
  (KIS03 "nấu ăn 1 mình mà không có ai nấu cùng", KIS11 "khi không có gì để chiếu").
- Định dạng nộp: KIS `{"mediaItemName": "day1_Kitchen_<stem>", "mediaItemCollectionName": "castle5000"}` (vd `10_1528.jpg` →
  `day1_Kitchen_10_1528`), **nộp frame nào BTC liệt kê cho sự kiện cũng đúng, frame khác thì sai**; QA `{"text": "3"}` (ngắn, theo ngôn
  ngữ câu hỏi; `3` và `3 người` là 2 bài nộp khác nhau; trọng tài chấm theo nghĩa nên `3`/`ba`/`three` coi như cùng 1 đáp án).
- **Công thức điểm** (suy ra từ bảng điểm 16 đội, khớp **275/275** lần đúng, sai lệch < 1 điểm):

  `điểm = max(0, 1000 − 500·t/T − 100·(số lần nộp SAI trước khi đúng))`, với **T = 300 s (KIS), 480 s (QA)**.
  Câu không bao giờ đúng = **0 điểm** (không bị âm dù nộp sai bao nhiêu lần). Nộp sai **sau** khi đã đúng không bị trừ.
  Mỗi lần sai = chậm thêm 60 s ở KIS (96 s ở QA).

### 1.2 Tiêu chí chấm điểm môn học (slide "Buổi 10 — Cuộc thi")
4 hạng mục, mỗi hạng mục **2.5đ**:

| Hạng mục | Thang điểm |
|---|---|
| **Phần thi** | Top 1–3: 2.5đ · Top 4–6: 2đ · Top 7–9: 1.5đ · Top 9–11: 1đ · **Top 12–15: 0.5đ** · đội cuối: 0đ. (RongChoiw hạng 13 → 0.5đ) |
| **Hệ thống** | Nộp source code + README cài đặt & tóm tắt công nghệ. Backend (công nghệ tìm kiếm, tải/host ảnh…) 1đ · Frontend (UI/UX, chức năng) 1đ · Công nghệ nâng cao / tính mới / đột phá 0.5đ |
| **Thuyết trình** | Nộp slide. Nội dung slide 1đ · Thuyết trình 1đ · Tính mới, độc đáo 0.5đ |
| **Báo cáo** | 10–20 trang gồm: giới thiệu, hệ thống, kết quả thi, phân tích, kết luận, hướng phát triển. Nội dung đầy đủ 1đ · Phân tích kết quả tốt 1đ · Trình bày tốt/có tính mới 0.5đ |

Quy định thi: kết quả của BTC là cuối cùng; không gây mất trật tự; không copy kết quả đội khác.
**Phần thầy yêu cầu nhấn mạnh trong báo cáo/thuyết trình** (ghi nhận từ `docs/nghien_cuu_toi_uu.md`): (1) **so sánh với các đội khác**,
(2) **vì sao câu X không làm được**, (3) **hệ thống còn thiếu chức năng gì** (phần *đề xuất* — không bắt buộc cài hết).
→ Mục 4, 5, 10 của file này trả lời đúng 3 ý đó.

---

## 2. Dòng thời gian công việc

| Ngày | Việc |
|---|---|
| 21/11 | Commit đầu tiên (`git log`): hệ thống end-to-end trên Colab với DRES thật — index ảnh (SigLIP2 + DFN), app Gradio, client DRES, lớp bảo vệ nộp bài, tab Người (YOLO + embedding từng người), trợ lý VLM. |
| 21–23/11 | Các đợt cải tiến đầu (kiểm chứng top-N bằng VLM, đếm vật thể, gom sự kiện — chỉ test với model nhỏ + DRES giả lập) và **tài liệu bàn giao** (file `Bàn giao — Hệ thống truy vấn Castle5000 DRES.docx`, sửa lần cuối 23/11). Ngày từng việc không còn trong git (chưa có commit riêng) — nếu cần ngày chính xác, hỏi người làm. Evaluation luyện tập trên DRES: `test`, `test2`, `TestQA`. |
| 26/11 | Có tài liệu luật chính thức `DRES_HuongDan_Castle5000_QA.pdf`. |
| 29/11 | Giải nén dữ liệu Batch1–3. Tự gán nhãn **24 câu KIS** (`bench/kis_all.jsonl`, xem ảnh thật, không dựa kết quả hệ thống) + QA; thêm `benchmark.py --snapshot/--compare/--vlm-rerank/--chain`, nhật ký `query_log.jsonl`, `person_weight`, `bench/chain_set.jsonl` (4 chuỗi), `bench/analyze_log.py`. |
| 30/11 | Teammate gộp **PR #1**: tab QA 1 nút "✨ Trả lời" (`src/qa.py`), benchmark QA 25→36 câu, `docs/BAO_CAO.md`. Nhánh `measure-chain-merge`: tìm chuỗi ATLAS có UI, chặn QA trùng nghĩa, đổi ngưỡng đếm người theo 22 ảnh đếm tay (16/22 → 20/22), 🕒 duyệt theo giờ. |
| **01/12** | **Buổi thi chính thức**: RongChoiw hạng 13/16. |
| 03/12 | Xuất kết quả DRES; phân tích log thi; suy ra công thức điểm; nghiên cứu tối ưu theo module (`docs/nghien_cuu_toi_uu.md`); nâng cấp UI (tua frame, đọc giờ, lọc số người, bảng thuật ngữ dịch, chặn QA chờ chấm…); **chỉ mục ô ảnh** (Colab cell 4c); harness chạy lại log thi; **lần benchmark đầu tiên với model thật** (Colab cell 7d); `bench/ablation.py` chọn cấu hình → bật vào `config.yaml`; `feedback_scores` 👍/👎 + "➕ Gợi ý mới" + "⭐ Ổn định" + phím tắt; vá lỗi dịch (`repair_glossary`) + `translate_offline_model`; chuẩn bị cell 7e. Số test tự động hiện tại: **96 pass**. |

Nhánh làm việc: `measure-chain-merge` — **phần sau thi (mục 7) chưa commit, chưa có PR** (xem mục 12).

---

## 3. Hệ thống: kiến trúc và từng thành phần

```
          Colab (GPU T4)                                   Máy cá nhân / Colab
 data/Batch*/*.jpg ──► build_index.py  ──► index/emb/<model>/part_*.npy  ──┐
                  ├──► build_people.py ──► index/people/ (người + vật)     ├─► app.py (Gradio) ──► DRES API v2
                  └──► build_tiles.py  ──► index/tiles/<model>/ (8 ô/ảnh) ──┘      │
                                                                                    └─► query_log.jsonl, submissions.jsonl
```

### 3.1 Tìm ảnh (KIS) — `src/search.py`
- **2 model ảnh–chữ gộp bằng z-score:** SigLIP2 ViT-SO400M-16-384 (đa ngôn ngữ, nhận thẳng câu tiếng Việt) + DFN ViT-H-14-378 (CLIP tiếng Anh,
  dùng câu đã dịch). Điểm mỗi model chuẩn hoá z-score rồi cộng có trọng số (`search.fusion: zsum`; có RRF để so sánh).
- **Câu dài:** tách câu, mã hoá từng câu + cả câu rồi lấy trung bình (`query_mode: avg`) vì SigLIP2 chỉ đọc 64 token / CLIP 77 token
  (6/16 câu đầy đủ của đề thi vượt giới hạn).
- **Dịch Việt → Anh** (`src/translate.py`): Google (timeout 4 s) → model offline `opus-mt-vi-en`; bảng thuật ngữ (GLOSSARY) đổi sẵn các từ hay bị
  dịch sai (dứa/thơm, thớt, chảo, máy nướng bánh mì, ấm trà…); loại bản dịch hỏng (không đổi gì, lặp vô nghĩa, quá dài).
- **Gom sự kiện:** ảnh cùng giờ cách nhau ≤ 30 frame gộp thành 1 sự kiện, chỉ hiện ảnh điểm cao nhất (luật KIS: ảnh nào trong sự kiện cũng đúng).
- **Tìm chuỗi "A rồi B"** (`src/chain.py`): thuật toán ATLAS (quy hoạch động, phạt khoảng cách 2 phía) port từ hệ thống AIC26; cụm nối
  ("ngay sau đó", "một lúc sau"…) tự quy ra khoảng cách; đọc được đề đánh số E1/E2/…
- **Tìm ảnh giống, frame lân cận, 🕒 duyệt theo giờ** (đường lui khi tìm bằng chữ không ra).
- **Tab 👥 Người** (`src/people.py`, `build_people.py`): YOLO11m phát hiện người + 79 lớp vật; embedding toàn thân + vùng đầu từng người;
  tìm người theo mô tả, "người giống người này", thuộc tính tự gõ, gom nhóm đếm người khác nhau. Index hiện có: **12.653 người** trên 3.757/5.000 ảnh,
  85.843 vật thể (⚠️ theo ngưỡng CŨ — mục 9).
- **Ô ảnh** (`build_tiles.py`, mới sau thi): mỗi ảnh chia 8 ô (lưới 4×2, mỗi ô mã hoá riêng ở 448×448); điểm ảnh = ô khớp nhất → bắt được vật nhỏ
  (chai nước cam ~70 px trong ảnh gốc chỉ còn ~20×37 px khi model thu 1280×720 xuống 384×384, trong 1 ô còn ~60 px — `docs/figures/o_anh_chai_nuoc_cam.png`).

### 3.2 Trả lời câu hỏi (QA) — tab ❓ 1 nút "✨ Trả lời" (`src/qa.py`, `src/objects.py`, `src/vlm.py`)
Máy tự nhận loại câu và chọn cách làm: đếm trong 1 cảnh (tìm cảnh → YOLO đếm + VLM đếm), đông nhất / nhiều nhất (xếp toàn bộ ảnh theo số lượng),
đếm người khác nhau cả dữ liệu (gom người + VLM kiểm thuộc tính), "đang cầm gì" (khoanh người, cắt phóng to, hỏi VLM), giờ (đọc từ tên ảnh), còn lại hỏi VLM
(Qwen2.5-VL-3B-Instruct). Người luôn là người nộp cuối cùng.

### 3.3 Lớp bảo vệ nộp bài (`src/guard.py`, `src/qa_match.py`)
Chỉ máy tick "🔓 Tôi là người nộp bài" mới nộp được. Chặn: task không RUNNING, nộp nhầm loại, task đã CORRECT, nộp trùng (sổ `submissions.jsonl`
trên Drive, còn sau khi khởi động lại), bấm 2 lần, đáp án QA > 5 từ, nộp lại bài bị lỗi mạng, **đáp án QA cùng nghĩa** (`3`/`ba`/`3 người`/`three`),
gửi đáp án khác trong 90 s khi bài trước còn ⏳. Kiểm tra: 16/16 tình huống đúng trên DRES giả lập.

### 3.4 Công cụ đo đạc & phân tích
`benchmark.py` (R@K, MRR mức ảnh và mức sự kiện cho từng biến thể), `bench/ablation.py` (lưới 144 cấu hình, chỉnh/kiểm tách bạch),
`bench/replay_log.py` (chạy lại đúng các câu đội đã gõ lúc thi), `bench/dres_export.py` (xuất evaluation DRES → bảng đúng/sai, bộ benchmark thật,
phân tích log, ước lượng điểm mất), `bench/qa_bench.py`, `bench/count_bench.py`, `bench/explore.py` (EDA), `bench/people_proxy.py`,
`bench/rf_sim.py` (mô phỏng 👍). Workflow **không cần GPU**: mã hoá chữ 1 lần trên Colab → `text_cache.npz` → đo lại cả trăm cấu hình trên máy trong ~1 phút.

### 3.5 Việc nào đã có lúc thi, việc nào mới sau thi
- **Có lúc thi (01/12):** mục 3.1 trừ ô ảnh / đọc giờ / lọc số người / bảng thuật ngữ mở rộng; mục 3.2; mục 3.3 (trừ chặn QA đang chờ chấm 90 s); ô "SAU đó" (dùng 0 lần); duyệt theo giờ.
- **Mới sau thi:** toàn bộ mục 7.

---

## 4. Kết quả buổi thi chính thức (01/12): 16 đội, từng câu

Nguồn: `Thi Chinh Thuc.json` (xuất từ DRES), `scores-Thi Chinh Thuc (1).csv`; bảng sinh bởi `bench/dres_export.py` → `docs/ket_qua_thi.md`.

### 4.1 Bảng xếp hạng 16 đội
| Hạng | Đội | Điểm TB (22 task) | KIS đúng | QA đúng | Lần nộp sai | TG TB tới đáp án đúng (s) |
|---|---|---|---|---|---|---|
| 1 | SangeRen | 784.4 | 14 | 6 | 11 | 75 |
| 2 | ChickenGuy | 721.0 | 15 | 6 | 9 | 142 |
| 3 | ♈♈Aries♈♈ | 672.0 | 15 | 6 | 27 | 128 |
| 4 | ramdomly | 655.2 | 14 | 6 | 22 | 138 |
| 5 | DSReborn | 609.0 | 14 | 5 | 33 | 126 |
| 6 | Matcha Latte | 603.5 | 12 | 6 | 17 | 131 |
| 7 | UIT-CueTrace | 590.9 | 12 | 6 | 21 | 129 |
| 8 | UIA | 585.5 | 14 | 6 | 26 | 167 |
| 9 | N2T | 551.4 | 13 | 6 | 31 | 173 |
| 10 | DonanChum | 491.2 | 10 | 6 | 30 | 166 |
| 11 | FriedRice | 488.4 | 9 | 6 | 42 | 116 |
| 12 | MiguelMiguel | 461.4 | 8 | 6 | 35 | 138 |
| 13 | **RongChoiw** | 445.0 | 7 | 6 | 34 | 123 |
| 14 | Solo | 433.7 | 8 | 5 | 21 | 160 |
| 15 | Pandora | 433.0 | 7 | 6 | 19 | 152 |
| 16 | DoubleH | 432.2 | 9 | 6 | 53 | 161 |

(Điểm TB = trung bình 22 task, lấy từ file điểm của BTC. "KIS/QA đúng" và "nộp sai" đếm theo **verdict** CORRECT/WRONG trong file evaluation.
Cột cuối là **trung bình** số giây tới đáp án đúng (RongChoiw 123 s); ở các đoạn dưới, "trung vị" (RongChoiw **117 s**, SangeRen 68 s, ChickenGuy 140 s, DoubleH 151 s) lấy từ `docs/nghien_cuu_toi_uu.md` mục 4 — đừng lẫn hai loại.
⚠️ Số "KIS đúng" theo verdict có thể lệch 1–2 đội so với số đội có điểm > 0 ở mục 4.2 — xem mục 14.)

**Nhận xét cho phân tích:**
- Thứ hạng do **số câu KIS làm được** quyết định: Spearman(điểm TB, số KIS đúng) = **0.90**; với số lần nộp sai = −0.52; với tốc độ = −0.51.
- DoubleH làm được 9 KIS (nhiều hơn mình 2 câu) nhưng hạng 16 vì nộp sai nhiều nhất (**53 lần**) — nộp bừa tốn điểm.
- SangeRen hạng 1 chỉ nộp sai **11 lần** và nhanh (trung vị 68 s). ChickenGuy làm được nhiều KIS nhất (15) và chỉ sai 9 lần.
- RongChoiw: **thấp nhất về số KIS** (7/16, cùng Pandora), nhưng điểm mất vì nộp sai trước khi đúng (50/câu) thấp hơn 11/15 đội, và tốc độ khi làm được tốt (trung vị 117 s).
  Vấn đề chính là **không làm được câu**, không phải làm chậm.

### 4.2 Từng câu — mình so với các đội
| Câu | Tên task (BTC) | Đội đúng (verdict) | Đội điểm>0 | Điểm cao nhất | Nhanh nhất | Trung vị | RongChoiw | Điểm RongChoiw | Lần sai |
|---|---|---|---|---|---|---|---|---|---|
| KIS01 | Luca and Linh is cooking | 2/16 | 2/16 | 823 | SangeRen 106s | 142s | ❌ | 0 | 2 |
| KIS02 | Ảnh có 10 người | 10/16 | 9/16 | 939 | Matcha Latte 37s | 155s | — không nộp | 0 | 0 |
| KIS03 | Stevan mặc áo xanh đang nấu ăn 1 mình | 11/16 | 10/16 | 901 | ♈♈Aries♈♈ 59s | 93s | ❌ | 0 | 3 |
| QA01 | Đáp án: 3 | 15/16 | 15/16 | 927 | SangeRen 70s | 229s | ✅ 229s | 562 | 2 |
| KIS04 | 5 people | 5/16 | 5/16 | 598 | DSReborn 181s | 203s | ❌ | 0 | 1 |
| KIS05 | 2 man | 8/16 | 8/16 | 867 | ramdomly 80s | 217s | ❌ | 0 | 6 |
| QA02 | Đáp án: 2 | 16/16 | 16/16 | 989 | ♈♈Aries♈♈ 10s | 22s | ✅ 28s | 971 | 0 |
| KIS06 | luca đang sửa camera | 16/16 | 16/16 | 972 | FriedRice 17s | 28s | ✅ 23s | 962 | 0 |
| KIS07 | Tien and Klaus is opening the fridge | 14/16 | 13/16 | 903 | SangeRen 58s | 182s | ✅ 117s | 605 | 2 |
| KIS08 | bức ảnh cuối thầy Linh rửa chén | 11/16 | 11/16 | 866 | N2T 80s | 162s | ✅ 162s | 630 | 1 |
| QA03 | Đáp án: 4 | 16/16 | 16/16 | 981 | DoubleH 18s | 82s | ✅ 60s | 838 | 1 |
| KIS09 | 1 mã qr code | 16/16 | 16/16 | 949 | DSReborn 30s | 42s | ✅ 43s | 928 | 0 |
| KIS10 | Nước cam hộp hay nước cam chai nhựa | 13/16 | 13/16 | 923 | Pandora 46s | 90s | ❌ | 0 | 2 |
| QA04 | Đáp án: 4 | 16/16 | 16/16 | 973 | SangeRen 26s | 55s | ✅ 143s | 751 | 1 |
| KIS11 | ảnh kỹ thuật số | 15/16 | 15/16 | 905 | DoubleH 57s | 66s | ✅ 62s | 896 | 0 |
| KIS12 | 3 người trong hình, florian đứng bên phải onanong đang nấu | 11/16 | 9/16 | 814 | DSReborn 95s | 224s | ✅ 131s | 781 | 0 |
| KIS13 | 1 cái đĩa cheese màu cam | 10/16 | 10/16 | 881 | N2T 72s | 179s | ❌ | 0 | 4 |
| QA05 | Đáp án: 3 | 15/16 | 15/16 | 931 | SangeRen 66s | 327s | ✅ 377s | 208 | 4 |
| KIS14 | bjorn mang 1 cái khăn | 15/16 | 15/16 | 784 | N2T 130s | 165s | ✅ 166s | 724 | 0 |
| KIS15 | cái ấm trà vừa được lau chùi và bỏ sang bàn bên cạnh túi trà | 9/16 | 9/16 | 754 | ChickenGuy 148s | 167s | ❌ | 0 | 3 |
| KIS16 | florian cầm 1 trái dứa | 15/16 | 15/16 | 904 | SangeRen 58s | 100s | ❌ | 0 | 1 |
| QA06 | Đáp án: 8 | 16/16 | 15/16 | 969 | DonanChum 30s | 85s | ✅ 64s | 933 | 1 |

(Cột "Đội đúng (verdict)" từ `docs/ket_qua_thi.md`; "Đội điểm>0" và "Điểm cao nhất" từ file điểm BTC; "Lần sai" = số lần RongChoiw nộp sai ở câu đó.)

- **Câu "dễ" mà mình trượt** (≥ 10 đội làm được): KIS16 (15/16), KIS10 (13/16), KIS03 (11/16), KIS02 (10/16), KIS13 (10/16). → mục 5.
- **Câu khó với mọi đội:** KIS01 (2/16), KIS04 (5/16) — trượt 2 câu này không phải điểm yếu riêng của mình.
- **QA:** 6/6 đúng nhưng chậm/sai nhiều: QA05 nộp 4 lần sai trước khi đúng (còn 208 điểm), QA01 mất 2 lần sai (562 điểm).

### 4.3 Điểm của RongChoiw theo từng task
| Task | Điểm |
|---|---|
| KIS01 | 0 |
| KIS02 | 0 |
| KIS03 | 0 |
| KIS04 | 0 |
| KIS05 | 0 |
| KIS06 | 962 |
| KIS07 | 605 |
| KIS08 | 630 |
| KIS09 | 928 |
| KIS10 | 0 |
| KIS11 | 896 |
| KIS12 | 781 |
| KIS13 | 0 |
| KIS14 | 724 |
| KIS15 | 0 |
| KIS16 | 0 |
| QA01 | 562 |
| QA02 | 971 |
| QA03 | 838 |
| QA04 | 751 |
| QA05 | 208 |
| QA06 | 933 |

Tổng KIS = 5.526 · tổng QA = 4.263 · tổng 22 task = 9.789 → TB 445.0 (làm tròn từ các điểm nguyên ở bảng trên).

### 4.4 Các lần nộp của RongChoiw (34 lần sai — chia theo tác hại thật)
Phân loại 34 lần nộp sai (đối chiếu với công thức điểm):

| Loại | Số lần | Tác động |
|---|---|---|
| Sai **trước khi đúng**, ở câu cuối cùng làm được (KIS07 ×2, KIS08 ×1, QA01 ×2, QA03 ×1, QA04 ×1, QA05 ×4) | **11** | Mỗi lần −100 điểm → tổng −1.100 (≈ **50 điểm/task**) |
| Sai ở câu **không bao giờ đúng** (KIS01 ×2, KIS03 ×3, KIS04 ×1, KIS05 ×6, KIS10 ×2, KIS13 ×4, KIS15 ×3, KIS16 ×1) | **22** (KIS) | Không trừ điểm (câu = 0 dù sai bao nhiêu) nhưng tốn thời gian và nói lên việc đoán bừa |
| Sai **sau khi đã đúng** (QA06: nộp `12` ở giây 303 sau khi `8` đúng ở giây 64) | 1 | Không bị trừ |

Chi tiết từng lần nộp (giây, ảnh, kết quả, lệch bao nhiêu frame so với đáp án gần nhất): `docs/ket_qua_thi.md` mục "Các lần nộp của RongChoiw".
Đáp án QA: QA01=3, QA02=2, QA03=4, QA04=4, QA05=3, QA06=8.
Nhận xét: các ảnh KIS nộp sai hầu hết **sai giờ** hoặc **cùng giờ nhưng lệch hàng trăm–nghìn frame** (vd KIS15 nộp `15_0` khi đáp án là `15_1819`;
KIS01 nộp `20_2923` khi đáp án là `20_54/68/74`) — gần như đoán, chứ không phải "gần đúng".

### 4.5 Nội dung đề thi (16 câu KIS × gợi ý đầu và gợi ý cuối)
Đủ cả 6 gợi ý/câu nằm trong `bench/kis_official.jsonl` (và file Excel `Query cuộc thi cuối kì.xlsx`). Số ảnh BTC nhận cho mỗi câu cho biết độ "dễ trúng":
| Câu | Số ảnh BTC nhận | Gợi ý 1 (giây 0) | Gợi ý 6 (giây 250, câu đầy đủ) |
|---|---|---|---|
| KIS01 | 3 | 2 người đàn ông đang nói chuyện với nhau | 2 người đàn ông đang nói chuyện với nhau. Một người mặt áo xanh còn 1 người mặt áo xám. Còn có 1 cô gái ở bên ghế sofa. 2 người đàn ông đang quay mặt vào bếp. Sau đó anh áo xanh đi nói chuyện với cô gái áo trắng. Lúc đó là vào buổi tối |
| KIS02 | 9 | Có 10 người trong bức ảnh | Có 10 người trong bức ảnh, trong đó có 2 nữ. Có vẻ như đang dọn dẹp hay rửa chén bát. Thầy Linh cũng có mặt ở đó. Lúc đó là vào buổi chiều, sau khi ăn xong. 1 người đàn ông mặt áo xám đang dùng bếp. |
| KIS03 | 32 | 1 người đàn ông đang đứng nấu ăn | 1 người đàn ông đang đứng nấu ăn. Anh ấy nấu ăn 1 mình mà không có ai nấu cùng. Có 2 cái thớt trên bàn, cùng với 2 cái chảo. Sau đó thì có 1 người phụ nữ vào phụ giúp. Đó là vào bữa sáng |
| KIS04 | 1 | 5 người đang ở trong nhà bếp | 5 người đang ở trong nhà bếp. Gồm 1 nữ và 4 nam. Người phụ nữ đứng giữa 2 người đàn ông mặt áo xanh. Và 1 người đàn ông mặc áo sơ mi kẻ ô. Họ đang nấu món gì đó. Lúc đó là vào bữa sáng |
| KIS05 | 2 | 2 người đàn ông đứng đối diện nhau trong nhà bếp | 2 người đàn ông đứng đối diện nhau trong nhà bếp, trong đó có  1 người rửa chén. Trước đó, người đang ông mặt sơ mi sám cầm 1 ấm trà. Sau đó có thêm 1 người đàn ông tới đứng nói chuyện. 1 người đàn ông mặc áo thun xanh có chữ sau lưng. Lúc đó là vào buổi chiều |
| KIS06 | 1 | 1 người đàn ông đang sửa camera | 1 người đàn ông đang sửa camera. Góc quay cận mặt của người đó. 2 tay đang dang ra để sửa camera. Người đàn ông này mặt áo xám và có tóc xù. Lúc đó là vào buổi tối. |
| KIS07 | 2 | Cảnh báo Covid-19 | Cảnh báo Covid-19 trên tủ lạnh. 2 người đàn ông đang mở cửa tủ lạnh. Còn 1 người khác đang lau dọn ở phía sau. Một người đàn ông mở cửa tủ lạnh mặt áo sọc caro. Lúc đó là vào buổi sáng |
| KIS08 | 1 | Thầy Linh đang rửa chén | Thầy Linh đang rửa chén. Lúc đó khoảng 7 giờ tối. Một người phụ nữ đang dùng tay sửa camera. Và 1 người đàn ông mặt áo sơ mi trắng đứng sau thầy. Một người đàn ông nữa đang mở tủ bếp. Đó là bức ảnh cuối cùng trong sự kiện thầy rửa chén. |
| KIS09 | 1 | 1 cái máy tính | 1 người đàn ông nâng 1 cái máy tính có chứa mã QR code được zoom sát lên camera. Có 4 người trong bức ảnh và vào buổi sáng |
| KIS10 | 2 | Uống nước gì đây? | Uống nước gì đây? Nước cam hộp hay cam chai. Một người đàn ông đang cầm trên tay 1 chai nước cam và 1 hộp nước cam. Mỗi tay 1 loại và đang đọc thông tin trên chai nước. Một người đàn ông khác cũng đứng xem bên cạnh. Lúc đó là buổi sáng |
| KIS11 | 49 | 1 bức ảnh rất cổ điển. | 1 bức ảnh rất cổ điển. Thường được dùng làm phông nền trên TV hồi xưa khi không có gì để chiếu. Họa tiết 1 vài ô vuông với các dòng kẻ trắng. Có 1 hình tròn ở giữa. Với dòng chữ CASTLE 2024 Dataset. Có thể tìm thấy vào buổi sáng sớm hoặc tối muộn |
| KIS12 | 2 | 1 người phụ nữ mặc áo trắng đang nấu ăn | 1 người phụ nữ mặc áo trắng đang nấu ăn với 1 người đàn ông đứng bên phải cô ấy. Anh ấy cũng mặc áo trắng.  Anh ấy đang hỗ trợ nấu giúp cố ấy. Và thêm 1 người đàn ông khác đứng bên kia bàn bếp. Lúc đó là vào 7 giờ tối |
| KIS13 | 1 | Ai đã lấy đĩa cheese của tôi? | Ai đã lấy đĩa cheese của tôi? 1 đĩa cheese màu cam để trên bàn cạnh cái máy nướng bánh mì đang để 1 khay giấy bạc lên. Đó là tấm hình cuối cùng tôi thấy đĩa cheese ở đó. Hình như có 1 ai đang xếp ly vào tủ. Lúc đó là vào buổi chiều |
| KIS14 | 4 | 1 người đàn ông vắt 1 chiếc khăn lên vai | 1 người đàn ông vắt 1 chiếc khăn lên vai. Chiếc khăn có màu đỏ hồng, với họa tiết ô vuông. Người đàn ông này đang cuối xuống để vứt gì vào sọt rác. Có vẻ như cả nhóm người đang dọn dẹp sau bữa ăn trưa |
| KIS15 | 1 | 1 ấm trà màu đỏ và trắng | 1 ấm trà màu đỏ và trắng, để bên cạnh 1 gói trà hiệu Barry Tea. Nó vừa được lau chùi và để lên bàn trà (ảnh đầu tiên trên bàn trà). Nó được lau chùi bởi 1 người đàn ông mặc áo thun xanh. Lúc đó khoảng 3h chiều |
| KIS16 | 1 | Có 2 quả dứa trên bàn bếp | Có 2 quả dứa trên bàn bếp. Nhưng 1 người đàn ông cầm 1 quả lên và đưa cho người đàn ông còn lại xem. Sau đó anh ấy cắt quả dứa đó ra. Tìm ảnh quả dứa đang được đưa lên cho người kia xem |

---

## 5. Vì sao từng câu không làm được

Nguồn: đối chiếu `query_log.jsonl` + `submissions.jsonl` của app lúc thi với đáp án BTC (`bench/dres_export.py log` → `docs/phan_tich_log.md`).
"Hạng ảnh đúng" = vị trí ảnh BTC chấp nhận trong danh sách kết quả; "SK" = mức sự kiện (±30 frame, cần tua tới đúng frame).

### 5.1 Chín câu KIS trượt

| Câu | Đội làm được | Nhóm lỗi | Chuyện gì xảy ra lúc thi | Hạng ảnh đúng ở gợi ý cuối (h6): lúc thi → cấu hình chốt |
|---|---|---|---|---|
| **KIS01** | 2/16 | **C** — máy không đưa ảnh đúng vào top-30 | 5 lần tìm, chưa lần nào thấy ảnh đúng. Nộp `20_2923` (đúng giờ 20 nhưng lệch 2.849 frame) và `12_422` (sai giờ). Đề: 2 người đàn ông nói chuyện, áo xanh/xám, cô gái ở sofa, có "sau đó". Câu khó với mọi đội (nhanh nhất 106 s). | – → 198 (SK 157 → 85) |
| **KIS02** "Ảnh có 10 người" | 10/16 | **A** — máy đúng, người không nộp | Ảnh đúng **hạng 1 từ giây 15** (6 lần tìm) nhưng **không nộp lần nào**. Nộp ngay lúc đó ≈ 927 điểm (đội nhanh nhất làm lúc 37 s). Log không cho biết lý do (chưa tin kết quả? đếm "10 người" khó kiểm?). | 3 → 3 |
| **KIS03** | 11/16 | **B** — đúng sự kiện, hạng thấp | 8 lần tìm; ảnh đúng vào top-30 lúc 176 s (SK hạng 18). Nộp `14_680`, `14_605` (**sai giờ**, đáp án giờ 09) và `09_2018` (đúng giờ, lệch 1.256 frame). Mất ~1 phút (giây 80–134) vì nút nộp bị chặn (chưa tick quyền / chưa chọn evaluation). Đề có "2 cái thớt, 2 cái chảo", "1 mình" (phủ định), "bữa sáng". | 237 → 95 (SK 32 → 5) |
| **KIS04** "5 người" | 5/16 | **C** | 12 lần tìm, **không** lần nào ảnh đúng vào top-30; đáp án chỉ **1 ảnh** (`08_3472`); nộp `19_2842` (sai giờ). Điểm cao nhất của đội khác chỉ 598 → câu khó với mọi người. | – → 122 (SK – → 54) |
| **KIS05** | 8/16 | **A** | Ảnh cùng sự kiện hạng 1 (SK) lúc ~243 s nhưng **không tới đúng frame** BTC nhận (chỉ 2 ảnh: `15_2164`, `15_2165`); 6 lần nộp sai (5 lần sai giờ; `15_2021` đúng giờ, lệch 143 frame). Cần công cụ tua frame (đã làm sau thi). | – → 204 (SK 4 → 1) |
| **KIS10** nước cam chai/hộp | 13/16 | **A** | Ảnh đúng vào top-30 lúc 68 s (hạng 16), **vào top-5 lúc ~69 s**, về sau có lúc hạng 1 — nhưng người nộp ảnh khác (`19_2731` hạng 2, `16_2899` hạng 14; log còn ghi `15_1394` hạng 86) → DRES ghi 2 sai. Dịch lỗi: 'nước cam hộp hay cam chai' → 'orange juice or orange juice'. Vật nhỏ (chai ~70 px). | 114 → **1** |
| **KIS13** đĩa cheese cam | 10/16 | **B** | 11 lần tìm; đúng sự kiện vào top-5 lúc ~133 s nhưng nộp lệch (`13_2610` lệch 76 frame, `13_2226` lệch 460, 2 ảnh sai giờ); đáp án chỉ 1 ảnh (`13_2686`). Vật nhỏ. | – → 44 (SK 287 → 22) |
| **KIS15** ấm trà | 9/16 | **B** | 6 lần tìm; SK hạng 11. Nộp `17_2347`, `17_1968` (sai giờ) và `15_0` (đáp án `15_1819` — lệch 1.819 frame, gần như đoán). Đáp án 1 ảnh. Vật nhỏ + đề nói "(ảnh đầu tiên trên bàn trà)". | 18 → 12 (SK 11 → 7) |
| **KIS16** "cầm 1 trái dứa" | 15/16 | **B** | 10 lần tìm; SK hạng 14. **Dịch hỏng**: 'quả thơm' → 'scented fruit', 'trái thơm' → "- Oh, yeah, yeah, yeah…", 'cắt dứa' không dịch. Nộp `20_2015` (lệch 1.167 frame). 15/16 đội làm được → đáng tiếc nhất. | 38 → **1** (từ h3, giây 100) |

Tổng kết nhóm lỗi (16 câu KIS): **đúng 7 · A 3 · B 4 · C 2**.
- A ("máy đúng, người sai") và B ("đúng sự kiện, lệch frame/hạng thấp") = **7/9** câu trượt → phần lớn lỗi nằm ở **thao tác của người dùng + thiếu công cụ** (tua frame, 👍/👎,
  nhắc "đã ổn định"), chứ không chỉ ở thuật toán tìm.
- C = chỉ 2/9 câu (KIS01, KIS04, đều là câu khó với mọi đội).

### 5.2 Thói quen vận hành lúc thi (từ log)
- **133** lần tìm ở tab KIS; **0** lần dùng lọc giờ; **0** lần dùng tìm chuỗi "SAU đó" (dù 4/16 câu có cụm này); **5** lần dùng duyệt theo giờ.
- **18** lần bấm nộp bị app chặn: ⏭️ trùng 7, ⚠️ cảnh báo 7, 🔒 chưa tick quyền/chưa chọn evaluation 4. (KIS03 mất ~1 phút vì chặn.)
- **6** bản dịch hỏng: 'covid 19' → 'covid 19'; 'miếng dứa' → 'miếng dứa'; 'cắt dứa' → 'cắt dứa' (×2); 'cắt chanh' → 'cắt chanh'; 'trái thơm' → "- Oh, yeah, yeah, yeah…".
- Nhìn từ góc độ đội khác: 7 đội làm KIS10 ở gợi ý 2, 6 đội làm KIS03 ở gợi ý 2, 4 đội làm KIS02 ngay gợi ý 1, 7 đội làm KIS13 ở gợi ý 4 (`docs/nghien_cuu_toi_uu.md` mục 4).

---

## 6. Điểm bị mất và "nếu như…"

Nguồn: `bench/dres_export.py loss` → `docs/diem_bi_mat.md` (⚠️ file này dùng công thức *xấp xỉ* `1000 − 1.70·s − 92·sai`, R² = 0.996; công thức chính xác ở mục 1.1. Chênh lệch nhỏ; đã ghi trong việc cần làm mục 12).

| Câu | Thay đổi giả định | + điểm |
|---|---|---|
| QA01 | bỏ 2 lần nộp sai trước khi đúng | 172 |
| KIS07 | bỏ 2 lần nộp sai trước khi đúng | 184 |
| KIS08 | bỏ 1 lần nộp sai | 92 |
| QA03 | bỏ 1 lần nộp sai | 86 |
| QA04 | bỏ 1 lần nộp sai | 86 |
| QA05 | bỏ 4 lần nộp sai | 345 |
| KIS02 | ảnh đúng hạng 1 lúc 15 s — nộp ngay | **927** |
| KIS05 | ảnh cùng sự kiện hạng 1 lúc 243 s (cần tua tới đúng frame) — nộp ngay | 540 |
| KIS10 | ảnh đúng hạng 5 lúc 69 s — nộp ngay | 836 |
| KIS13 | ảnh cùng sự kiện hạng 5 lúc 133 s (cần tua tới đúng frame) — nộp ngay | 727 |

Thang "nếu như" (giả sử các đội khác giữ nguyên điểm; độ trễ chọn ảnh trung vị 28 s):

| Kịch bản | Điểm TB | Hạng |
|---|---|---|
| **Thực tế** | **445.0** | **13/16** |
| (1) không nộp sai trước khi đúng | 488.9 | 11 |
| (1) + (2) nộp ngay khi ảnh BTC nhận đã ở top-5 | 569.0 | 9 |
| (1) + (2) + (3) có công cụ tua frame để từ ảnh cùng sự kiện tới đúng frame | 626.6 | **5** |

→ Thông điệp: **không cần model tốt hơn để lên hạng 5** — chỉ cần quy trình vận hành tốt (nộp sớm khi đã ổn định, tua frame, không đoán bừa) và công cụ UI đúng.
(⚠️ ước lượng, giả định mạnh — xem mục 14.)

---

## 7. Những gì đã nâng cấp sau buổi thi

**Tất cả nằm trên nhánh `measure-chain-merge`, chưa commit.** Mỗi nâng cấp gắn với một lý do trượt cụ thể:

| Nâng cấp | Giải quyết | Trạng thái |
|---|---|---|
| **Tua frame**: thanh trượt "Tua trong giờ", nút −30 −10 −3 −1 +1 +3 +10 +30, phím ← → (Shift = ±10), **nhảy tới đầu/cuối đoạn còn khớp truy vấn** (`SearchEngine.extent`) | Nhóm B: đúng sự kiện nhưng lệch frame (KIS05, KIS13, KIS15); lúc thi chỉ xem được ±12 ảnh quanh ảnh chọn | 🟡 chạy được (smoke test UI thật); chưa đo thời gian thao tác thật |
| **Tự đọc giờ từ câu** ('buổi tối', '3h chiều'…) → cộng điểm ảnh trong giờ đó (`src/timehint.py`, `hour_hint: 2.0`) | 15/16 câu có giờ ở gợi ý cuối | ✅ MRR h6 0.247 → 0.390 (một mình); tổng 0.245 → 0.274 |
| **Số người**: chú thích `N👤` dưới ảnh, ô lọc `10` / `8-12` / `≥8`, gợi ý khoảng nên thử, **cộng điểm theo số người nói trong câu** (`count_prior`, chỉ n ≥ 4) | KIS02 "10 người", KIS04 "5 người" (số người có ở 8/16 câu từ giây 0) | ✅ lợi nhỏ (MRR 0.245 → 0.254, chỉ KIS02/04); ⚠️ đếm theo ngưỡng cũ |
| **Ô ảnh** (8 ô/ảnh, Colab cell 4c, `tile_weight: 0.5`) | Vật nhỏ: KIS10, KIS13, KIS15 | ✅ **lợi lớn nhất**: R@30 0.36 → 0.51, MRR 0.245 → 0.295; ❌ nhưng tệ hơn ở gợi ý đầu (mục 8.4) |
| **Người khớp mô tả** (`person_weight`: 0.25 → **0 từ 03/12 đêm**, 11.6): cộng điểm "người khớp mô tả nhất trong ảnh" | Câu tả quần áo | ✅/⚠️ một mình kéo ảnh đúng vào top-30 nhưng đẩy top-1 xuống (0.223 < 0.245); kết hợp nhẹ thì có ích |
| **Bảng thuật ngữ dịch + loại bản dịch hỏng** (`src/translate.py`) | KIS16, KIS10 | 🟡 không có số đo riêng; benchmark chạy bằng model offline |
| **Vá lỗi dịch (03/12 tối)**: `repair_glossary()` thêm lại thuật ngữ nếu model offline dịch hỏng ('toaster' → 'carster'); thêm `chai`→bottle, `tóc xoăn`→curly hair; `translate_offline_model` đổi model dịch qua config | Lỗi dịch lộ ra khi benchmark: Google không gọi được từ Colab → cả 120 câu đi qua opus-mt | ⏳ chưa đo (cell 7e) |
| **Chặn QA cùng nghĩa + chặn nộp khi bài trước còn chờ chấm (90 s)** | 34 lần nộp sai, QA05 đoán 4 lần | 🟡 có unit test; chưa kiểm chứng ở thi thật |
| **Biểu ngữ "CHỈ XEM"** khi chưa tick quyền + **tự kết nối / chọn evaluation ACTIVE khi mở app** | 18 lần bấm nộp bị chặn, KIS03 mất 1 phút | 🟡 |
| **Phản hồi 👍/👎** (`feedback_scores`, `feedback_weight: 1.5`): bấm ảnh đúng cảnh → lần tìm sau tự cộng điểm giống ảnh đó, 👎 đẩy cảnh sai xuống; hàng ảnh đã chọn, nút xoá | Nhóm A/B: người *nhìn thấy* cảnh đúng mà ảnh đúng chưa lên (34/61 truy vấn chưa có ảnh đúng ở top-5 có ảnh cùng cảnh trong 20 sự kiện đầu) | 🟡 **chỉ mô phỏng**: top-5 36% → 52% (mục 8.9) |
| **"➕ Gợi ý MỚI vừa lộ"**: dán gợi ý mới → tự nối vào câu và tìm lại | Đề lộ 6 lần/câu, trước phải sửa câu rồi bấm tìm | 🟡 smoke test |
| **"⭐ Ổn định"**: ảnh hạng 1 giữ nguyên qua ≥ 2 lần tìm liên tiếp → thanh trạng thái gợi ý nộp sớm | KIS02: hạng 1 từ giây 15 mà không nộp | 🟡 smoke test |
| **Phím tắt L (👍) / K (👎)** | tốc độ thao tác | 🟡 smoke test |
| **Router mức 0** (`src/router.py`, 03/12 khuya): đọc câu → gợi ý ở dòng trạng thái (câu có "sau đó/trước đó" → có thể là chuỗi; "ảnh đầu tiên/cuối cùng" → bấm nút Đầu/Cuối đoạn khớp; "1 mình / không có ai" → thử lọc 👤 1-2) + nút "🔗 Tìm chuỗi theo gợi ý" (điền sẵn ô "SAU đó") | KIS08/13/15 (đề nói ảnh đầu/cuối, đáp án chỉ 1 ảnh; KIS13, KIS15 nộp lệch frame); chuỗi dùng 0 lần lúc thi (KIS01/03/05/16); KIS03 "1 mình" | 🟡 phát hiện 4/4 chuỗi, 3/3 đầu-cuối, 1/1 phủ định, 0 báo thừa (16 câu, luật viết sau khi đọc câu); nút nhảy đầu/cuối: ảnh đáp án đúng 3/7 → 6/7 (3 câu, không độc lập); lọc 1–2 người ở KIS03 chỉ cải thiện nhẹ; **chuỗi chưa đo**; UI chưa bấm thật (mục 8.12, 11.8) |
| Hạ tầng đo: `ablation.py`, `replay_log.py`, `dres_export.py`, `--text-cache` (đo lại không cần model/GPU), `rf_sim.py`, `build_tiles.py` | — | ✅ |
| PRF tự động, làm mượt theo thời gian (cài đặt để đo) | — | ❌ đo tệ hơn → **tắt** (`prf_weight: 0`, `smooth_gamma: 0`) |

Kiểm thử: **107 test pytest** (chain, guard QA, ablation/refine, thuật ngữ dịch, hour/tile, router…) đều pass; UI Gradio 6.33 thật đã smoke-test trên index giả
(tìm 1 câu, tìm chuỗi, chọn ảnh, tua frame, 👍/👎, nối gợi ý, nộp KIS/QA qua DRES giả, chặn trùng…) — **trước khi thêm router**; gợi ý và nút "🔗" của router mới chỉ `py_compile` + unit test.
⚠️ Các tính năng mới **chưa thử trên Colab thật với model thật + người thật** (mục 11.7).

---

## 8. Mọi kết quả đo (benchmark), kể cả kết quả tệ

### 8.1 Các bộ test và cách đọc chỉ số
| Bộ | Nguồn | Quy mô | Dùng để |
|---|---|---|---|
| `bench/kis_batch3.jsonl` | Tự gán nhãn bằng cách xem ảnh Batch3 (file có từ ~23/11) | 12 câu | Benchmark sớm (chỉ Batch3) |
| `bench/kis_all.jsonl` | Tự gán nhãn (xem ảnh, **không** nhìn kết quả hệ thống), 3 batch, giờ 08–20 | **24 câu** | **Bộ chỉnh tham số** |
| `bench/kis_official.jsonl` | Đề thi thật + đáp án BTC (`dres_export.py kis`) | **16 câu × 6 mốc gợi ý = 96 truy vấn** | **Bộ kiểm** (không chỉnh trực tiếp) |
| `bench/chain_set.jsonl` | Tự gán | 4 chuỗi "A rồi B" | Đo ATLAS |
| `bench/qa_all.jsonl` | Tự gán | 36 câu QA (25 Batch3 + 11 Batch1/2) | Đo QA |
| `bench/count_gt.jsonl` | Đếm người bằng mắt | 22 ảnh | Chọn ngưỡng YOLO |

- **R@k** = tỉ lệ truy vấn có đáp án trong top-k. **MRR** = trung bình 1/hạng. **Mức ảnh** = đúng luật DRES (chỉ frame BTC liệt kê mới đúng).
  **Mức sự kiện (SK)** = đáp án nằm trong ±30 frame quanh ảnh đại diện (đã tới đúng cảnh, còn phải tua frame).
- ⚠️ 96 truy vấn của đề thi **không độc lập**: là 16 câu × 6 mức gợi ý. Cỡ mẫu hiệu dụng ≈ 16 câu; vài câu đổi hạng là số đổi đáng kể.
- Mọi benchmark "model thật" dưới đây chạy **ngày 03/12 trên Colab T4** (SigLIP2 + DFN), bản dịch dùng **model offline opus-mt-vi-en** (Google Dịch không truy cập được từ Colab).
  Số liệu thô: `bench/colab_20261203/`.

### 8.2 Benchmark sớm bằng model nhỏ (30/11) — ⚠️ không đại diện cho cấu hình thật
Môi trường phát triển khi đó không có GPU, không tải được SigLIP2/DFN/Qwen → dùng CLIP ViT-B/32 + B/16, YOLO11s/11m, Batch3 (1.380 ảnh):
- Dữ liệu Batch3: 4 giờ (10, 11, 13, 19), ~367 ảnh/giờ; giờ 10 gần như bếp trống (8/358 ảnh có người); trung bình 2,1 người/ảnh, 37% ảnh không ai; 338 sự kiện.
  Khoảnh khắc đông nhất giờ 11 (≥ 10 người đếm bằng mắt ở `11_952`, YOLO11s đếm 9).
- KIS 12 câu: gom sự kiện tăng MRR (theo sự kiện) 0.232 → 0.267; khác biệt giữa các cách trộn model nằm trong nhiễu.
- QA: nhận loại câu 19/19 (bộ 25 câu: 25/25); tìm đúng ảnh bằng chứng R@10 = 0.19 (câu Việt) / 0.38 (câu Anh viết tay) — rất thấp vì model thử nghiệm không hiểu tiếng Việt; YOLO11s đếm người khớp 3/5 câu
  (đều **đếm thiếu** ở cảnh đông); lấy số lớn nhất trong ±3 khung: sửa 1 câu nhưng sai 1 câu khác → không tốt hơn; YOLO11m@960 đếm `19_3094`: 9 người = đếm tay.
- Gom người (proxy không nhãn, ViT-B/32): gộp nhầm 0%, tách nhầm 10,9%; đếm người khác nhau trên Batch3 ra **32 nhóm** nhưng nhìn lưới ảnh nhiều nhóm là cùng 1 người
  → con số tự động **cao hơn thực tế**, bắt buộc gộp tay (❌ điểm yếu đã biết).
- **Phần QA bằng VLM thật (Qwen2.5-VL) chưa bao giờ được đo** (mục 9).

### 8.3 Ngưỡng đếm người (YOLO) — 22 ảnh đếm bằng mắt (`bench/count_bench.py`)
| Ngưỡng | Đúng | Ghi chú |
|---|---|---|
| Cũ (conf 0.4, bỏ người cao < 60 px) | 16/22 | toàn đếm thiếu (mất người ngồi sofa phòng khách) |
| **Mới (conf 0.3, không lọc chiều cao)** | **20/22** | không ảnh nào đếm dư |
| Chia ảnh 4 ô để đếm | ❌ | đếm dư nặng → không dùng |
| imgsz 1280 | ≈ | không cải thiện |

⚠️ Index người trên Drive (và trên máy) vẫn theo ngưỡng **cũ**: lần phát hiện lại (`det_v2`) dừng ở ảnh **2048/5000** (mục 11.1).

### 8.4 Bộ chỉnh (24 câu tự gán) — 31 biến thể, model thật
Cột "Δ MRR" so với GỐC (config); ✅ > +0.01 · ❌ < −0.01 · ≈ còn lại. Nguồn: `bench/colab_20261203/bench_all_results.csv`.
| Biến thể | R@1 | R@5 | R@10 | R@30 | MRR ảnh | Δ MRR so với GỐC | SK R@10 | SK MRR |
|---|---|---|---|---|---|---|---|---|
| GỐC (config) | 0.33 | 0.62 | 0.67 | 0.71 | 0.454 | – | 0.75 | 0.515 |
| chỉ siglip2 | 0.33 | 0.58 | 0.67 | 0.71 | 0.437 | -0.016 ❌ | 0.75 | 0.468 |
| chỉ dfn | 0.38 | 0.50 | 0.54 | 0.67 | 0.443 | -0.011 ❌ | 0.79 | 0.510 |
| siglip2 x1.5 | 0.33 | 0.58 | 0.62 | 0.71 | 0.450 | -0.004 ≈ | 0.75 | 0.511 |
| dfn x1.5 | 0.33 | 0.58 | 0.67 | 0.71 | 0.458 | +0.004 ≈ | 0.79 | 0.526 |
| rrf | 0.33 | 0.50 | 0.67 | 0.75 | 0.440 | -0.014 ❌ | 0.75 | 0.511 |
| chỉ câu VI | 0.42 | 0.62 | 0.62 | 0.71 | 0.492 | +0.038 ✅ | 0.75 | 0.529 |
| VI + EN dịch tay | 0.38 | 0.54 | 0.71 | 0.75 | 0.483 | +0.029 ✅ | 0.75 | 0.539 |
| không tách câu | 0.33 | 0.54 | 0.67 | 0.71 | 0.447 | -0.007 ≈ | 0.75 | 0.506 |
| query_mode multi | 0.33 | 0.58 | 0.67 | 0.75 | 0.463 | +0.009 ≈ | 0.75 | 0.522 |
| + giờ gợi ý: lọc | 0.33 | 0.62 | 0.67 | 0.79 | 0.460 | +0.006 ≈ | 0.79 | 0.526 |
| + giờ gợi ý: +1.0 | 0.33 | 0.62 | 0.67 | 0.79 | 0.460 | +0.006 ≈ | 0.79 | 0.526 |
| + giờ gợi ý: +2.0 | 0.33 | 0.62 | 0.67 | 0.79 | 0.460 | +0.006 ≈ | 0.79 | 0.526 |
| + ô ảnh x0.5 | 0.50 | 0.71 | 0.75 | 0.83 | 0.586 | +0.132 ✅ | 0.88 | 0.678 |
| + ô ảnh x1.0 | 0.46 | 0.62 | 0.79 | 0.88 | 0.563 | +0.109 ✅ | 0.88 | 0.661 |
| + ô ảnh x2.0 | 0.42 | 0.54 | 0.83 | 0.92 | 0.502 | +0.048 ✅ | 0.92 | 0.632 |
| + ô ảnh x1.0 + giờ +1.0 | 0.46 | 0.67 | 0.79 | 0.92 | 0.572 | +0.118 ✅ | 0.92 | 0.671 |
| + PRF k=3 x1.0 | 0.29 | 0.58 | 0.62 | 0.67 | 0.415 | -0.038 ❌ | 0.71 | 0.475 |
| + PRF k=5 x0.5 | 0.29 | 0.54 | 0.58 | 0.75 | 0.409 | -0.045 ❌ | 0.75 | 0.470 |
| + PRF k=5 x1.0 | 0.33 | 0.54 | 0.58 | 0.71 | 0.419 | -0.035 ❌ | 0.67 | 0.480 |
| + PRF k=5 x2.0 | 0.21 | 0.46 | 0.54 | 0.62 | 0.325 | -0.128 ❌ | 0.58 | 0.393 |
| + PRF k=10 x1.0 | 0.33 | 0.46 | 0.58 | 0.62 | 0.394 | -0.060 ❌ | 0.67 | 0.464 |
| + mượt ±1 γ=0.5 | 0.33 | 0.50 | 0.62 | 0.79 | 0.417 | -0.037 ❌ | 0.75 | 0.485 |
| + mượt ±2 γ=0.3 | 0.33 | 0.50 | 0.67 | 0.71 | 0.419 | -0.034 ❌ | 0.75 | 0.510 |
| + mượt ±2 γ=0.5 | 0.29 | 0.42 | 0.54 | 0.71 | 0.372 | -0.082 ❌ | 0.71 | 0.443 |
| + mượt ±2 γ=0.7 | 0.25 | 0.42 | 0.50 | 0.58 | 0.323 | -0.131 ❌ | 0.58 | 0.405 |
| + mượt ±3 γ=0.5 | 0.25 | 0.42 | 0.50 | 0.67 | 0.341 | -0.113 ❌ | 0.71 | 0.432 |
| + PRF k=5 x1 + mượt ±2 γ=0.5 | 0.21 | 0.38 | 0.46 | 0.62 | 0.298 | -0.155 ❌ | 0.71 | 0.369 |
| + người x0.5 | 0.38 | 0.71 | 0.71 | 0.79 | 0.511 | +0.057 ✅ | 0.83 | 0.577 |
| + người x1.0 | 0.46 | 0.71 | 0.71 | 0.88 | 0.555 | +0.101 ✅ | 0.88 | 0.644 |

Điểm đáng chú ý ở bộ chỉnh: ô ảnh ×0.5 MRR **0.454 → 0.586**; "chỉ câu VI" (0.492) **tốt hơn** gốc ở bộ này nhưng **tệ hơn** ở đề thi thật (mục 8.5) → không nhất quán, không dùng.

### 8.5 Đề thi thật (96 truy vấn, bộ kiểm) — 33 biến thể, model thật
Nguồn: `bench/colab_20261203/bench_official_new.csv`. "GỐC (config)" = hệ thống lúc thi (chưa bật tính năng nào).
| Biến thể | R@1 | R@5 | R@10 | R@30 | MRR ảnh | Δ MRR so với GỐC | SK R@10 | SK R@30 | SK MRR |
|---|---|---|---|---|---|---|---|---|---|
| GỐC (config) | 0.21 | 0.29 | 0.32 | 0.36 | 0.245 | – | 0.35 | 0.49 | 0.267 |
| chỉ siglip2 | 0.22 | 0.28 | 0.30 | 0.38 | 0.248 | +0.003 ≈ | 0.34 | 0.50 | 0.281 |
| chỉ dfn | 0.19 | 0.23 | 0.26 | 0.31 | 0.213 | -0.031 ❌ | 0.30 | 0.38 | 0.253 |
| siglip2 x1.5 | 0.21 | 0.29 | 0.31 | 0.39 | 0.245 | +0.000 ≈ | 0.34 | 0.48 | 0.269 |
| dfn x1.5 | 0.21 | 0.27 | 0.32 | 0.36 | 0.239 | -0.005 ≈ | 0.34 | 0.48 | 0.255 |
| rrf | 0.19 | 0.28 | 0.29 | 0.35 | 0.227 | -0.018 ❌ | 0.33 | 0.49 | 0.245 |
| chỉ câu VI | 0.18 | 0.25 | 0.31 | 0.33 | 0.217 | -0.028 ❌ | 0.39 | 0.50 | 0.259 |
| VI + EN dịch tay | 0.18 | 0.25 | 0.31 | 0.33 | 0.217 | -0.028 ❌ | 0.39 | 0.50 | 0.259 |
| không tách câu | 0.21 | 0.25 | 0.31 | 0.36 | 0.235 | -0.009 ≈ | 0.34 | 0.53 | 0.257 |
| query_mode multi | 0.21 | 0.25 | 0.30 | 0.38 | 0.235 | -0.009 ≈ | 0.32 | 0.53 | 0.250 |
| + giờ gợi ý: lọc | 0.25 | 0.29 | 0.32 | 0.38 | 0.274 | +0.029 ✅ | 0.38 | 0.52 | 0.302 |
| + giờ gợi ý: +1.0 | 0.24 | 0.29 | 0.32 | 0.38 | 0.268 | +0.024 ✅ | 0.38 | 0.52 | 0.296 |
| + giờ gợi ý: +2.0 | 0.25 | 0.29 | 0.32 | 0.38 | 0.274 | +0.029 ✅ | 0.38 | 0.52 | 0.302 |
| + ô ảnh x0.5 | 0.25 | 0.32 | 0.39 | 0.51 | 0.295 | +0.051 ✅ | 0.53 | 0.69 | 0.352 |
| + ô ảnh x1.0 | 0.27 | 0.34 | 0.36 | 0.49 | 0.315 | +0.070 ✅ | 0.55 | 0.72 | 0.390 |
| + ô ảnh x2.0 | 0.29 | 0.31 | 0.34 | 0.48 | 0.315 | +0.070 ✅ | 0.55 | 0.71 | 0.400 |
| + ô ảnh x1.0 + giờ +1.0 | 0.27 | 0.36 | 0.38 | 0.50 | 0.319 | +0.074 ✅ | 0.55 | 0.72 | 0.405 |
| + PRF k=3 x1.0 | 0.21 | 0.25 | 0.29 | 0.33 | 0.234 | -0.011 ❌ | 0.33 | 0.42 | 0.251 |
| + PRF k=5 x0.5 | 0.20 | 0.29 | 0.30 | 0.33 | 0.234 | -0.011 ❌ | 0.33 | 0.45 | 0.246 |
| + PRF k=5 x1.0 | 0.20 | 0.29 | 0.30 | 0.34 | 0.232 | -0.012 ❌ | 0.32 | 0.46 | 0.243 |
| + PRF k=5 x2.0 | 0.16 | 0.28 | 0.29 | 0.32 | 0.210 | -0.035 ❌ | 0.32 | 0.46 | 0.222 |
| + PRF k=10 x1.0 | 0.20 | 0.28 | 0.29 | 0.34 | 0.238 | -0.007 ≈ | 0.32 | 0.42 | 0.248 |
| + mượt ±1 γ=0.5 | 0.20 | 0.22 | 0.30 | 0.34 | 0.220 | -0.024 ❌ | 0.38 | 0.49 | 0.255 |
| + mượt ±2 γ=0.3 | 0.20 | 0.24 | 0.30 | 0.35 | 0.225 | -0.019 ❌ | 0.36 | 0.45 | 0.255 |
| + mượt ±2 γ=0.5 | 0.18 | 0.21 | 0.27 | 0.35 | 0.208 | -0.036 ❌ | 0.38 | 0.48 | 0.248 |
| + mượt ±2 γ=0.7 | 0.17 | 0.20 | 0.25 | 0.33 | 0.198 | -0.046 ❌ | 0.35 | 0.49 | 0.247 |
| + mượt ±3 γ=0.5 | 0.19 | 0.22 | 0.25 | 0.34 | 0.212 | -0.032 ❌ | 0.36 | 0.47 | 0.254 |
| + số người (n>=4) +1.0 | 0.22 | 0.29 | 0.32 | 0.36 | 0.254 | +0.010 ≈ | 0.35 | 0.49 | 0.277 |
| + số người (n>=4) +2.0 | 0.22 | 0.29 | 0.32 | 0.36 | 0.254 | +0.010 ≈ | 0.35 | 0.49 | 0.277 |
| + PRF k=5 x1 + mượt ±2 γ=0.5 | 0.12 | 0.16 | 0.24 | 0.28 | 0.154 | -0.091 ❌ | 0.28 | 0.36 | 0.184 |
| + người x0.5 | 0.19 | 0.24 | 0.33 | 0.44 | 0.230 | -0.015 ❌ | 0.40 | 0.56 | 0.268 |
| + người x1.0 | 0.18 | 0.23 | 0.38 | 0.49 | 0.223 | -0.022 ❌ | 0.50 | 0.61 | 0.284 |

(Dòng "VI + EN dịch tay" trùng hệt "chỉ câu VI" vì đề thi thật không có bản dịch tay → hai dòng là một thí nghiệm; chỉ có ý nghĩa ở bộ chỉnh.)

**MRR theo mốc gợi ý (mức ảnh):**
| Biến thể | MRR h1 (0s) | h2 (50s) | h3 (100s) | h4 (150s) | h5 (200s) | h6 (250s) |
|---|---|---|---|---|---|---|
| GỐC (config) | 0.254 | 0.266 | 0.225 | 0.223 | 0.253 | 0.247 |
| chỉ siglip2 | 0.193 | 0.270 | 0.203 | 0.271 | 0.277 | 0.274 |
| chỉ dfn | 0.140 | 0.209 | 0.207 | 0.221 | 0.264 | 0.239 |
| siglip2 x1.5 | 0.253 | 0.270 | 0.224 | 0.223 | 0.247 | 0.251 |
| dfn x1.5 | 0.255 | 0.266 | 0.218 | 0.211 | 0.245 | 0.240 |
| rrf | 0.222 | 0.237 | 0.212 | 0.209 | 0.246 | 0.234 |
| chỉ câu VI | 0.131 | 0.229 | 0.192 | 0.238 | 0.283 | 0.227 |
| VI + EN dịch tay | 0.131 | 0.229 | 0.192 | 0.238 | 0.283 | 0.227 |
| không tách câu | 0.254 | 0.268 | 0.207 | 0.209 | 0.238 | 0.235 |
| query_mode multi | 0.255 | 0.267 | 0.213 | 0.214 | 0.239 | 0.225 |
| + giờ gợi ý: lọc | 0.254 | 0.266 | 0.225 | 0.223 | 0.285 | 0.390 |
| + giờ gợi ý: +1.0 | 0.254 | 0.266 | 0.225 | 0.223 | 0.285 | 0.358 |
| + giờ gợi ý: +2.0 | 0.254 | 0.266 | 0.225 | 0.223 | 0.285 | 0.390 |
| + ô ảnh x0.5 | 0.171 | 0.271 | 0.327 | 0.306 | 0.352 | 0.344 |
| + ô ảnh x1.0 | 0.128 | 0.304 | 0.353 | 0.324 | 0.391 | 0.390 |
| + ô ảnh x2.0 | 0.089 | 0.294 | 0.383 | 0.354 | 0.385 | 0.384 |
| + ô ảnh x1.0 + giờ +1.0 | 0.128 | 0.304 | 0.353 | 0.325 | 0.399 | 0.403 |
| + PRF k=3 x1.0 | 0.192 | 0.262 | 0.215 | 0.218 | 0.280 | 0.236 |
| + PRF k=5 x0.5 | 0.193 | 0.266 | 0.228 | 0.222 | 0.250 | 0.244 |
| + PRF k=5 x1.0 | 0.142 | 0.266 | 0.235 | 0.221 | 0.274 | 0.255 |
| + PRF k=5 x2.0 | 0.130 | 0.206 | 0.269 | 0.229 | 0.211 | 0.214 |
| + PRF k=10 x1.0 | 0.131 | 0.238 | 0.262 | 0.232 | 0.323 | 0.240 |
| + mượt ±1 γ=0.5 | 0.192 | 0.263 | 0.205 | 0.206 | 0.230 | 0.226 |
| + mượt ±2 γ=0.3 | 0.192 | 0.262 | 0.205 | 0.212 | 0.246 | 0.234 |
| + mượt ±2 γ=0.5 | 0.135 | 0.228 | 0.203 | 0.205 | 0.246 | 0.233 |
| + mượt ±2 γ=0.7 | 0.099 | 0.195 | 0.198 | 0.199 | 0.227 | 0.273 |
| + mượt ±3 γ=0.5 | 0.132 | 0.259 | 0.201 | 0.202 | 0.245 | 0.233 |
| + số người (n>=4) +1.0 | 0.254 | 0.266 | 0.230 | 0.233 | 0.285 | 0.257 |
| + số người (n>=4) +2.0 | 0.254 | 0.266 | 0.230 | 0.233 | 0.285 | 0.257 |
| + PRF k=5 x1 + mượt ±2 γ=0.5 | 0.129 | 0.197 | 0.143 | 0.143 | 0.168 | 0.141 |
| + người x0.5 | 0.224 | 0.246 | 0.213 | 0.214 | 0.245 | 0.238 |
| + người x1.0 | 0.169 | 0.226 | 0.227 | 0.224 | 0.247 | 0.244 |

Đọc nhanh:
- ✅ **Ô ảnh** giúp nhiều nhất (R@30 0.365 → 0.510), nhưng ❌ **làm tệ hơn ở gợi ý đầu**: MRR h1 0.254 → 0.171 (câu ngắn, mơ hồ như "Có 10 người", "1 bức ảnh cổ điển" bị ô nhỏ kéo lệch) và tốt hơn nhiều ở h3–h6.
- ✅ **Giờ**: chỉ có tác dụng ở h5–h6 (khi đề lộ giờ): MRR h6 0.247 → 0.390.
- ✅/≈ **Số người**: lợi rất nhỏ (0.245 → 0.254), chỉ KIS02/KIS04.
- ❌ **Người ×1.0**: R@30 0.365 → 0.490 nhưng MRR 0.245 → 0.223, R@1 0.208 → 0.177: kéo ảnh đúng vào danh sách nhưng đẩy top-1 xuống.
- ❌ PRF/làm mượt: mục 8.7.

### 8.6 Ablation kết hợp (lưới 144 cấu hình: ô ảnh × giờ × số người × người) — chọn trên bộ chỉnh, báo trên đề thi
Nguồn: `python bench/ablation.py --text-cache bench/colab_20261203/text_cache.npz` → `bench/colab_20261203/ablation_results.csv` (~1 phút, không cần GPU).
Lưới: ô ảnh ∈ {0, .25, .5, .75, 1, 1.5} × giờ ∈ {0, 1, 2} × số người ∈ {0, 1} × người ∈ {0, .25, .5, 1}. Chọn bằng MRR mức ảnh trên **bộ chỉnh**, rồi báo số của **chính cấu hình đó** trên đề thi.
| Cấu hình | Chỉnh MRR | Chỉnh R@10 | Kiểm MRR | Kiểm R@1 | Kiểm R@5 | Kiểm R@10 | Kiểm R@30 | Kiểm SK R@10 | Kiểm MRR h1/h2/h3/h4/h5/h6 |
|---|---|---|---|---|---|---|---|---|---|
| GỐC (không tính năng nào) | 0.454 | 0.67 | 0.245 | 0.21 | 0.29 | 0.32 | 0.36 | 0.35 | 0.25 / 0.27 / 0.22 / 0.22 / 0.25 / 0.25 |
| chỉ ô ảnh x0.5 | 0.586 | 0.75 | 0.295 | 0.25 | 0.32 | 0.39 | 0.51 | 0.53 | 0.17 / 0.27 / 0.33 / 0.31 / 0.35 / 0.34 |
| chỉ giờ +2.0 | 0.460 | 0.67 | 0.274 | 0.25 | 0.29 | 0.32 | 0.38 | 0.38 | 0.25 / 0.27 / 0.22 / 0.22 / 0.28 / 0.39 |
| chỉ số người +1.0 | 0.454 | 0.67 | 0.254 | 0.22 | 0.29 | 0.32 | 0.36 | 0.35 | 0.25 / 0.27 / 0.23 / 0.23 / 0.28 / 0.26 |
| chỉ người x1.0 | 0.555 | 0.71 | 0.223 | 0.18 | 0.23 | 0.38 | 0.49 | 0.50 | 0.17 / 0.23 / 0.23 / 0.22 / 0.25 / 0.24 |
| #1 ô ảnh x0.75 + giờ +2.0 + người x0.25 | 0.630 | 0.79 | 0.331 | 0.28 | 0.38 | 0.39 | 0.50 | 0.59 | 0.13 / 0.31 / 0.35 / 0.36 / 0.38 / 0.46 |
| #2 ô ảnh x0.75 + giờ +2.0 + số người +1.0 + người x0.25 | 0.630 | 0.79 | 0.332 | 0.28 | 0.38 | 0.40 | 0.51 | 0.59 | 0.13 / 0.31 / 0.35 / 0.36 / 0.38 / 0.46 |
| #3 ô ảnh x0.5 + giờ +2.0 + người x0.25 | 0.629 | 0.79 | 0.333 | 0.29 | 0.36 | 0.41 | 0.52 | 0.57 | 0.17 / 0.32 / 0.30 / 0.34 / 0.40 / 0.47 |
| #4 ô ảnh x0.5 + giờ +2.0 + số người +1.0 + người x0.25 | 0.629 | 0.79 | 0.333 | 0.29 | 0.36 | 0.41 | 0.53 | 0.57 | 0.17 / 0.32 / 0.30 / 0.35 / 0.40 / 0.47 |
| #5 ô ảnh x0.5 + giờ +2.0 + người x1.0 | 0.628 | 0.79 | 0.329 | 0.28 | 0.36 | 0.40 | 0.55 | 0.59 | 0.14 / 0.29 / 0.36 / 0.36 / 0.37 / 0.45 |
| #6 ô ảnh x0.5 + giờ +2.0 + số người +1.0 + người x1.0 | 0.628 | 0.79 | 0.330 | 0.28 | 0.36 | 0.40 | 0.57 | 0.59 | 0.14 / 0.29 / 0.36 / 0.36 / 0.37 / 0.46 |
| #7 ô ảnh x0.5 + giờ +2.0 | 0.627 | 0.79 | 0.319 | 0.27 | 0.34 | 0.39 | 0.51 | 0.55 | 0.17 / 0.27 / 0.33 / 0.31 / 0.39 / 0.45 |
| #8 ô ảnh x0.5 + giờ +2.0 + số người +1.0 | 0.627 | 0.79 | 0.320 | 0.27 | 0.35 | 0.39 | 0.51 | 0.55 | 0.17 / 0.27 / 0.33 / 0.31 / 0.39 / 0.45 |
| #9 ô ảnh x0.75 + giờ +2.0 | 0.622 | 0.79 | 0.328 | 0.28 | 0.36 | 0.40 | 0.47 | 0.57 | 0.17 / 0.31 / 0.34 / 0.32 / 0.36 / 0.46 |
| #10 ô ảnh x0.75 + giờ +2.0 + số người +1.0 | 0.622 | 0.79 | 0.329 | 0.28 | 0.36 | 0.40 | 0.48 | 0.57 | 0.17 / 0.31 / 0.34 / 0.32 / 0.36 / 0.46 |

- Cấu hình **chốt = #4**: ô ảnh ×0.5 + giờ +2.0 + số người +1.0 + người ×0.25 (Kiểm MRR **0.333**, R@1 0.29, R@10 0.41, R@30 0.53, SK R@10 0.57).
- 10 cấu hình đầu chênh nhau **chưa tới 0.01 MRR** ở bộ chỉnh (0.622 – 0.630) → coi như hoà; chọn #4 vì trọng số "người" nhỏ (0.25) an toàn hơn và R@30 cao nhất trong nhóm có số liệu kiểm tốt; đã bật trong `config.yaml`.
- ⚠️ MRR theo mốc của cấu hình chốt: h1 **0.170** (tệ hơn gốc 0.254) · h2 0.316 · h3 0.298 · h4 0.345 · h5 0.400 · h6 **0.468** (gốc 0.247).
  Tức là: **sau nâng cấp, ở giây 0 hệ thống tệ hơn một chút; từ giây 50 trở đi tốt hơn rõ**.

**Số câu có ảnh đúng ở top-5 theo từng mốc (trên 16 câu):** h1…h6 — lúc thi: **4 / 4 / 5 / 4 / 5 / 6** · cấu hình chốt: **3 / 6 / 5 / 6 / 7 / 8**.
Số câu vào top-5 ở **ít nhất 1 mốc**: 6 → **8** (thêm KIS10 từ giây 50, KIS16 từ giây 100); KIS07 và KIS14 vào top-5 sớm hơn 1 mốc; **KIS11 chậm 1 mốc** (giây 50 thay vì 0).

**Phân bố hạng ảnh đúng trên 96 truy vấn:**

| Hạng ảnh đúng | Lúc thi | Cấu hình chốt |
|---|---|---|
| 1 | 20 | **28** |
| 2–5 | 8 | 7 |
| 6–10 | 3 | 4 |
| 11–50 | 9 | 19 |
| 51–300 | 28 | 20 |
| > 300 (coi như không thấy) | 28 | **18** |

(18 truy vấn vẫn không thấy trong top-300 → nhóm khó nhất; cần biểu diễn tốt hơn — mục 10.)

### 8.6b Hạng ảnh đúng của từng câu × từng mốc gợi ý (lúc thi → cấu hình chốt)
✅ = vừa vào top-5 (hoặc từ "không thấy" thành thấy) · ⬇ = tệ hơn · `–` = ngoài top-300. Tính bằng `bench/ablation.py` với text_cache.
| Câu | h1 (0s) | h2 (50s) | h3 (100s) | h4 (150s) | h5 (200s) | h6 (250s) |
|---|---|---|---|---|---|---|
| KIS01 | – → – | – → – | – → – | – → – | – → – | – → 198 ✅ |
| KIS02 | 1 → 2 ⬇ | 1 → 2 ⬇ | 4 → 22 ⬇ | 3 → 7 ⬇ | 2 → 1 ✅ | 3 → 3 |
| KIS03 | 88 → 49 | 92 → 38 | 142 → 201 ⬇ | 96 → 148 ⬇ | – → – | 237 → 95 |
| KIS04 | – → – | – → 204 ✅ | – → – | – → – | – → – | – → 122 ✅ |
| KIS05 | – → – | 32 → 10 | – → – | – → – | 155 → 186 ⬇ | – → 204 ✅ |
| KIS06 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS07 | 39 → 13 | 6 → 3 ✅ | 4 → 1 ✅ | 7 → 1 ✅ | 3 → 1 ✅ | 4 → 1 ✅ |
| KIS08 | – → – | – → – | 135 → 50 | 98 → 30 | 145 → 73 | 100 → 54 |
| KIS09 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS10 | 230 → 174 | 29 → 1 ✅ | – → 9 ✅ | 167 → 4 ✅ | 173 → 8 | 114 → 1 ✅ |
| KIS11 | 1 → 24 ⬇ | 1 → 1 | 1 → 2 ⬇ | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS12 | – → – | – → 191 ✅ | 258 → 187 | 239 → 146 | 132 → 164 ⬇ | 155 → 164 ⬇ |
| KIS13 | – → 229 ✅ | – → 29 ✅ | 155 → 28 | 215 → 36 | – → 44 ✅ | – → 44 ✅ |
| KIS14 | 72 → 17 | 114 → 29 | 110 → 26 | 91 → 20 | 9 → 5 ✅ | 4 → 1 ✅ |
| KIS15 | – → – | – → – | 93 → 76 | 112 → 105 | 18 → 29 ⬇ | 18 → 12 |
| KIS16 | 110 → 139 ⬇ | 90 → 44 | 20 → 1 ✅ | 33 → 1 ✅ | 38 → 1 ✅ | 38 → 1 ✅ |

**Cùng bảng ở mức SỰ KIỆN** (đã tới đúng cảnh, còn cần tua tới đúng frame):
| Câu | h1 (0s) | h2 (50s) | h3 (100s) | h4 (150s) | h5 (200s) | h6 (250s) |
|---|---|---|---|---|---|---|
| KIS01 | – → 269 ✅ | – → – | 238 → – ⬇ | 235 → – ⬇ | 209 → – ⬇ | 157 → 85 |
| KIS02 | 1 → 1 | 1 → 1 | 4 → 5 ⬇ | 3 → 4 ⬇ | 2 → 1 ✅ | 3 → 2 ✅ |
| KIS03 | 33 → 32 | 54 → 28 | 39 → 38 | 31 → 16 | 30 → 10 | 32 → 5 ✅ |
| KIS04 | 217 → 133 | 149 → 86 | 235 → 179 | 208 → 218 ⬇ | 293 → 222 | – → 54 ✅ |
| KIS05 | 61 → 15 | 19 → 5 ✅ | 98 → 7 | 53 → 3 ✅ | 1 → 1 | 4 → 1 ✅ |
| KIS06 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS07 | 27 → 9 | 5 → 3 ✅ | 4 → 1 ✅ | 6 → 1 ✅ | 3 → 1 ✅ | 4 → 1 ✅ |
| KIS08 | – → – | 187 → 103 | 86 → 17 | 45 → 6 | 42 → 5 ✅ | 19 → 5 ✅ |
| KIS09 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS10 | 114 → 89 | 22 → 1 ✅ | 242 → 7 | 82 → 4 ✅ | 91 → 7 | 70 → 1 ✅ |
| KIS11 | 1 → 2 ⬇ | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS12 | 138 → 113 | 33 → 29 | 54 → 48 | 43 → 45 ⬇ | 38 → 43 ⬇ | 27 → 35 ⬇ |
| KIS13 | – → 87 ✅ | 52 → 4 ✅ | 20 → 5 ✅ | 114 → 17 | 256 → 14 | 287 → 22 |
| KIS14 | 48 → 12 | 67 → 22 | 63 → 19 | 58 → 11 | 8 → 5 ✅ | 4 → 1 ✅ |
| KIS15 | – → – | 212 → 198 | 21 → 11 | 57 → 52 | 6 → 8 ⬇ | 11 → 7 |
| KIS16 | 65 → 72 ⬇ | 33 → 27 | 14 → 1 ✅ | 21 → 1 ✅ | 23 → 1 ✅ | 23 → 1 ✅ |

Các **thoái lui** (đáng nêu thẳng): KIS11 h1 1 → 24 và h3 1 → 2; KIS02 h1/h2 1 → 2, **h3 4 → 22, h4 3 → 7**; KIS16 h1 110 → 139; KIS06 (replay) 1 → 2; KIS12 h5–h6 tệ hơn; KIS15 h5 18 → 29.
KIS06 và KIS09 hạng 1 ở mọi mốc cả trước lẫn sau. **8 câu vẫn ngoài top-5 ở mọi mốc** (cả trước lẫn sau): KIS01, KIS03, KIS04, KIS05, KIS08, KIS12, KIS13, KIS15 — đây là phần hệ thống tìm bằng chữ chưa giải được; hướng xử lý: 👍/👎 (cứu KIS05, KIS08, KIS15 trong mô phỏng), dịch tốt hơn, model thứ 3 (mục 10).

### 8.7 Kết quả ÂM — đã đo, tệ hơn, đã tắt
Trên **cả hai bộ** (kết quả đề thi thật, MRR ảnh gốc 0.245 / bộ chỉnh 0.454):

| Tính năng | Đề thi | Bộ chỉnh | Vì sao tệ (giải thích) |
|---|---|---|---|
| **PRF tự động** (kéo điểm về top-k sự kiện đầu bảng) k=3…10, ×0.5…2 | 0.210 – 0.238 (< 0.245) | 0.325 – 0.419 (< 0.454) | Hệ thống gốc chỉ đúng top-1 ở **21%** truy vấn → "mẫu đúng" lấy từ top phần lớn là ảnh **sai** → truy vấn trôi sai hướng (đúng như lý thuyết: PRF chỉ có lợi khi top đầu đủ sạch; relevance feedback do **người** chọn mới tránh được) |
| **Làm mượt theo thời gian** (±1…3, γ 0.3…0.7) | 0.198 – 0.225 | 0.323 – 0.419 | DRES chỉ nhận **đúng frame BTC liệt kê**; trộn điểm với ảnh lân cận làm mất frame chính xác |
| PRF + làm mượt cùng lúc | **0.154** (tệ nhất) | 0.298 | cộng dồn 2 lỗi trên |
| **RRF** thay z-score | 0.227 | 0.440 | nhỉnh hơn nhiễu nhưng kém z-sum |
| **Chỉ DFN** (1 model) | 0.213 | 0.443 | 2 model gộp tốt hơn |
| Chỉ SigLIP2 | 0.248 | 0.437 | ≈ gộp 2 model ở đề thi (0.245); lợi ích của DFN không rõ ở đề thi |
| `query_mode: multi` (chấm từng câu con rồi gộp) | 0.235 | 0.463 | ≈/kém `avg` ở đề thi |
| Không tách câu | 0.235 | 0.447 | ≈ |
| **Chỉ câu tiếng Việt** | 0.217 | **0.492** | ⚠️ **không nhất quán**: tốt hơn gốc ở bộ chỉnh, tệ hơn ở đề thi → không kết luận được |
| Người ×1.0 (một mình) | 0.223 | 0.555 | kéo ảnh vào top-30 nhưng đẩy top-1 xuống (đề thi) — tốt ở bộ chỉnh |
| Giờ "lọc cứng" (chỉ giữ giờ đó) | 0.274 | 0.460 | bằng "+2.0" ở các câu này nhưng rủi ro hơn nếu đọc giờ sai → chọn cộng điểm |

Ghi nhận rút ra: **người dùng ở trong vòng lặp (👍/👎) là hợp lý hơn phản hồi tự động**; làm mượt/PRF tự động không phù hợp với bài toán KIS chấm theo frame chính xác.

### 8.8 Chạy lại log thi (replay) — kết quả HỖN HỢP
Nguồn: `bench/colab_20261203/replay_results.csv` (`bench/replay_log.py`). Chạy lại **đúng các câu đội đã gõ lúc thi** (133 lần tìm) trên hệ thống mới, dùng nguyên câu tiếng Anh đã ghi (không dịch lại).
Cột "điểm" = điểm ước lượng nếu nộp ngay khi ảnh đúng vào top-5 (+ độ trễ chọn ảnh 28 s), theo công thức mục 1.1.
⚠️ **Cấu hình replay là ô ảnh = 1.0 và giờ = +1.0** (chưa phải cấu hình chốt 0.5 / 2.0, và chưa có số người / người) — chạy trước khi ablation chọn trọng số.
| Câu | Số lần tìm lúc thi | GỐC (lúc thi) | + ô ảnh (1.0) | + giờ (1.0) | + ô ảnh + giờ |
|---|---|---|---|---|---|
| KIS01 | 4 | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ |
| KIS02 | 6 | ảnh 1 / sk 1 / 927đ | ảnh 2 / sk 1 / 927đ | ảnh 1 / sk 1 / 927đ | ảnh 2 / sk 1 / 927đ |
| KIS03 | 8 | ảnh – / sk 18 / 0đ | ảnh – / sk 1 / 0đ | ảnh 30 / sk 9 / 0đ | ảnh 28 / sk 1 / 0đ |
| KIS04 | 12 | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ | ảnh – / sk – / 0đ |
| KIS05 | 6 | ảnh 27 / sk 1 / 0đ | ảnh – / sk 1 / 0đ | ảnh 27 / sk 1 / 0đ | ảnh – / sk 1 / 0đ |
| KIS06 | 2 | ảnh 1 / sk 1 / 931đ | ảnh 2 / sk 2 / 931đ | ảnh 1 / sk 1 / 931đ | ảnh 2 / sk 2 / 931đ |
| KIS07 | 6 | ảnh 5 / sk 5 / 823đ | ảnh 5 / sk 5 / 823đ | ảnh 5 / sk 5 / 823đ | ảnh 5 / sk 5 / 823đ |
| KIS08 | 9 | ảnh 30 / sk 12 / 0đ | ảnh – / sk – / 0đ | ảnh 30 / sk 12 / 0đ | ảnh – / sk – / 0đ |
| KIS09 | 3 | ảnh 1 / sk 1 / 902đ | ảnh 1 / sk 1 / 902đ | ảnh 1 / sk 1 / 902đ | ảnh 1 / sk 1 / 902đ |
| KIS10 | 9 | ảnh 1 / sk 1 / 835đ | ảnh 1 / sk 1 / 837đ | ảnh 1 / sk 1 / 835đ | ảnh 1 / sk 1 / 837đ |
| KIS11 | 7 | ảnh 1 / sk 1 / 933đ | ảnh – / sk 5 / 0đ | ảnh 1 / sk 1 / 933đ | ảnh – / sk 5 / 0đ |
| KIS12 | 3 | ảnh – / sk – / 0đ | ảnh – / sk 27 / 0đ | ảnh – / sk – / 0đ | ảnh – / sk 27 / 0đ |
| KIS13 | 11 | ảnh – / sk 5 / 0đ | ảnh – / sk 1 / 0đ | ảnh – / sk 5 / 0đ | ảnh – / sk 1 / 0đ |
| KIS14 | 4 | ảnh – / sk – / 0đ | ảnh 10 / sk 10 / 0đ | ảnh – / sk – / 0đ | ảnh 10 / sk 10 / 0đ |
| KIS15 | 6 | ảnh – / sk 11 / 0đ | ảnh – / sk 8 / 0đ | ảnh – / sk 11 / 0đ | ảnh – / sk 8 / 0đ |
| KIS16 | 10 | ảnh – / sk 13 / 0đ | ảnh 1 / sk 1 / 928đ | ảnh – / sk 13 / 0đ | ảnh 1 / sk 1 / 928đ |

Tổng điểm ước lượng 16 câu: + giờ từ câu: 5351; + ô ảnh: 5348; + ô ảnh + giờ: 5348; GỐC (lúc thi): 5351 → **gần như không đổi** (ô ảnh +928 ở KIS16 nhưng −933 ở KIS11 vì KIS11 từ hạng 1 xuống ngoài top-5).
- ✅ Ở mức **sự kiện**, ô ảnh tốt hơn nhiều: KIS03 18 → 1, KIS13 5 → 1, KIS15 11 → 8, KIS12 – → 27, KIS14 – → ảnh hạng 10.
- ❌ **Thoái lui**: KIS11 (test card: ảnh hạng 1 → không thấy ở mức ảnh, sự kiện hạng 5 → mất ~933 điểm ước lượng), KIS06 (1 → 2), KIS08 (ảnh hạng 30 → không thấy), KIS02 (1 → 2).
- ✅ KIS16: không thấy → hạng 1 lúc **14 s** (đáng ~928 điểm).
- Replay chưa được chạy với **cấu hình chốt** → ⏳ mục 11.5.

### 8.9 Mô phỏng 👍 (relevance feedback) — mới chỉ mô phỏng
Nguồn: `python bench/rf_sim.py` (cần index + text_cache). **Giả định:** với mỗi truy vấn chưa có ảnh đúng ở top-5, nếu trong **20 sự kiện đầu** có ảnh *cùng cảnh* với đáp án
(cùng video, cách ≤ 120 frame), người dùng bấm 👍 ảnh đó **1 lần**; điểm mới = điểm cũ + β × độ giống ảnh đó. Nền = cấu hình chốt. Trong 96 truy vấn: **61 chưa có ảnh đúng ở top-5**, trong đó **34** có ảnh cùng cảnh để bấm.

| | Hiện tại | β = 0.5 | β = 1 | **β = 2** | Chỉ "tìm ảnh giống" (nút cũ) |
|---|---|---|---|---|---|
| top-5 (đề thi) | 0.36 | 0.43 | 0.45 | **0.52** | 0.49 |
| top-10 (đề thi) | 0.41 | 0.45 | 0.51 | **0.58** | 0.57 |
| MRR (đề thi) | 0.333 | 0.365 | 0.388 | **0.409** | 0.405 |
| MRR (bộ chỉnh 24 câu) | 0.629 | 0.632 | 0.637 | 0.651 | 0.656 |
| Số câu vào top-5 ở ≥ 1 mốc | 8/16 | | 10/16 | **11/16** | |

Câu được cứu thêm (β=2): KIS05 (từ giây 50), KIS08 (giây 100), KIS15 (giây 250); KIS07, KIS14 sớm hơn. Đổi "cùng cảnh" thành ±60 frame: top-5 gần như không đổi (β=2: 0.51).
⚠️ **Giới hạn quan trọng:** mô phỏng giả định người nhận ra đúng cảnh → **đây là trần lạc quan**. Nếu 👍 nhầm cảnh sai, kết quả bị kéo lệch (vì vậy có 👎 + nút xoá). Nút cũ "🧲 Tìm ảnh giống" cũng gần bằng (top-5 0.49) → bài học thêm: **lúc thi đội không tận dụng tính năng có sẵn này**. Trọng số đang bật trong app: `feedback_weight: 1.5` (nằm giữa β=1 và β=2). Đo trên người thật: chưa làm (mục 9).
Tài liệu tham khảo: Ma & Ngo, ICMR'25 (16/17 câu lên hạng 1 sau 3 vòng phản hồi), PicHunter, SOMHunter, Exquisitor.

### 8.10 Thời gian chạy (ms/truy vấn, CPU Colab, từ benchmark)
Gốc (2 model, đã có vector chữ) ~4–8 ms · + ô ảnh ~32–41 ms (và +~350 MB RAM: 2 model × 40.000 ô) · + người khớp mô tả **~2.600 ms** (tính điểm trên 12.653 người; nặng nhất, cân nhắc khi dùng trực tiếp lúc thi) ·
PRF/làm mượt ~5–19 ms. (Dòng GỐC đầu mỗi bảng có số ms rất lớn do khởi động model.) Dịch offline: ~vài trăm ms/câu (đo ở benchmark `[dịch]`).

### 8.11 Bộ test tự động
`python -m pytest tests -q` → **107 passed** (chain, guard QA, trùng nghĩa QA, `refine`/`feedback_scores`, giờ/ô ảnh/thuật ngữ dịch/`repair_glossary`, ablation, analyze_log, người, router).

### 8.12 Router (03/12 khuya) — trọng số theo câu và luật mức 0
Chi tiết, bảng đầy đủ và các lưu ý: `docs/doi_chieu_bai_giang.md` mục 3.2 và 3.5. Số chính:
- **Trọng số ô ảnh theo từng câu** (`bench/router_probe.py`, MRR mức ảnh): cấu hình chốt 0.629 (chỉnh) / 0.333 (đề thi) · **trần trên** (mỗi câu tự chọn trọng số tốt nhất, phải biết đáp án) 0.684 / 0.386 · luật "câu < 8 từ thì tắt ô" 0.629 / 0.346.
  Bộ chỉnh không có câu ngắn nên không kiểm được luật → **không đưa vào hệ thống**. Lợi tối đa của việc chỉnh trọng số theo câu chỉ khoảng +0.05 MRR.
- **Luật mức 0** (`bench/router_eval.py`): chuỗi 4/4, ảnh đầu/cuối 3/3 (đúng chiều), phủ định 1/1, 0 báo thừa (16 câu đề thi; luật viết sau khi đọc câu → kiểm luật, không phải độ tổng quát).
- **Nút "Đầu/Cuối đoạn khớp" cho 3 câu đầu/cuối**: ảnh đáp án đúng 3/7 → 6/7 mốc gợi ý (độ rộng 1.0 mặc định; ≥ 1.5 tệ hơn). 3 câu, không độc lập; KIS08 vẫn lệch +28 frame.
- **Lọc "👤 Số người 1-2" cho KIS03** ("1 mình"): giữ cả 32 ảnh đáp án (máy đếm 1 người ở 31 ảnh, 2 người ở 1 ảnh); hạng ảnh đúng 95 → 77 ở h6 (h2 38→37, h3 201→160, h4 148→134) — cải thiện nhỏ.
- **Chuỗi**: đã đo ở 11.8 — không chứng minh được có lợi (ATLAS MRR sự kiện 0.553 vs 0.518 nhờ 1 câu, tệ đi ở KIS03; mức ảnh không khác).

---

## 9. Đã cài đặt nhưng CHƯA có số đo thật

| Hạng mục | Tình trạng | Ghi chú |
|---|---|---|
| **Kiểm chứng top-N bằng VLM** (`--vlm-rerank`, nút ✅ trong app) | ❌ đã đo, tệ hơn | Cell 7e: MRR sự kiện 0.396 → 0.376, 21.8 s/câu (mục 11.3). |
| **Tìm chuỗi ATLAS bằng model thật** (`--chain bench/chain_set.jsonl`) | ✅ đã đo (4 chuỗi) | Cell 7e: R@1 0.50 → 1.00 (mục 11.4). Lúc thi dùng 0 lần. Đo trên 4 câu "sau đó" của đề BTC (11.8): không rõ lợi. |
| **QA bằng VLM thật** (cell 7b: `qa_bench.py --vlm`) | 🟡 | Độ chính xác Qwen2.5-VL-3B trên 36 câu QA **chưa bao giờ đo**; luật "lấy số lớn hơn giữa YOLO và VLM" là phỏng đoán chưa đo. Lúc thi QA 6/6 đúng nhưng chủ yếu nhờ người. |
| **Đếm người bản mới (det_v2)** cho toàn bộ 5.000 ảnh | ✅ | Xong (20/22 ảnh đếm đúng, 11.1); đã chép về máy và chạy lại ablation: xếp hạng gần như không đổi (11.6). |
| **EDA (khám phá dữ liệu) trên 3 batch thật** (cell 7b `explore.py`) | 🟡 | Chỉ có báo cáo cho Batch3 với model nhỏ (`docs/eda_batch3.html`). |
| **Vá lỗi dịch** (`repair_glossary`, `chai`, `tóc xoăn`) | ✅ đã đo | Đề thi MRR 0.333 → 0.354, h1 0.170 → 0.232 (mục 11.2). |
| **Replay log thi với cấu hình chốt** | 🟡 | Replay v2 (bản dịch mới) vẫn dùng ô ảnh 1.0/giờ 1.0; tổng điểm không đổi (mục 11.5). |
| **👍/👎, "➕ Gợi ý mới", "⭐ Ổn định", phím L/K trên người thật** | 🟡 | Mới smoke test trên index giả; chưa mở trên Colab với model thật; chưa thi thử có bấm giờ. |
| **Phản hồi 👍/👎 trong tìm chuỗi (ATLAS)** | ⚠️ giới hạn | 👍/👎 chỉ áp dụng cho tìm **1 câu**; đường tìm chuỗi bỏ qua. |
| **Thi thử lại có bấm giờ** (3–4 câu, so với log lúc thi) | ❌ chưa làm | Cách duy nhất đo lợi ích UI (tua frame, ổn định…). |
| **MetaCLIP 2 / model thứ 3**, ô ảnh nhỏ hơn (3×3), YOLOE, jina-reranker, VisRet, Long-CLIP | ❌ chưa thử | Chỉ là hướng phát triển (mục 10). |

---

## 10. Hướng phát triển (đề xuất, có bằng chứng)

Nguồn đầy đủ (cơ chế, cách đo, công sức, tài liệu tham khảo): `docs/de_xuat_nang_cap.md`, `docs/nghien_cuu_toi_uu.md`.

| # | Hướng | Nhóm hạng nhắm tới | Bằng chứng | Trạng thái |
|---|---|---|---|---|
| 1 | 👍/👎 relevance feedback do người chọn | 11–300 | Mô phỏng: top-5 36% → 52% | **Đã cài**, chưa đo người thật |
| 2 | Dịch Việt→Anh tốt hơn (VinAI vi2en / NLLB; mở rộng bảng thuật ngữ; gộp 2 bản dịch) | 51–>300 | Offline sai: "dứa"→"batteries", "thớt"→"plying boards", "máy nướng bánh mì"→"carster", "chai"→"bttle", "tóc xoăn"→"har" | Vá glossary **đã cài, đo: MRR 0.333 → 0.354** (11.2); model mới chưa thử |
| 3 | ~~Kiểm chứng VLM top-10~~ → nếu làm lại: jina-reranker-m0 | 2–10 | 11 truy vấn ở hạng 2–10 | ❌ VLM đo tệ hơn (0.396 → 0.376, 22 s/câu, 11.3) |
| 4 | Tìm chuỗi "A rồi B" tự tách từ câu có "sau đó" | 11–300 | 4/16 câu; ATLAS 4/4 chuỗi tự gán hạng 1 (11.4) | Router mức 0 đã tách câu (8.12); **đo trên đề BTC (11.8): không chứng minh được có lợi** |
| 5 | Đếm người lại (det_v2) | số người | 20/22 vs 16/22 ảnh | ✅ xong; xếp hạng gần như không đổi (11.1, 11.6) |
| 6 | Tăng tốc thao tác UI: ô gợi ý mới, "ổn định – nên nộp", phím tắt | thời gian nộp | KIS02 hạng 1 từ giây 15 mà không nộp | **Đã cài**, chưa đo |
| 7 | Ô ảnh nhỏ hơn (3×3 / 2 tỉ lệ) | 51–300 | ô ảnh là cải tiến lớn nhất; KIS13 hạng 44, KIS15 hạng 12 | Tương lai |
| 8 | Model thứ 3 đa ngôn ngữ (MetaCLIP 2 worldwide / Perception Encoder) | > 300 | 18 truy vấn không thấy; bỏ phụ thuộc dịch | Tương lai |
| 9 | Câu dài >64 token (Long-CLIP/FG-CLIP), phủ định (NegBench), học trọng số theo câu, sinh ảnh từ câu (VisRet), fine-tune | — | 6/16 câu bị cắt; 2/16 phủ định | Chỉ trình bày |
| 10 | **Bộ điều phối (router)**: đọc câu → kế hoạch (giờ, số người, phủ định, "sau đó", ảnh đầu/cuối, tên riêng) → gợi ý/hành động; người vẫn nộp. Mức 0 bằng luật; mức 1 dùng Qwen2.5-VL-3B điền JSON | tùy câu | Đo trọng số ô ảnh theo từng câu (đề thi): trần trên MRR 0.333 → 0.386; luật "câu < 8 từ tắt ô" chỉ 0.346, chưa kiểm được trên bộ chỉnh → **không làm**. Lợi chính nằm ở **hành động** (chuỗi, đầu/cuối: KIS08/13/15) | **Mức 0 đã làm** (mục 7, 8.12); chuỗi ⏳ (11.8); mức 1 chưa làm — `docs/doi_chieu_bai_giang.md` mục 3, `bench/router_probe.py`, `bench/router_eval.py` |

Đối chiếu với **bài giảng môn học** (11 file slide; 54 kỹ thuật: ✅ 29 đã áp dụng, 🟡 7 một phần, ➕ 9 áp dụng được, ❌ 9 không hợp; kèm số trang slide và các điểm nên nói khi thuyết trình): `docs/doi_chieu_bai_giang.md`.

**Không làm (đã cân nhắc, có lý do):** ASR (dữ liệu là ảnh tĩnh), OCR (4/16 câu nhắc chữ, 3 câu đã làm được; chữ qua camera mắt cá rất nhỏ), Milvus/Elasticsearch/FastAPI từ hệ AIC (5.000 ảnh tìm bằng numpy ~1 ms), fine-tune (không đủ dữ liệu/thời gian), "đồng hồ điểm" và đo điểm kỳ vọng (bảng thi đã hiện điểm).

---

## 11. ⏳ Đang chạy / chờ kết quả — nơi bổ sung số mới

**Lượt Colab gộp "cell 7e"** (đã thêm vào `colab_build_index.ipynb`, ~60–90 phút) — **✅ đã chạy xong 03/12**. File kết quả đã chép về `bench/colab_20261203_v2/` (trừ embedding người > 10 MB, xem 11.1); chữ in ra của cell đọc thẳng từ notebook trên Drive. Điều kiện: upload `dres_retrieval.zip` mới (file `E:\HK5\IR\doan\dres_retrieval.zip`, đã đóng gói lại ngày 03/12, 42 file, ~160 KB) lên `MyDrive/dres/`.
Cell làm 3 việc: (A) đếm người lại det_v2 (tiếp tục nếu cell 4b dở); (B) mã hoá lại câu dịch mới → `text_cache_v2.npz` + đo `--vlm-rerank 10` và `--chain bench/chain_set.jsonl` trên đề thi thật; (C) replay log thi.
File sẽ nằm trên Drive: `bench_all_v2.csv`, `bench_official_v2.csv`, `bench_official_v2_snapshot.json`, `bench_official_v2_chain.csv`, `text_cache_v2.npz`, `replay_results_v2.csv` (+ chữ in ra ở cell).

> **Khi có kết quả:** dán số vào các bảng dưới đây, đổi ⏳ thành ✅/❌, thêm 1 dòng ở mục 15.

### 11.1 Đếm người det_v2 ✅ (xong 5.000/5.000)
- Số người phát hiện: **12.653 → 13.028**; ảnh có người: 3.757 → 3.769. 343 ảnh tăng số người (trung bình +1,09), **không ảnh nào giảm**.
- So với đếm bằng mắt (`bench/count_gt.jsonl`, 22 ảnh): **16/22 → 20/22 đúng**, sai số trung bình 0,27 → 0,09 người/ảnh.
- Embedding người đã dựng lại trên Drive (13.028 người). `people_v2.csv` (bảng số người mới) đã chép về `bench/colab_20261203_v2/`.
- ✅ Index người mới (13.028 người, `emb_*.npy`, `people.csv`, `objects.csv`) đã chép vào `index/people/` trên máy (03/12 tối) và đã chạy lại ablation (11.6). Nhóm khác muốn dùng: tải thư mục `MyDrive/dres/index/people/` (file > 10 MB nên phải tải tay) về `index/people/` của repo.

### 11.2 Dịch mới (#2) ✅ có lợi
27/120 câu dịch tự động thay đổi (thêm thuật ngữ glossary: *cutting board*, *toaster*, *curly hair*, …). Đo trên máy, **cùng index người cũ**, `bench/ablation.py` (`bench/colab_20261203_v2/ablation_v2_translation.csv`), không cần GPU:
```powershell
python bench/ablation.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
```

| Cấu hình (đề thi = 96 truy vấn) | Dịch cũ (opus-mt) | Dịch mới (+repair_glossary) |
|---|---|---|
| GỐC — MRR ảnh | 0.245 | 0.245 (không đổi) |
| Chỉ ô ảnh x0.5 — MRR ảnh / MRR h1 | 0.295 / 0.171 | 0.323 / 0.234 |
| **Cấu hình chốt** (ô .5, giờ 2, số người 1, người .25) — MRR ảnh | 0.333 | **0.354** |
| Cấu hình chốt — R@1 / R@10 / R@30 | 0.29 / 0.41 / 0.53 | 0.31 / 0.43 / 0.54 |
| Cấu hình chốt — MRR h1 / h6 | 0.170 / 0.468 | **0.232** / 0.468 |
| Cấu hình chốt — MRR bộ chỉnh (24 câu) | 0.629 | 0.591 ⚠️ |
| Không dùng người (ô .5, giờ 2, số người 1) — MRR bộ chỉnh / đề thi | 0.627 / 0.320 | **0.632 / 0.353** |

Thay đổi theo từng truy vấn (cấu hình chốt): **KIS16 h1 139 → 1, h2 44 → 1** (lỗi "trái thơm/dứa" đã vá); KIS10 h3 9 → 4; KIS11 h3 2 → 1 / h4 1 → 2; KIS03 h6 95 → 89; **KIS13 tệ hơn** (h6 44 → 84).
Kết luận: bản dịch mới chủ yếu **sửa điểm yếu ở gợi ý đầu** (h1 0.170 → 0.232, mục 14 ý 10); ở h6 không đổi. Bộ chỉnh tụt khi giữ người x0.25 → dấu hiệu nên bỏ trọng số người (chờ 11.6).
Chưa thử model dịch khác. Lưu ý: `src/translate.py` chỉ nạp được model họ Marian; `vinai/vinai-translate-vi2en-v2` (MBart) cần viết thêm đoạn nạp (đổi dòng config thôi là **chưa đủ** — ghi chú cũ trong `config.yaml` đã sửa).

### 11.3 Kiểm chứng VLM top-10 (#3) ❌ không dùng
Nguồn: `bench_official_v2.csv` (dòng GỐC) + dòng in `GỐC + VLM top-10` (Qwen2.5-VL, T4).

| | GỐC (config Colab) | + VLM top-10 |
|---|---|---|
| SK R@1 / R@5 / R@10 / MRR | 0.33 / 0.46 / 0.57 / **0.396** | 0.26 / 0.50 / 0.57 / **0.376** |
| Giây / câu | < 0.2 | **21.8** |
| Truy vấn có SK trong top-10 (55) | – | 16 lên hạng, 18 xuống, 21 giữ nguyên; **4 lên hạng 1, 11 mất hạng 1** |

Kết luận: VLM 3B xếp lại **tệ hơn** và quá chậm (22 s ≈ 7% thời gian KIS mỗi lần bấm). Không bật mặc định; nút ✅ trong app giữ lại chỉ như công cụ tham khảo. Nếu muốn thử tiếp: reranker chuyên dụng (jina-reranker-m0) thay vì VLM sinh chữ.

### 11.4 Tìm chuỗi ATLAS (#4) ✅ có lợi (mẫu nhỏ)
Nguồn: `bench_official_v2_chain.csv`, 4 chuỗi tự gán (`bench/chain_set.jsonl`).

| | Chỉ sự kiện cuối | ATLAS α=0.01 | ATLAS α=0.05 |
|---|---|---|---|
| R@1 / R@5 / MRR | 0.50 / 0.75 / 0.661 | **1.00 / 1.00 / 1.000** | **1.00 / 1.00 / 1.000** |

Từng chuỗi (hạng sự kiện cuối → hạng chuỗi ATLAS): `chain_qr_headcam` **7 → 1**, `chain_face_testcard` 2 → 1, `chain_tray_tree` 1 → 1, `chain_crouch_trash` 1 → 1.
Lưu ý: chỉ 4 chuỗi tự gán → bằng chứng yếu, nhưng không chuỗi nào tệ đi → đủ lý do để giữ nút "🔗 Tìm chuỗi theo gợi ý" (router, 8.12). Đo trên 4 câu "sau đó" của đề BTC: mục 11.8.

### 11.5 Replay log thi (bản dịch mới) ✅ không đổi
Nguồn: `replay_results_v2.csv` (vẫn dùng biến thể ô ảnh 1.0 / giờ 1.0 như 8.8, **không phải cấu hình chốt**). Kiểm tra GỐC: trùng 100% top-30 với lúc thi (106 lần tìm).

| Biến thể | Câu có ảnh đúng top-5 kịp giờ | Điểm KIS ước lượng |
|---|---|---|
| GỐC (lúc thi) | 6 | 5.351 |
| + ô ảnh | 6 | 5.348 |
| + giờ từ câu | 6 | 5.351 |
| + ô ảnh + giờ | 6 | 5.348 |

Gần như trùng bản v1 (khác duy nhất: KIS16 GỐC hạng sự kiện 13 → 14). Ô ảnh vẫn đổi KIS11 (1 → ngoài top-30) lấy KIS16 (ngoài → 1) và KIS14 (→ 10). Replay chỉ phát lại **đúng câu đã gõ lúc thi**, nên không đo được lợi ích bản dịch/ô ảnh ở các câu khác.

### 11.6 Chốt lại cấu hình (sau 11.1 + 11.2) ✅ đã đo — đã tắt trọng số người
Đã chạy `bench/ablation.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz` với **index người mới (13.028 người)**: `bench/colab_20261203_v2/ablation_v2_people.csv`. Bảng dưới đo riêng các giá trị `person_weight` (ô 0.5, giờ 2.0, số người 1.0 cố định), bản dịch mới:

| `person_weight` | MRR bộ chỉnh (24 câu) | MRR đề thi | R@1 / R@10 / R@30 | MRR h1 / h6 |
|---|---|---|---|---|
| **0 (tắt)** | **0.632** | 0.353 | 0.31 / 0.42 / 0.52 | 0.234 / **0.478** |
| 0.25 (đang bật) | 0.591 | **0.354** | 0.31 / 0.43 / 0.53 | 0.232 / 0.468 |
| 0.5 | 0.584 | 0.357 | 0.31 / 0.42 / 0.52 | 0.230 / 0.468 |
| 1.0 | 0.590 | 0.337 | 0.28 / 0.42 / 0.54 | 0.189 / 0.457 |

- **Index người mới gần như không đổi số xếp hạng** (cấu hình đang chốt: đề thi 0.354 → 0.354; bộ chỉnh 0.591 → 0.591). Cải thiện đếm người (20/22) có ích ở nhãn "N👤" và bộ lọc số người trong app hơn là ở thứ hạng.
- Trọng số người **không giúp trên đề thi** (0.353 → 0.354, nằm trong nhiễu) và **làm tệ bộ chỉnh 0.04** → **đã đổi `person_weight: 0.25 → 0`** (03/12 đêm; đơn giản hơn, ít rủi ro hơn). Giá trị 1.0 còn tệ đi rõ (R@1 0.31 → 0.28, h1 0.234 → 0.189).
- Các tham số còn lại giữ nguyên: ô ảnh 0.5, giờ 2.0 (giờ 1.0 hay 2.0 chênh < 0.003), `count_prior` 1.0 (chênh ≤ 0.001).
- **Đã đổi `config.yaml` → `person_weight: 0`** theo ý người phụ trách. Đây là quyết định **đơn giản hóa, không phải tăng điểm** (đề thi hòa 0.353 vs 0.354; bộ chỉnh +0.04). Chỉ tắt việc cộng điểm người vào xếp hạng; tab Người, lọc số người và nhãn "N👤" vẫn dùng index người. Cấu hình chốt khi trình bày: ô ảnh 0.5 + giờ 2.0 + số người 1.0 → đề thi MRR **0.353** (bản dịch mới).

### 11.7 Thử UI mới trên Colab thật (cell 6) ⏳
- [ ] 👍/👎 (nút và phím L/K) làm đổi thứ hạng đúng như kỳ vọng; "Xoá hết"; bấm ảnh trong khung "Đã 👍/👎" để gỡ.
- [ ] "➕ Gợi ý MỚI": dán gợi ý, Enter → câu được nối và tìm lại.
- [ ] "⭐ Ổn định" xuất hiện sau 2 lần tìm cùng ảnh hạng 1.
- [ ] Tua frame (thanh trượt, nút ±, ← →, nhảy đầu/cuối đoạn).
- [ ] Thi thử có bấm giờ 3–4 câu (từ `bench/kis_official.jsonl`), so thời gian nộp với log lúc thi.
- [ ] Router: dán câu KIS01 (có "Sau đó") → dòng trạng thái hiện gợi ý chuỗi; bấm "🔗 Tìm chuỗi theo gợi ý" → ô truy vấn còn sự kiện 1, ô "SAU đó" có "sau đó, …", kết quả là chuỗi; dán câu KIS13 → có gợi ý "Cuối đoạn khớp".
- Ghi chú phát hiện: _(chưa có)_

### 11.8 Router: đo chuỗi do router tách ✅ đã đo — **không chứng minh được có lợi**
Cell 7f bước B (`bench/router_chain_eval.py`, kết quả `bench/colab_20261203_v2/router_chain_v2.csv`, ~5 phút T4). Router nhận **11/96 truy vấn** là chuỗi = 4 câu KIS01/03/05/16 ở các mốc gợi ý đã lộ "sau đó". So 3 cách trên **cùng đường chạy của app** (điểm chữ + cộng giờ, không cộng người):
nguyên câu (như lúc thi) · ATLAS α=0.01 / 0.05 trên các sự kiện router tách ra. Đáp án BTC chỉ là 1 ảnh nên tiêu chí = "chuỗi đầu tiên có sự kiện bất kỳ trúng đáp án".

| Mức SỰ KIỆN (±30 frame) | R@1 | R@5 | MRR |
|---|---|---|---|
| Nguyên câu (lúc thi) | 0.45 (5/11) | **0.64** (7/11) | 0.518 |
| Tìm riêng từng sự kiện, lấy sự kiện tốt nhất (cận trên, phải biết sự kiện nào đúng) | 0.36 | 0.73 | 0.481 |
| ATLAS α=0.01 / 0.05 | **0.55** (6/11) | 0.55 | **0.553** / 0.552 |

Mức ẢNH (đúng frame BTC liệt kê): nguyên câu, ATLAS đều R@1 = 0.27 (3/11) — **chỉ là KIS16 ×3** (mọi cách đều hạng 1); KIS01, KIS03, KIS05 không cách nào đưa đúng frame vào top-50 chuỗi.

Theo từng câu (hạng sự kiện, nguyên câu → ATLAS 0.01):
| Câu | Kết quả |
|---|---|
| KIS16 (h4–h6) | 1 → 1 (hòa) |
| KIS05 h4 | **5 → 1** (ATLAS trúng ở sự kiện 3); h5, h6: 1 → 1; h3: 11 → 12 |
| KIS03 h5 / h6 | 7 → **không có chuỗi**, 4 → **không có chuỗi** (ATLAS tệ đi) |
| KIS01 h6 | 92 → không có chuỗi (cả hai đều không tìm ra) |

**Kết luận (đọc cẩn thận):**
- ATLAS có MRR sự kiện nhỉnh hơn (0.553 vs 0.518) **chỉ nhờ 1 câu** (KIS05 h4: 5 → 1); nó **tệ đi ở KIS03** (đang ở hạng 4–7 thì mất hẳn) vì chuỗi đòi cả 2 sự kiện cùng khớp mà sự kiện thứ 2 ("người phụ nữ vào phụ giúp", hạng riêng 59–105) yếu → chuỗi không dựng được. R@5 còn thấp hơn (0.55 vs 0.64).
- Ở mức ảnh (cái DRES chấm) **không khác gì**. Cỡ mẫu = 4 câu → không rút ra "chuỗi tốt hơn" hay "tệ hơn", chỉ rút ra: **không có bằng chứng bật chuỗi tự động**.
- Cách dùng đúng của nút "🔗": **chạy thêm** bên cạnh tìm thường (người xem cả hai), không thay thế. Đúng với thiết kế router (chỉ gợi ý, không đổi kết quả tìm thường).
- Số này khác 11.4 (4 chuỗi tự gán, ATLAS R@1 0.50 → 1.00) vì 11.4 có nhãn đáp án cho **từng** sự kiện; ở đây chỉ biết 1 đáp án chung. Hai bộ không mâu thuẫn nhưng không thay thế nhau.
- Phát hiện nhỏ: log Colab có cảnh báo `max_new_tokens/max_length` của opus-mt (vô hại).

### 11.9 Số đo bổ sung cho báo cáo: RBP, nDCG@10, độ trễ ✅ (chạy trên máy, không GPU)
`bench/report_metrics.py` → `bench/colab_20261203_v2/report_metrics.csv`. Theo Buổi 6 (IR Evaluation): ngoài R@k/MRR, thêm **RBP** (rank-biased precision, Moffat & Zobel 2008; p = 0.5 ≈ người chỉ nhìn vài ảnh đầu, p = 0.8 ≈ lướt ~5 ảnh — tính MỌI ảnh đúng, không chỉ ảnh đầu), **nDCG@10** nhị phân, và **độ trễ chấm + xếp hạng** 1 truy vấn trên CPU laptop (sau khi đã mã hoá câu).

| Bộ | Cấu hình | MRR | R@1 | R@10 | R@30 | RBP p=.5 | RBP p=.8 | nDCG@10 | p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Đề thi (96) | GỐC (chỉ CLIP gộp 2 model) | 0.245 | 0.21 | 0.32 | 0.40 | 0.145 | 0.106 | 0.219 | 0.3 / 1.0 |
| Đề thi (96) | **Chốt** (ô ảnh .5 + giờ 2 + số người 1) | **0.353** | **0.31** | **0.42** | **0.52** | **0.206** | **0.127** | **0.326** | 0.2 / 0.7 |
| Bộ chỉnh (24) | GỐC | 0.459 | | | | 0.255 | | 0.462 | |
| Bộ chỉnh (24) | **Chốt** | **0.632** | | | | **0.333** | | **0.595** | |

- Mọi thước đo cùng chiều: cấu hình chốt hơn GỐC ở cả "ảnh đúng đầu tiên" (MRR) lẫn "nhiều ảnh đúng ở đầu" (RBP, nDCG) → cải tiến không phải do may ở 1 ảnh.
- Độ trễ phần chấm/xếp hạng < 1 ms trên 5.000 ảnh (matrix-vector numpy) — thời gian thật bị chi phối bởi mã hoá câu (GPU T4, cột "ms/truy vấn" của benchmark Colab) và dịch, không phải tìm kiếm.

### 11.10 UI: dải thời gian kết quả theo giờ ✅ (đã cài, chưa bấm thật trên Colab)
`src/timeline.py` + ô "🕒 Kết quả nằm ở giờ nào" ngay dưới gallery (`app.py`). Mỗi giờ 1 hàng, mỗi ảnh trong top-60 là 1 chấm đặt theo vị trí frame trong giờ (đỏ = hạng 1–10, cam = 11–30, xanh = sau 30), rê chuột thấy tên ảnh; bên phải ghi số ảnh top rơi vào giờ đó. Cập nhật sau mọi lượt tìm (cả "Tìm EN", "➕ Gợi ý mới", "🔗", kiểm chứng VLM, "Tìm ảnh giống"). **Chỉ hiển thị, không đổi xếp hạng** → không ảnh hưởng mọi số đo ở trên.
- Lý do: lifelog là dữ liệu theo thời gian — nhìn 1 lần thấy kết quả **dồn vào khúc nào** (vd KIS05 h6: 20/60 ảnh top nằm ở giờ 13) để bấm vào khúc đó trước, thay vì đọc lần lượt 60 ảnh.
- 5 test (`tests/test_timeline.py`); tổng test hiện 112 (gồm router).

### 11.11 Gộp sự kiện theo NỘI DUNG ảnh ❌ không hơn cách đang dùng → không bật
`bench/scene_eval.py` → `bench/colab_20261203_v2/scene_eval.csv`. Ý tưởng Buổi 5 (phân đoạn sự kiện lifelog): cắt cảnh khi cosine embedding (trung bình SigLIP2 + DFN) giữa 2 ảnh liên tiếp tụt dưới ngưỡng, rồi mỗi cảnh chỉ hiện 1 ảnh. So với cách đang dùng (gộp ảnh cách nhau ≤ 30 frame). Tiêu chí trúng **cố định** cho mọi cách: ảnh đại diện cách đáp án ≤ 30 frame.

| Cách gộp (cấu hình chốt) | Đề thi R@5 | R@10 | R@30 | MRR | Bộ chỉnh MRR |
|---|---|---|---|---|---|
| Không gộp | 0.42 | 0.53 | 0.69 | 0.403 | 0.705 |
| **±30 frame (đang dùng)** | 0.46 | **0.58** | 0.70 | **0.415** | 0.725 |
| Cảnh nội dung, ngưỡng p10 (516 cảnh, TB 9,7 ảnh/cảnh) | 0.46 | 0.56 | 0.71 | 0.409 | 0.725 |
| Cảnh p10 + ±30 | 0.47 | 0.57 | **0.72** | 0.414 | 0.726 |
| Cảnh nội dung p25 / p50 | 0.46 / 0.44 | 0.56 / 0.55 | 0.69 / 0.70 | 0.408 / 0.407 | 0.723 / 0.723 |

- Gộp sự kiện **có ích** (không gộp → ±30: R@10 0.53 → 0.58) — số này dùng được cho báo cáo.
- Gộp theo nội dung **không hơn** ±30 (chênh ≤ 1 câu/96). Lý do: ảnh liên tiếp rất giống nhau (cosine trung vị 0.980, p10 0.948), khoảng frame giữa 2 ảnh trung vị 7 → ±30 frame đã ≈ "cùng cảnh". Có cảnh dài tới 341 ảnh (ngồi lâu 1 chỗ) → gộp theo nội dung che mất ảnh khác trong cảnh dài.
- Lưu ý công bằng: tiêu chí trúng dùng ±30 frame nên hơi thuận cho cách ±30; dù vậy kết luận "không có lợi rõ" vẫn đứng.

### 11.12 Thử nhỏ: mô tả ảnh (caption) + BM25 ❌ không làm tiếp (04/12)
Ý tưởng (từ bảng đối chiếu bài giảng, nhóm ➕): cho model viết mô tả từng ảnh → chỉ mục đảo + BM25 trên mô tả → lai với CLIP (hybrid sparse + dense). Trước khi làm, thử nhỏ ~1 giờ trên CPU (`bench/caption_pilot/`, Florence-2):

| Thử | Kết quả |
|---|---|
| Mô tả cả ảnh (base), BM25 xếp lại đáp án vs 4 ảnh sai CLIP xếp cao, 8 câu thất bại | Đáp án đứng đầu **3/8** (KIS01, KIS04, KIS05; ngẫu nhiên ≈ 25%) — thắng nhờ **áo xanh/áo xám, số người**, thứ CLIP đã bắt một phần. 2 câu CLIP đang đúng hạng 1 thì BM25 làm tệ đi (2/5, 4/5) |
| Đọc trực tiếp mô tả | Rất chung chung ("modern kitchen with white cabinets and red accents" ở gần như mọi ảnh); **không nhắc** dứa (KIS16), ấm trà (KIS05, KIS15), đĩa phô mai / máy nướng bánh mì (KIS13), thớt (KIS03) |
| Liệt kê vật thể (`<OD>`) | Chỉ ra nhãn chung: person, table, cabinetry, chair |
| Bản large (chậm ~4×) | Thêm "frying pan" ở KIS03, nhưng gọi quả dứa là "a plant"; **bịa** bếp nấu / máy rửa bát, tả sai màu áo |
| Mô tả **từng ô ảnh** (8 ô như `build_tiles.py`) | Chỉ KIS16 có "holding a **pineapple**" (đúng ảnh đáp án) — nhưng KIS16 **CLIP đã hạng 1**. KIS15: "kettle" có ở cả ảnh đúng lẫn ảnh sai; KIS05, KIS13, KIS03: không thấy đồ vật |

**Kết luận:** dữ liệu là **một căn bếp duy nhất** nên mô tả na ná nhau; model mô tả cỡ nhỏ không gọi được tên đồ vật nhỏ (đúng chỗ CLIP yếu) → không cứu thêm câu thất bại nào. Làm bản đầy đủ (5.000 ảnh, hoặc 40.000 ô ~ vài giờ T4) không có cơ sở → **dừng**. Đây là **kết quả âm có phân tích**, nên đưa vào báo cáo (giải thích vì sao kỹ thuật IR văn bản kinh điển không hợp kho ảnh đồng nhất). Cỡ mẫu: 8–10 câu, đánh giá định tính + xếp lại trong nhóm nhỏ, không phải trên toàn 5.000 ảnh.

### 11.13 LLM viết lại câu truy vấn (query rewriting) ❌ dừng — đánh giá định tính (04/12)
Ý tưởng (Tuần 8 — LLMs for Retrieval: viết lại truy vấn): cho LLM viết lại câu tiếng Việt thành 1 câu tiếng Anh ngắn chỉ tả cái camera thấy (bỏ giờ, "sau đó", tên riêng), thay cho bản dịch máy. Script: `bench/llm_rewrite.py` (Colab cell 7g) + `bench/llm_rewrite_eval.py` (đo trên máy; đã chạy khô khớp 0.632 / 0.353 như 11.6). Ví dụ few-shot tự viết, không lấy từ đề.

Diễn biến: Qwen2.5-VL-3B bị Colab dừng khi nạp trọng số (hết RAM) → đổi sang **Qwen2.5-1.5B-Instruct** (chỉ chữ). Lần chạy thứ 2 rơi vào **CPU** (~37 giây/câu, ~75 phút): **sinh đủ 119 câu** (`bench/colab_20261204/text_cache_llm.json`), nhưng bước mã hoá bị ngắt lúc nạp DFN (CPU runtime hết RAM khi giữ cả 2 model CLIP) → **không có số MRR**. Đọc trực tiếp các câu đã sinh (đối chiếu câu gốc):

| Câu gốc (rút gọn) | LLM viết lại | Lỗi |
|---|---|---|
| fridge_day: "tờ giấy **vàng**… dưới sàn có **tô** thức ăn màu **cam**" | "yellow **tape**… under the floor there's a **tray** of **yellow** food"; "Ban ngày" → "In the afternoon" | sai đồ vật + màu, giữ giờ dù đã dặn bỏ |
| mug_sweater: "áo len màu **kem** sọc ngang **nâu đen**" | "**light gray** sweater with black stripes" | **sai màu áo** — chi tiết quan trọng nhất để tìm |
| plaid_back: "sơ mi **caro** xanh trắng… đi **tất** trắng… đầu **đảo bếp**" | "light blue shirt… white **sneakers**… away from the **stove**" | mất "caro", tất → giày, đảo bếp → bếp nấu |
| foil_tray: "đeo băng camera trên đầu… cầm một khay nhôm" | "A man wearing a blue shirt,**戴着头戴式摄像机，俯身…**" | nửa câu ra **tiếng Trung** |
| **KIS03_h4 (đề BTC)**: "có 2 cái **thớt** trên bàn, cùng với 2 cái **chảo**" | "two **knives** and two **pots**" | mất **thớt** — đúng chi tiết để tìm ra KIS03 |
| testcard, fridge_evening | tạm đúng (fridge_evening thêm "behind **him**", giữ "At night") | nhỏ |

Cả 16 câu đề BTC (mốc h6 — đủ gợi ý), so bản dịch máy (MT, đang dùng) với LLM:

| Câu | Dịch máy (MT) | LLM viết lại | Bên nào giữ đúng chi tiết chính |
|---|---|---|---|
| KIS16 | "two **batteries**… **pineapple**" (glossary vá thêm) | "two ripe **mangoes**" | MT (LLM đổi dứa → xoài) |
| KIS10 | "orange juice bottle and orange juice carton" | "a bottle of **water**… a **glass** of water" | MT (LLM mất hẳn nước cam) |
| KIS15 | "red and white **teapot**… Barry Tea" | "red and white **cup**" | MT |
| KIS05 | "had a **teapot**" | "**shirtless** man held a **teacup**" | MT |
| KIS03 | "plying boards / fying pans" + glossary "cutting board frying pan" | "two **knives** and two **pots**" | MT |
| KIS04 | "two men in **blue**… checkered shirt" | "two men wearing **green** shirts… button-down" | MT |
| KIS01 | "one in blue and one in gray" | "One has **blue face**…" (hiểu "mặt áo" gõ sai thành mặt) | MT |
| KIS06, KIS14 | "curly har", "dying to put… in the trash" | "gray shirt and curly hair", "throwing something into the trash bin" | **LLM** (sửa câu dịch hỏng) |
| KIS13 | "next to the **carster**" | "bread-**toaster** tray" | LLM (nhưng "orange" → "yellow") |
| còn lại (KIS02/07/08/09/11/12) | | | tương đương; LLM **vẫn giữ giờ** ("It's 7 PM", "morning") dù đã dặn bỏ — 22/119 câu |

Tổng: LLM **làm mất / đổi sai đồ vật hoặc màu chính ở 7/16 câu** đề thi, chỉ sửa được câu dịch hỏng ở 2–3 câu; 2/119 câu lẫn tiếng Trung. Bản dịch máy có **bảng thuật ngữ** (glossary) vá đúng các đồ vật của dữ liệu (pineapple, cutting board, toaster) — LLM nhỏ không biết dữ liệu nên đoán sai đúng những chỗ đó.

**Kết luận:** 5/7 câu mẫu lúc đang chạy và 7/16 câu đề thi có lỗi làm **mất hoặc đổi sai màu / đồ vật** — đúng thứ CLIP dựa vào; câu gốc (cả bộ chỉnh tự viết lẫn đề BTC) vốn đã là mô tả hình ảnh nên LLM nhỏ không có gì để "làm gọn", chỉ thêm lỗi. Theo quy tắc đặt trước (chỉ bật nếu cả 2 bộ đều tốt lên), không có cơ sở chạy tiếp → **dừng** để dành thời gian cho thuyết trình. Muốn làm lại đúng cách cần GPU + model ≥ 7B (nén 4-bit mới vừa T4) và đo MRR bằng `bench/llm_rewrite_eval.py`.
Ghi vào báo cáo như **kết quả âm định tính** (16 câu đề thi + 7 câu mẫu, model 1.5B): "LLM nhỏ viết lại câu làm mất chi tiết màu / đồ vật" — **không** viết thành "viết lại truy vấn bằng LLM không có tác dụng" (chưa đo MRR, chưa thử model lớn).

### 11.14 UI: chọn buổi (sáng/trưa/chiều/tối) + chọn nhiều giờ ✅ (đã cài, chưa bấm thật trên Colab)
Theo góp ý của team ("ô lọc giờ gõ tay `11,13` khó dùng, lại nằm trong mục Nâng cao"). Đưa lên ngay dưới ô câu hỏi:
- **🌤️ Buổi** (chọn nhiều): Sáng 08–11 · Trưa 11–14 · Chiều 13–17 · Tối 18–20 — **cùng khoảng giờ** với cụm "buổi …" mà ô "🕒 Tự đọc giờ từ câu" đọc (`src/timehint.py`: `PARTS`, `part_hours`). Chọn buổi → tự điền ô giờ bên cạnh.
- **🕒 Chỉ tìm trong giờ** (chọn nhiều, thay ô gõ tay): sửa tay được sau khi chọn buổi; để trống = mọi giờ.
- Khác với "Tự đọc giờ" (chỉ **cộng điểm** giờ đọc được): ô này **lọc hẳn** — dùng khi đã chắc giờ (vd gợi ý "khoảng 7 giờ tối"). Lúc thi, ảnh KIS nộp sai hầu hết là **sai giờ** (mục 4, nhận xét dưới bảng các lần nộp) → đưa ô lọc giờ ra chỗ dễ thấy là có lý do.
- `SearchEngine.mask` nhận cả chuỗi `"11,13"` (log cũ, `replay_log.py`) lẫn danh sách; gõ `8` hiểu là `08`. 2 test mới (tổng 114).
- Không đổi số đo nào (benchmark không dùng ô lọc tay).

---

## 12. Việc còn lại để nộp bài

| Việc | Ai/ghi chú | Trạng thái |
|---|---|---|
| **Slide thuyết trình** (10 phút) — team soạn | dùng mục 0, 4, 5, 6, 7, 8, 10 | ❌ chưa làm |
| **Báo cáo 10–20 trang** (giới thiệu, hệ thống, kết quả thi, phân tích, kết luận, hướng phát triển) | dùng file này + `docs/*.md` | ❌ chưa làm (dàn ý chưa soạn, theo yêu cầu) |
| **Biểu đồ so sánh đội cho slide**: (1) cột điểm TB 16 đội, tô màu RongChoiw; (2) điểm TB theo số KIS đúng (ρ = 0.90); (3) bảng nhiệt câu × đội — ô = gợi ý thứ mấy thì đội đó làm đúng | dữ liệu đã đủ trong `Thi Chinh Thuc.json` | ❌ chưa làm |
| Chạy cell 7e, bổ sung mục 11 | chờ upload zip | ⏳ |
| Chốt `person_weight` | ✅ đã đổi 0.25 → 0 (11.6) | ✅ |
| Chạy cell 7f **bước B** (đo chuỗi router, 11.8) | ✅ xong 03/12 đêm: không chứng minh được có lợi | ✅ |
| **Commit + PR** nhánh `measure-chain-merge` → `main` (đã commit + push 03/12, commit `2822b11`, **trừ phần router chưa kiểm chứng**; chưa tạo PR) | PR chỉ làm khi team đồng ý; **không commit mật khẩu / session / link gradio.live**; `Thi Chinh Thuc.json` + `scores*.csv` + `query_log.jsonl` + `submissions.jsonl` đang nằm **ngoài repo** (`E:\HK5\IR\doan\`) — đừng copy vào repo (có tên thành viên các đội) | 🟡 đã push, chưa PR |
| Cập nhật `docs/diem_bi_mat.md` và `bench/replay_log.py` sang **công thức điểm chính xác** (`1000 − 500·t/T − 100·sai`, T = 300/480) | hiện dùng công thức xấp xỉ | ❌ chưa làm |
| Nộp source + README (hệ thống 2.5đ) | README đã cập nhật tính năng mới (03/12) | ✅ |
| Dọn thư mục repo: có file zip tải về (`people-*.zip`, `tiles-*.zip` ~220 MB) nằm ở gốc repo — đã giải nén vào `index/`, có thể xoá | | ⚠️ |

---

## 13. Bản đồ file và lệnh tái lập

### 13.1 Tài liệu (`docs/`)
| File | Nội dung |
|---|---|
| `docs/TONG_HOP_CHO_TEAM.md` | **File này** |
| `docs/BAO_CAO.md` | Báo cáo tiến độ 30/11 (tab QA, đo bằng model nhỏ) |
| `docs/ket_qua_thi.md` | Bảng 16 đội + từng câu + từng lần nộp của RongChoiw (tự sinh) |
| `docs/phan_tich_log.md` | Log lúc thi vs đáp án BTC, nhóm lỗi A/B/C (tự sinh) |
| `docs/diem_bi_mat.md` | Công thức điểm xấp xỉ + điểm bị mất + "nếu như" (tự sinh) |
| `docs/ket_qua_ablation.md` | Ablation sau thi |
| `docs/figures/pipeline.{svg,png}` | **Sơ đồ pipeline** (A lập chỉ mục / B truy vấn, nét đứt = đã đo nhưng không bật) — dán thẳng vào slide/báo cáo |
| `docs/figures/mrr_steps.{svg,png}`, `mrr_hints.{svg,png}` | Biểu đồ MRR theo từng thành phần và theo mốc gợi ý h1–h6 (số đọc từ `ablation_v2_people.csv`) |
| `docs/figures/make_figures.py` | Sinh 3 hình trên: `python docs/figures/make_figures.py` (SVG tự viết + PNG qua Chrome/Edge; sửa chữ/số rồi chạy lại) |
| `docs/nghien_cuu_toi_uu.md` | Nghiên cứu tối ưu theo 12 module + tài liệu tham khảo + so sánh đội |
| `docs/de_xuat_nang_cap.md` | 9 hướng nâng cấp: bằng chứng / cơ chế / cách đo / công sức |
| `docs/doi_chieu_bai_giang.md` | Đối chiếu 54 kỹ thuật trong slide bài giảng với hệ thống (đã áp dụng / chưa / không hợp, có số trang) + bộ điều phối (router): thiết kế, số đo, paper |
| `docs/eda_batch3.html`, `docs/kien-truc.html`, `docs/figures/` | EDA Batch3, sơ đồ kiến trúc, hình ô ảnh |
| `bench/README.md` | Mô tả các bộ test + giới hạn |
| `README.md` | Cài đặt, cách chạy, hướng dẫn dùng UI |

### 13.2 Số liệu thô (`bench/colab_20261203/`, chạy trên Colab T4 03/12)
`bench_all_results.csv` (bộ chỉnh 24 câu) · `bench_official_new.csv` + `bench_official_snapshot.json` (đề thi 96 truy vấn) · `replay_results.csv` ·
`ablation_results.csv` · `text_cache.npz` (vector 517 câu SigLIP2 / 264 câu DFN + bản dịch — dùng để đo lại không cần GPU).
Router: `bench/router_events.jsonl` (9 sự kiện đã tách của KIS01/03/05/16); kết quả đo chuỗi: `bench/colab_20261203_v2/router_chain_v2.csv` (mục 11.8).

### 13.3 Lệnh
```powershell
python -m pytest tests -q                                   # 107 test
python bench/ablation.py --text-cache bench/colab_20261203/text_cache.npz       # lưới 144 cấu hình (~1 phút)
python benchmark.py --text-cache bench/colab_20261203/text_cache.npz --bench bench/kis_official.jsonl   # đề thi thật
python bench/rf_sim.py                                      # mô phỏng 👍
python bench/router_probe.py                                # trọng số ô ảnh theo từng câu: oracle / luật (~5 phút)
python bench/router_eval.py                                 # router mức 0: phát hiện, nhảy đầu/cuối, phủ định (~1 phút)
python bench/router_chain_eval.py --config config.colab.yaml --out router_chain.csv   # đo chuỗi router tách (Colab, cell 7f)
python bench/dres_export.py report "Thi Chinh Thuc.json"    # bảng 16 đội (cần file export)
python app.py                                               # giao diện (Colab: cell 6)
```
Trên Colab: cell 1→2→3→(4, 4b, 4c nếu cần)→6 để chạy app; 7 / 7b / 7c / 7d / 7e là các lượt benchmark (dừng cell 6 trước vì GPU).

---

## 14. ⚠️ Những chỗ cần cẩn thận khi trích số

1. **"Đội đúng" lệch giữa 2 nguồn.** `docs/ket_qua_thi.md` đếm theo verdict CORRECT; file điểm của BTC đếm đội có điểm > 0. Lệch ở KIS02 (10 vs 9), KIS03 (11 vs 10), KIS07 (14 vs 13), KIS12 (11 vs 9), QA06 (16 vs 15) — nguyên nhân chưa kiểm chứng (có thể đáp án đúng nhưng điểm sàn về 0 do muộn/sai nhiều). Với RongChoiw hai nguồn khớp (KIS 7, QA 6). Nên chọn **1 nguồn** cho cả slide và nói rõ.
2. **"34 lần nộp sai" là tổng KIS + QA**: 25 KIS + 9 QA. Một số tài liệu cũ (`docs/nghien_cuu_toi_uu.md` mục 0 và M11) ghi như thể 34 lần đều ở QA — **không đúng**. Và chỉ **11** lần thực sự bị trừ điểm (mục 4.4).
3. **Công thức điểm.** `docs/diem_bi_mat.md` (và `replay_log.py`) dùng công thức *xấp xỉ* `1000 − 1.70·s − 92·sai`; công thức **chính xác** là `1000 − 500·t/T − 100·sai` (mục 1.1). Các "điểm có thể đạt" ở mục 6 vì vậy chỉ là ước lượng ±vài điểm, **và giả định các đội khác giữ nguyên điểm**.
4. **Phân bố hạng** ở `docs/de_xuat_nang_cap.md` mục 0 từng ghi 29 / 10 câu ở hạng 1 / 2–10; tính lại từ ma trận hạng là **28 / 11** (R@1 = 28/96 = 0.292, khớp `ablation_results.csv`) — đã sửa trong tài liệu đó, số đúng ở mục 8.6 của file này.
5. **Cỡ mẫu nhỏ**: bộ chỉnh 24 câu, đề thi 16 câu (96 truy vấn *không độc lập*). Đọc là **xu hướng**, đừng nói "tăng đúng 36%" như một hằng số. Các cấu hình đầu bảng ablation chênh < 0.003 MRR.
6. **Chọn tham số có thể "ăn gian" nhẹ**: trọng số chọn trên bộ chỉnh (không phải đề thi) — tốt; nhưng bộ chỉnh và đề thi cùng bếp, cùng ngày, cùng camera; người chọn đã *biết* kết quả đề thi từ trước khi nhìn bảng. Nên nói đúng: "chọn trên 24 câu tự gán, kiểm trên đề thi".
7. **Bộ tự gán nhãn** (`kis_all`, `qa_all`, `kis_batch3`) do người/AI gán bằng cách xem ảnh, không phải câu của BTC; chỉ so tương đối giữa cấu hình.
8. **Số liệu 8.2 (30/11) dùng model nhỏ** — không đại diện cho hệ thống chạy thật.
9. **Replay (mục 8.8) dùng ô ảnh 1.0 / giờ 1.0**, không phải cấu hình chốt; tổng điểm ước lượng gần như không đổi → **đừng** kể replay như "ô ảnh làm tăng điểm".
10. **Cấu hình chốt tệ hơn ở gợi ý đầu** (MRR h1 0.254 → 0.170; KIS11/KIS02 lùi hạng): khi trình bày nên nêu cả điểm yếu này, kèm lời giải thích (câu ngắn mơ hồ + ô nhỏ).
11. ~~Số người trong index theo ngưỡng cũ~~ → đã xử lý: det_v2 xong, index người mới đã đo lại (11.6). Các bảng đo **trước** 03/12 tối (mục 8.x, `docs/ket_qua_ablation.md`, `bench/colab_20261203/`) dùng index người cũ; chênh lệch với bản mới ≤ 0.002 MRR (đo ở 11.6).
12. **`docs/phan_tich_log.md`** ghi KIS10 có 3 lần bấm nộp (thêm `15_1394`) nhưng DRES chỉ ghi 2 bài WRONG; số lần tìm của KIS01 là 5 (log) vs 4 (replay). Chênh nhỏ, chưa tìm nguyên nhân (có thể 1 lần bị app chặn / ngoài khung giờ task).
13. **Tương quan Spearman 0.90, −0.52, −0.51** tính trên 16 đội, bởi `docs/nghien_cuu_toi_uu.md`; mỗi hệ số dựa trên 16 điểm.
14. **Thông tin cá nhân:** `Thi Chinh Thuc.json`, file điểm, `query_log.jsonl` chứa tên thành viên các đội / thông tin tài khoản — không đưa lên slide công khai và không commit lên repo; **mật khẩu DRES, session ID, link gradio.live/trycloudflare không được lưu vào file/slide**.
15. **Bộ chuỗi ATLAS chỉ 4 chuỗi tự gán** (11.4): R@1 1.00 là trên 4 mẫu, không nói "ATLAS luôn đúng".

---

## 15. Nhật ký cập nhật file này

| Ngày | Thay đổi |
|---|---|
| 03/12/2026 | Tạo file: gộp toàn bộ công việc, kết quả đo (kể cả kết quả âm), phân tích thi, hướng phát triển. Mục 11 để trống chờ kết quả cell 7e. |
| 03/12/2026 (khuya) | Thêm hướng #10 (bộ điều phối/router) + số đo `bench/router_probe.py`; thêm `docs/doi_chieu_bai_giang.md` (đối chiếu slide bài giảng). |
| 03/12/2026 (khuya, sau) | **Làm router mức 0**: `src/router.py` + `tests/test_router.py` (106 test) + gợi ý/nút "🔗" trong `app.py` + `bench/router_eval.py`; thêm mục 7 (dòng router), 8.12, 11.8. Sửa đếm kỹ thuật slide: 53 → 54 (✅29 🟡7 ➕9 ❌9), vì tên riêng đã được bản dịch EN xử lý (glossary) và mình bỏ sót lúc đếm. UI chưa bấm thật. |
| 03/12/2026 (khuya, sau nữa) | **Kết quả cell 7e** → mục 11.1–11.6 (file trong `bench/colab_20261203_v2/`): det_v2 xong (20/22); dịch mới MRR đề thi 0.333 → 0.354, h1 0.170 → 0.232; VLM top-10 tệ hơn (0.396 → 0.376) → bỏ; ATLAS 4/4 chuỗi hạng 1; replay không đổi; ablation gợi ý bỏ trọng số người (chưa đổi config). Cập nhật mục 9, 10, 14. |
| 03/12/2026 (đêm) | Soạn **cell 7f** (notebook) + `bench/router_chain_eval.py` + `Plan.event_texts()` (router) + 1 test (107 pass); zip 47 file. Sửa ghi chú sai ở `config.yaml` về model dịch VinAI (cần thêm code, không chỉ đổi dòng). Mục 11.6, 11.8, 12 cập nhật. Chưa có số thật của 7f. |
| 03/12/2026 (đêm, sau) | Chép index người mới (13.028) về máy, chạy lại ablation với bản dịch mới: **xếp hạng gần như không đổi** (đang chốt 0.354 → 0.354). `person_weight` 0.25 không giúp đề thi (0.353 vs 0.354) và làm bộ chỉnh tệ 0.04 → ứng viên về 0 (chưa đổi config). Cập nhật 11.1, 11.6, mục 9, 10, 12, 14. |
| 03/12/2026 (đêm, cuối) | Đổi `config.yaml`: `person_weight` 0.25 → 0. Cấu hình chốt hiện tại = ô ảnh 0.5 + giờ 2.0 + số người 1.0 (đề thi MRR 0.353). Các bảng đo cũ vẫn ghi "người ×0.25" vì là số lúc chốt ban đầu. |
| 03/12/2026 (đêm, muộn) | **Kết quả cell 7f bước B (mục 11.8)**: router nhận 11/96 truy vấn là chuỗi; ATLAS MRR sự kiện 0.553 vs nguyên câu 0.518 nhờ KIS05 h4 (5 → 1) nhưng tệ đi ở KIS03; mức ảnh R@1 0.27 cả hai (chỉ KIS16). Kết luận: không có bằng chứng bật chuỗi tự động; giữ nút "🔗" như gợi ý chạy thêm. |
| 04/12/2026 | Thêm 11.9 (RBP, nDCG@10, độ trễ — `bench/report_metrics.py`), 11.10 (UI dải thời gian kết quả theo giờ — `src/timeline.py`, 5 test, tổng 112), 11.11 (gộp sự kiện theo nội dung ảnh: không hơn ±30 frame → không bật — `bench/scene_eval.py`). |
| 04/12/2026 | **Thử nhỏ caption + BM25 (mục 11.12)**: Florence-2 base/large, cả ảnh / vật thể / từng ô, trên 8–10 câu đề thi → mô tả chung chung, không gọi được đồ vật nhỏ (trừ dứa ở KIS16, câu CLIP đã đúng) → dừng, ghi kết quả âm. Bằng chứng: `bench/caption_pilot/`. |
| 04/12/2026 (sáng) | **Hướng LLM viết lại câu truy vấn (mục 11.13)**: `bench/llm_rewrite.py` (Colab cell 7g) + `bench/llm_rewrite_eval.py` (đo trên máy, đã chạy khô khớp 0.353). README: thay mục "Hướng cải tiến" cũ bằng bảng đã đo / bật / tắt. Zip đóng gói lại (50 file, thêm `src/timeline.py` mà `app.py` cần). Chưa có số thật. |
| 04/12/2026 (sáng, sau) | **Hướng 3 dừng (mục 11.13)**: 3B hết RAM Colab, 1.5B chạy CPU sinh đủ 119 câu nhưng mã hoá bị ngắt (hết RAM) → không có MRR. So 16 câu đề thi: LLM đổi sai đồ vật/màu chính ở 7/16 (dứa → xoài, nước cam → nước lọc, ấm trà → cốc, thớt → dao), chỉ sửa câu dịch hỏng ở 2–3 câu → kết quả âm định tính. Tập trung cho thuyết trình. |
| 04/12/2026 (sáng, cuối) | Thêm `docs/figures/`: sơ đồ pipeline + 2 biểu đồ MRR + `make_figures.py`. Lưu ý khi dùng: ở mốc **h1** cấu hình chốt (0.234) thấp hơn GỐC (0.255) với bản dịch mới → đừng viết "chốt hơn GỐC ở mọi mốc". |
| 04/12/2026 (trưa) | **UI chọn buổi + chọn nhiều giờ (mục 11.14)**: ô 'Buổi' và ô 'Chỉ tìm trong giờ' (chọn nhiều) đưa lên ngay dưới ô câu hỏi, thay ô gõ tay `11,13`; `mask()` nhận cả chuỗi lẫn danh sách; 114 test. README cập nhật. Zip cần đóng gói lại để Colab có bản này. |
