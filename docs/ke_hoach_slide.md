# Kế hoạch chỉnh slide — bản gọn 11 trang / 10 phút (chờ duyệt — 04/12)

Slide gốc: Canva "RongChoiw — Truy vấn ảnh tương tác Castle5000 (2).pptx", 14 trang. Chưa sửa gì trên Canva.
Nguyên tắc: **NÓI SÂU** = trang ăn điểm, nói kỹ · **LƯỚT** = chỉ cho xem, 1–2 câu. Chi tiết dư → **phụ lục** (sau trang cảm ơn, chỉ mở khi bị hỏi).

## Khung 11 trang

| # | Trang | Mức | Thời gian | Lấy từ slide cũ |
|---|---|---|---|---|
| 1 | Bìa | LƯỚT | 0:10 | 1 |
| 2 | Bài toán và cuộc thi | LƯỚT | 0:40 | **mới** |
| 3 | Pipeline hệ thống (backend) | **NÓI SÂU** | 1:15 | **mới** (gộp 2, 3, 4) |
| 4 | Giao diện và thao tác (UI, interaction, tools) | LƯỚT | 1:00 | gộp 4, 5, 9 |
| 5 | Kết quả thi: 16 đội | NÓI | 0:45 | 6 |
| 6 | So sánh từng câu với các đội | NÓI | 0:45 | 7 |
| 7 | Vì sao trượt — thiếu gì — sau thi đã làm | **NÓI SÂU** | 1:30 | 8 + cột mới |
| 8 | Phương pháp thực nghiệm | **NÓI SÂU** | 1:00 | **mới** |
| 9 | Cải tiến và kết quả đo trên đề thật | **NÓI SÂU** | 1:15 | gộp 10, 11, 12 |
| 10 | Đã thử nhưng KHÔNG bật | NÓI | 0:50 | **mới** |
| 11 | Hướng phát triển + cảm ơn | LƯỚT | 0:30 | gộp 13, 14 |
| | **Tổng** | | **9:40** (dư 20 s) | |

## Nội dung từng trang

**1 · Bìa** — giữ 3 số (2 model · 7/16 KIS + 6/6 QA · MRR 0.245 → 0.353), thêm "~210 cấu hình đã đo".

**2 · Bài toán và cuộc thi** — 4 ý, không đoạn văn:
- 5.000 ảnh camera trong **1 căn bếp**, 13 giờ, ảnh liên tiếp ~7 s → ảnh rất giống nhau.
- KIS: tìm **đúng frame** BTC liệt kê · QA: trả lời ngắn.
- Gợi ý lộ dần **h1 → h6, mỗi ~50 s**; nộp sớm nhiều điểm, **nộp sai bị trừ**.

**3 · Pipeline hệ thống** — hình `docs/figures/pipeline.png` chiếm cả trang. Nói theo 2 khối:
- A (offline, 1 lần): 2 model SigLIP2 + DFN, 8 ô/ảnh, YOLO **13.028 người** (sửa từ 12.653).
- B (online, < 1 s): dịch + thuật ngữ → mã hoá → **chấm điểm** (z-score 2 model + ô ảnh + giờ + số người) → gom sự kiện ±30 frame → giao diện → nộp qua lớp bảo vệ.
- Nét đứt = đã đo, không bật (dẫn sang trang 10).

**4 · Giao diện và thao tác** — 1 ảnh chụp giao diện lớn + 6 nhãn trỏ vào:
🔎 tìm câu Việt · 🌤️ **lọc theo buổi** (Sáng/Trưa/Chiều/Tối → tự điền giờ) · ⏪⏩ tua frame + nhảy đầu/cuối đoạn · 👍/👎 · dải thời gian theo giờ · tab QA (đếm + khung đỏ) · 🔓 lớp bảo vệ nộp.
Chỉ nói: "người dùng ở trong vòng lặp: tìm → xem → đánh dấu / tua → tìm lại → nộp".

**5 · Kết quả thi 16 đội** — giữ trang 6 cũ (biểu đồ số câu KIS + bảng so đội hạng 1 / trung vị / mình). Câu chốt: hạng do **số câu KIS** quyết định (tương quan 0.90); khi làm được mình không chậm.

**6 · So sánh từng câu** — giữ trang 7 cũ. Chỉ nói 2 nhóm: 5 câu dễ mà trượt (≥ 10 đội làm được), 2 câu khó với mọi đội.

**7 · Vì sao trượt — thiếu gì — sau thi** — giữ bảng trang 8 cũ, **thêm cột cuối "Sau thi"**: hạng ảnh đúng ở gợi ý cuối, lúc thi → hiện tại (vd KIS16 38 → **1**, KIS10 114 → **1**).
⚠️ Mình chạy lại bảng hạng với cấu hình hiện tại (~1 phút) rồi mới điền số.

**8 · Phương pháp thực nghiệm** (trang điểm nhấn) — 3 khối:
- **Bộ đo có đáp án:** đề thi thật 16 câu × 6 mốc = **96 truy vấn** · 24 câu tự gán · 36 câu QA · 22 ảnh đếm người · log 133 lần tìm lúc thi.
- **Nguyên tắc:** chọn trọng số trên bộ tự gán → **rồi mới** báo số trên đề thật (không học thuộc đề).
- **Thước đo + công cụ:** R@k, MRR mức ảnh (đúng frame), mức sự kiện, RBP, nDCG@10 · lưu sẵn vector câu → thử **144 cấu hình trong ~1 phút** trên laptop · 114 test tự động.

**9 · Cải tiến và kết quả đo** — trái: biểu đồ `mrr_steps.png` (0.245 → 0.323 → 0.352 → 0.353). Phải: bảng nhỏ.
| Chỉ số | Ban đầu | Sau cải tiến |
|---|---|---|
| MRR | 0.245 | 0.353 |
| R@1 / R@10 | 0.21 / 0.32 | 0.31 / 0.42 |
| R@30 | **0.40** (sửa từ 0.36) | 0.52 |
| RBP · nDCG@10 | 0.145 · 0.219 | 0.206 · 0.326 |
- 1 dòng dưới: 👍/👎 top-5 36% → 52% (**mô phỏng**) · thuật ngữ dịch: KIS16 h1 hạng 139 → 1.
- Biểu đồ MRR theo mốc h1–h6 → **phụ lục** (khi bị hỏi h1: bản mới 0.23 < cũ 0.25, câu đầu quá ngắn).

**10 · Đã thử nhưng KHÔNG bật** — 1 bảng 6 dòng, mỗi dòng 1 số:
| Thử | Kết quả |
|---|---|
| PRF tự động | MRR 0.245 → ≤ 0.238 |
| Làm mượt theo thời gian | → ≤ 0.225 |
| VLM xếp lại top-10 | MRR sự kiện 0.396 → 0.376, 22 s/câu |
| Trọng số "người khớp mô tả" | không đổi trên đề thật, bộ chỉnh −0.04 |
| Caption + BM25 · gộp theo cảnh | không hơn cách đang dùng |
| LLM viết lại câu (1.5B) | sai đồ vật / màu ở 7/16 câu đề thi |
Câu chốt: "chỉ bật cái đo được là có lợi; người trong vòng lặp tốt hơn phản hồi tự động".

**11 · Hướng phát triển + cảm ơn** — 4 dòng: đo 👍/👎 và tua frame với người thật · reranker chuyên dụng / LLM ≥ 7B có đo MRR · dịch tốt hơn + model thứ 3 · bộ chuỗi sự kiện lớn hơn cho ATLAS. Dòng cuối: cảm ơn.

## Phụ lục (sau trang 11, không trình bày)
P1 kiến trúc triển khai Drive / Colab / DRES (slide 2 cũ) · P2 khối chỉ mục (3 cũ) · P3 QA 5 bước (5 cũ) · P4 tua frame (9 cũ) · P5 ô ảnh bắt vật nhỏ + công thức điểm (11 cũ) · P6 MRR theo mốc h1–h6 · P7 hạng từng câu × mốc · P8 mô phỏng 👍.

## Câu hỏi dự kiến
1. *Sao h1 bản mới kém?* → câu đầu ngắn, ô ảnh/giờ chưa có gì bám; từ h2 tốt hơn rõ (P6).
2. *Chọn trọng số có học thuộc đề không?* → không, chọn trên bộ tự gán (trang 8).
3. *👍/👎 đo trên người thật chưa?* → chưa, mới mô phỏng = trần lạc quan.
4. *Có lọc giờ sao KIS03 vẫn sai giờ?* → lúc thi lọc giờ là ô gõ tay ẩn trong *Nâng cao*, dùng 0 lần; nay thành chọn buổi ở ngoài.
5. *Sao không dùng LLM lớn?* → T4 không vừa 7B; bản 1.5B đã thử, làm sai (trang 10).

## Việc sau khi duyệt
| Việc | Ai |
|---|---|
| Chạy lại hạng từng câu với cấu hình hiện tại (trang 7, P7) | Claude, ~1 phút |
| Dựng lại 11 trang + phụ lục trên Canva, chèn 2 hình, sửa số | Claude, sau khi team đồng ý |
| Chụp 1 ảnh giao diện lớn rõ nét (trang 4) | Team, lúc thử UI cell 6 |
| Tập nói, bấm giờ 10 phút | Team |
