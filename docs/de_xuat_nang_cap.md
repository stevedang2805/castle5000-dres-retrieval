# Đề xuất nâng cấp tiếp theo — cân nhắc lại sau ablation (03/12/2026)

Mỗi hướng trả lời 5 câu: **giải quyết vấn đề gì (bằng chứng)** · **vì sao giúp được (cơ chế)** · **làm sao biết có hiệu quả
(cách đo)** · **làm thế nào** · **tốn bao lâu**. Cuối file: cái nào làm ngay, cái nào đưa vào "Hướng phát triển" của báo cáo.

## 0. Hệ thống đang hỏng ở đâu — chia theo hạng của ảnh đúng

Cấu hình hiện tại (ô ảnh + giờ + số người + người, xem `docs/ket_qua_ablation.md`) trên 96 truy vấn đề thi thật
(16 câu KIS × 6 mốc gợi ý):

| Hạng ảnh đúng | Số truy vấn | Cần loại cải tiến nào |
|---|---|---|
| 1 | 28 | — (đã đúng; R@1 = 28/96 = 0.29, khớp ablation) |
| 2–10 | 11 (câu KIS02, KIS05, KIS07, KIS10, KIS11, KIS14) | **sắp xếp lại** top-10 (VLM), hoặc người chọn giúp |
| 11–50 | 19 | **người chỉ hướng** (👍 ảnh cùng cảnh), thêm ràng buộc (giờ, số người, chuỗi sự kiện) |
| 51–300 | 20 | **biểu diễn tốt hơn**: dịch đúng, model tốt hơn, ô ảnh nhỏ hơn |
| > 300 (coi như không tìm thấy) | 18 | như trên — đây là nhóm khó nhất |

Ở mốc cuối (giây 250, câu đầy đủ) hạng của từng câu: KIS06/07/09/10/11/14/16 = 1, KIS02 = 3, KIS15 = 12, KIS13 = 44,
KIS08 = 54, KIS03 = 95, KIS04 = 122, KIS12 = 164, KIS01 = 198, KIS05 = 204.

## Bảng tóm tắt

| # | Hướng | Nhóm hạng nhắm tới | Bằng chứng chính | Đo bằng | Công sức | Khuyến nghị |
|---|---|---|---|---|---|---|
| 1 | 👍 Tìm lại kèm ảnh (relevance feedback do người chọn) | 11–300 | **Đã mô phỏng**: top-5 36% → 52%, số câu 8 → 11 | mô phỏng trên máy (vài giây) | ~2–3 giờ code | **Làm ngay** |
| 2 | Dịch Việt→Anh tốt hơn | 51–>300 | dịch offline sai: "dứa" → "batteries", "thớt" → "plying boards" | 1 cell Colab + ablation trên máy | ~1–1,5 giờ + 15 phút Colab | Làm ngay nếu kịp |
| 3 | Kiểm chứng VLM top-10 (đã có code) | 2–10 | 11 truy vấn / 6 câu ở hạng 2–10 | `--vlm-rerank` trên Colab | 0 code, ~15 phút Colab | **Đo** ở lượt Colab tới |
| 4 | Tìm chuỗi "A rồi B" (ATLAS, đã có code) | 11–300 | 4/16 câu có "sau đó/trước đó", 3 câu vẫn trượt | `--chain` trên Colab | đo: 10 phút; tự tách câu: ~1 giờ | **Đo**, làm tiếp nếu có lợi |
| 5 | Đếm người lại (det_v2) | số người | lần đếm lại dừng ở ảnh 2048/5000 | đếm đúng 20/22 vs 16/22 ảnh (đo 30/11) | 0 code, 20–30 phút Colab | Chạy kèm |
| 6 | Tăng tốc thao tác (UI) | thời gian nộp | KIS02 hạng 1 từ giây 15 mà không nộp; 6 lần lộ gợi ý/câu | thử thi lại có bấm giờ | ~1 giờ/tính năng | Làm cùng #1 |
| 7 | Ô ảnh nhỏ hơn (lưới 3×3) | 51–300 (vật nhỏ) | ô ảnh là cải tiến lớn nhất; KIS13 (đĩa cheese) hạng 44 | ablation như ô ảnh | 30–40 phút Colab + gấp đôi RAM | Tương lai / nếu dư giờ |
| 8 | Model thứ 3 đa ngôn ngữ (MetaCLIP 2) | > 300 | 18 truy vấn không thấy; tránh được lỗi dịch | ablation | ~1 giờ Colab (tải 4 GB + mã hoá) | Tương lai |
| 9 | Câu dài, phủ định, học trọng số, sinh ảnh, fine-tune | — | xem mục 9 | — | lớn | Tương lai (chỉ trình bày) |

---

## 1. 👍 "Tìm lại kèm ảnh này" — relevance feedback do người chọn

**Vấn đề.** Log thi: 4/9 câu KIS trượt là "đúng sự kiện nhưng hạng thấp / sai frame". Đề thi: trong 61 truy vấn chưa
có ảnh đúng ở top-5, **34 truy vấn** có ít nhất 1 ảnh *cùng cảnh* (cùng giờ, cách ảnh đúng ≤ 2 phút) nằm trong
20 sự kiện đầu — tức người thi *nhìn thấy* cảnh đúng nhưng ảnh đúng chưa lên.

**Vì sao giúp.** Câu chữ chỉ tả được vài chi tiết; 1 ảnh cùng cảnh mang đủ thông tin thị giác (đúng người, bố cục,
ánh sáng, góc camera). Điểm mới = điểm chữ + β × độ giống ảnh đã 👍 (z-score). Khác nút "tìm ảnh giống" hiện có ở chỗ
**giữ câu chữ** (không trôi sang cảnh giống nhưng sai nội dung), **nhiều 👍 cộng dồn**, có **👎** để đẩy cảnh sai xuống.
Đây là hướng mạnh nhất trong tài liệu (Ma & Ngo, ICMR'25: 16/17 câu lên hạng 1 sau 3 vòng phản hồi).

**Đã đo (mô phỏng người dùng).** Người dùng mô phỏng: nếu chưa có ảnh đúng ở top-5 và trong 20 sự kiện đầu có ảnh
cùng cảnh, bấm 👍 ảnh đó **1 lần**:

| | Hiện tại | β = 0.5 | β = 1 | β = 2 | Chỉ "tìm ảnh giống" (nút cũ) |
|---|---|---|---|---|---|
| top-5 (đề thi) | 36% | 43% | 45% | **52%** | 49% |
| top-10 (đề thi) | 41% | 45% | 51% | **58%** | 57% |
| MRR (đề thi) | 0.333 | 0.365 | 0.388 | **0.409** | 0.405 |
| MRR (bộ chỉnh 24 câu) | 0.629 | 0.632 | 0.637 | **0.651** | 0.656 |
| Số câu KIS vào top-5 ở 1 mốc nào đó | 8/16 | | 10/16 | **11/16** | |

Câu được cứu thêm: KIS05 (từ giây 50), KIS08 (giây 100), KIS15 (giây 250); KIS07 và KIS14 sớm hơn.
Đổi định nghĩa "cùng cảnh" thành ±1 phút: kết quả gần như không đổi (top-5 51%).

**Giới hạn.** Mô phỏng giả định người nhận ra đúng cảnh → số trên là trần lạc quan. Nếu 👍 nhầm cảnh sai, kết quả bị kéo
lệch → cần 👎 và nút xoá. Nút cũ "tìm ảnh giống" cũng gần bằng → bài học thêm: **lúc thi đội không tận dụng** tính năng
có sẵn này.

**Làm thế nào.** Engine: `feedback(scores, pos_rows, neg_rows, β)`. Giao diện: nút 👍/👎 trên ảnh đang chọn, hàng ảnh đã
👍, nút xoá; mỗi lần tìm lại tự cộng phản hồi. Phím tắt. Benchmark `bench/rf_sim.py` (mô phỏng trên) + test.
**Thời gian:** ~2–3 giờ code; đo không cần Colab; thử app thật trên Colab ~10 phút.

## 2. Dịch Việt → Anh tốt hơn

**Vấn đề.** Google Dịch không truy cập được từ Colab → cả 120 câu dùng model offline opus-mt, và nó dịch sai đồ vật —
đúng thứ phân biệt các ảnh trong cùng 1 căn bếp:
- KIS16 "2 quả dứa trên bàn bếp … cắt quả đó" → "two **batteries** … cuts out that battery"
- KIS03 "2 cái thớt … 2 cái chảo" → "two **plying boards** … two **fying pans**"
- KIS13 "máy nướng bánh mì" → "**carster**"; KIS10 "chai" → "**bttle**"; KIS06 "tóc xoăn" → "curly **har**"

Model DFN chỉ đọc tiếng Anh nên với các câu này nó tìm sai vật. (KIS16 vẫn lên hạng 1 nhờ SigLIP2 đọc tiếng Việt + ô ảnh.)

**Vì sao giúp.** Dùng model dịch chuyên Việt–Anh (VinAI `vinai-translate-vi2en-v2`) hoặc NLLB-200, mở rộng bảng thuật ngữ
đồ bếp (dứa, thớt, chảo, máy nướng bánh mì, ấm trà…), và gộp 2 bản dịch (trung bình embedding) để giảm rủi ro 1 bản sai.

**Làm sao biết.** Dịch lại 120 câu → 1 cell Colab mã hoá → `bench/ablation.py` trên máy, chỉ đổi bản dịch, giữ nguyên
mọi thứ khác. Có thể đo riêng từng bước (bảng thuật ngữ / model mới / gộp). Lưu ý số đã có chưa nhất quán: "chỉ câu
tiếng Việt" tốt hơn trên bộ chỉnh (MRR 0.492 vs 0.454) nhưng kém hơn trên đề thi (0.217 vs 0.245) → phải đo mới biết.

**Thời gian:** ~1–1,5 giờ code + ~15 phút Colab. Khi thi: model dịch chạy GPU ~0,2–0,5 s/câu (ước tính).

## 3. Kiểm chứng bằng VLM (Qwen2.5-VL) top-10 — code đã có, chưa đo

**Vấn đề.** 11 truy vấn (KIS02, KIS05, KIS07, KIS10, KIS11, KIS14) có ảnh đúng ở hạng 2–10 — đúng chỗ VLM xếp lại được.
**Vì sao giúp.** VLM đọc ảnh và câu cùng lúc, hiểu chi tiết (đếm, màu áo, ai cầm gì) mà CLIP bỏ qua; chấm P("Yes") cho
từng ảnh rồi xếp lại. **Trần:** tối đa +11/96 truy vấn lên hạng 1.
**Làm sao biết.** `benchmark.py --vlm-rerank 10` (lần trước bị dừng trước bước này). In luôn số giây/câu.
**Chi phí khi thi:** vài giây mỗi lần (10 ảnh) → chỉ nên là **nút bấm** khi còn phân vân, không chạy tự động.
**Thời gian:** 0 code, ~15 phút Colab.

## 4. Tìm chuỗi "A rồi B" (ATLAS) — code đã có, chưa đo bằng model thật

**Vấn đề.** 4/16 câu có "sau đó/trước đó" (KIS01, KIS03, KIS05, KIS16); 3 câu vẫn ngoài top-5 (hạng 198, 95, 204 ở
giây 250). Lúc thi ô "SAU đó" được dùng 0 lần.
**Vì sao giúp.** Tìm 2 sự kiện theo đúng thứ tự thời gian trong cùng giờ → loại các cảnh chỉ khớp 1 nửa câu.
**Làm sao biết.** `benchmark.py --chain bench/chain_set.jsonl` (4 chuỗi tự gán) + tách 4 câu BTC theo "Sau đó" thành bộ
chuỗi đề thi. **Thời gian:** đo ~10 phút Colab; tự tách câu khi gặp "sau đó/trước đó" ~1 giờ (chỉ làm nếu đo có lợi).

## 5. Đếm người lại (det_v2)

Lần đếm lại với ngưỡng mới (đúng 20/22 ảnh so với 16/22 — `bench/count_gt.jsonl`) dừng ở ảnh 2048. Ảnh hưởng: số 👤 trên
ảnh, ô lọc số người và cộng điểm số người (KIS02 "10 người", KIS04 "5 người"). **Thời gian:** chạy lại cell 4b,
20–30 phút Colab, rồi chạy lại ablation trên máy (1 phút).

## 6. Tăng tốc thao tác (giao diện)

Không đo được bằng benchmark; bằng chứng từ log thi và đo bằng **thi lại có bấm giờ** (3–4 câu, so với log).
- **Ô "➕ Gợi ý mới"**: dán gợi ý vừa lộ → tự nối vào câu và tìm lại (đề lộ 6 lần/câu; hiện phải sửa câu rồi bấm). ~1 giờ.
- **Dấu "ổn định – nên nộp"**: ảnh giữ hạng 1 qua 2 lần tìm liên tiếp → viền xanh (KIS02: hạng 1 từ giây 15 mà không ai
  nộp; nộp ngay lúc đó được ~950 điểm theo công thức 1000 − 500·t/300). ~1 giờ.
- **Phím tắt**: 👍/👎 ảnh đang chọn, mở hộp nộp (vẫn có bước xác nhận). ~30 phút.

## 7. Ô ảnh nhỏ hơn (lưới 3×3 hoặc 2 tỉ lệ)

Ô ảnh 448×448 là cải tiến lớn nhất (top-30: 36% → 51%). Vật rất nhỏ vẫn trượt: KIS13 (đĩa cheese, hạng 44), KIS15
(ấm trà + gói trà, hạng 12). Ô nhỏ hơn → vật chiếm nhiều điểm ảnh hơn sau khi model thu nhỏ. **Đo:** như ô ảnh.
**Chi phí:** ~30–40 phút Colab/tỉ lệ, thêm ~350 MB RAM. → **Hướng phát triển** (làm nếu dư thời gian).

## 8. Model thứ 3 đa ngôn ngữ (MetaCLIP 2 worldwide / Perception Encoder)

Nhắm nhóm > 300 (18 truy vấn coi như không tìm thấy) và bỏ phụ thuộc vào dịch: MetaCLIP 2 (NeurIPS'25) huấn luyện trên
dữ liệu 300+ ngôn ngữ, đọc tiếng Việt trực tiếp. **Đo:** ablation (thêm 1 model vào phép gộp). **Chi phí:** tải ~4 GB +
mã hoá 5.000 ảnh ~20 phút T4 (+ ô ảnh ~40 phút); RAM tăng. Rủi ro: chưa chắc hơn SigLIP2. → **Hướng phát triển**.

## 9. Chỉ trình bày trong "Hướng phát triển" (không làm)

- **Câu dài > 64 token** (6/16 câu đầy đủ bị cắt): Long-CLIP / FG-CLIP. Đã thử tách câu, chấm từng câu: không hơn.
- **Phủ định** ("không có ai nấu cùng") — 2/16 câu; CLIP hiểu sai phủ định (NegBench, CVPR'25).
- **Học trọng số gộp theo từng câu** (learning-to-rank) — cần nhiều câu có đáp án hơn (hiện 40).
- **Sinh ảnh từ câu rồi tìm ảnh–ảnh** (VisRet), **fine-tune** trên dữ liệu bếp, **phản hồi nhiều vòng có học**.

## Đã đo và loại (kết quả âm — đưa vào báo cáo)

PRF tự động, làm mượt theo thời gian, RRF thay z-score, chấm từng câu rồi gộp, chỉ dùng 1 model — đều kém hơn cấu hình
gốc (số liệu trong `docs/ket_qua_ablation.md`).

## Kế hoạch đề xuất

**Làm ngay (trước khi viết báo cáo):**
1. #1 👍 Tìm lại kèm ảnh + #6 (ô gợi ý mới, dấu ổn định, phím tắt): ~4 giờ code, đo trên máy.
2. Một lượt Colab gộp (~60 phút, bạn chỉ bấm chạy): #3 VLM, #4 ATLAS, #5 đếm người lại, mã hoá bản dịch mới (#2),
   chạy lại log thi với cấu hình mới.
3. Chạy lại ablation trên máy với tất cả kết quả trên → chốt cấu hình cuối.

**Hướng phát triển trong báo cáo:** #7, #8, #9, và #2/#3/#4 nếu đo không kịp hoặc không có lợi.
