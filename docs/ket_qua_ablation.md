# Kết quả ablation — nâng cấp bộ máy tìm kiếm sau kỳ thi (03/12/2026)

> Đây là lần đo đầu, với bản dịch cũ (chưa chèn lại các từ bị dịch hỏng) và trọng số người 0.25, nên MRR và vài thứ hạng khác báo cáo.
> Báo cáo dùng lần chạy lại 25/12 (`person_weight: 0`, `bench/colab_20261203_v2/text_cache_v2.npz`): MRR đề thi 0.245 → **0.348**, xem `bench/ablation_recheck.csv`.

Số liệu gốc: `bench/colab_20261203/` (Colab T4, cell 7d) và `bench/colab_20261203/ablation_results.csv`
(`python bench/ablation.py --text-cache bench/colab_20261203/text_cache.npz`, chạy trên máy cá nhân ~1 phút, không cần GPU).

## Cách đo

- **Bộ chỉnh tham số** `bench/kis_all.jsonl`: 24 câu KIS đội tự gán đáp án (xem ảnh), trải 3 batch.
- **Bộ kiểm** `bench/kis_official.jsonl`: 16 câu KIS của đề thi thật × 6 mốc gợi ý (giây 0/50/100/150/200/250) = 96
  truy vấn, đáp án = các ảnh BTC chấm đúng. Trọng số được **chọn trên bộ chỉnh**, rồi mới báo số trên bộ kiểm — không
  chỉnh thẳng trên đề thi.
- Chỉ số: R@k, MRR ở mức **ảnh** (đúng luật DRES: chỉ các frame BTC liệt kê mới tính đúng) và mức **sự kiện**
  (gom ảnh cùng giờ cách nhau ≤ 30 frame).
- Bản dịch: model offline opus-mt-vi-en (Google Dịch không truy cập được từ Colab hôm đo).

## Từng tính năng riêng lẻ (bộ kiểm = đề thi thật, 96 truy vấn)

| Tính năng | MRR ảnh | R@1 | R@10 | R@30 | Sự kiện R@10 | Kết luận |
|---|---|---|---|---|---|---|
| Hệ thống lúc thi (SigLIP2 + DFN, z-score) | 0.245 | 0.21 | 0.32 | 0.36 | 0.35 | mốc so sánh |
| + ô ảnh (8 ô 448×448/ảnh) ×0.5 | 0.295 | 0.25 | 0.39 | **0.51** | **0.53** | lợi lớn nhất |
| + giờ đọc từ câu (+2.0) | 0.274 | 0.25 | 0.32 | 0.38 | 0.38 | lợi ở gợi ý cuối (MRR h6 0.247 → 0.390) |
| + số người (câu nói n ≥ 4 người) | 0.254 | 0.22 | 0.32 | 0.36 | 0.35 | lợi nhỏ, chỉ KIS02/KIS04 |
| + người khớp mô tả ×1.0 | 0.223 | 0.18 | 0.38 | 0.49 | 0.50 | kéo ảnh đúng vào top-30 nhưng đẩy top-1 xuống |
| + PRF tự động (k=5, ×1.0) | 0.232 | 0.20 | 0.30 | 0.34 | 0.32 | **tệ hơn** |
| + làm mượt thời gian (±2, γ=0.5) | 0.208 | 0.18 | 0.27 | 0.35 | 0.30 | **tệ hơn** |

Kết quả âm cũng có ý nghĩa:
- **PRF**: hệ thống gốc chỉ đúng top-1 ở 21% truy vấn, nên "mẫu đúng" lấy từ top phần lớn là ảnh sai → truy vấn trôi
  sai hướng (đúng như các nghiên cứu về PRF: chỉ có lợi khi top đầu đủ sạch; relevance feedback do NGƯỜI chọn mới tránh được).
- **Làm mượt**: DRES chỉ nhận đúng frame BTC liệt kê; trộn điểm với ảnh lân cận làm mất frame chính xác.

## Kết hợp (144 cấu hình: ô ảnh × giờ × số người × người) — chọn trên bộ chỉnh, báo trên bộ kiểm

| Cấu hình | Bộ chỉnh MRR | Đề thi MRR | R@1 | R@10 | R@30 | Sự kiện R@10 |
|---|---|---|---|---|---|---|
| Hệ thống lúc thi | 0.454 | 0.245 | 0.21 | 0.32 | 0.36 | 0.35 |
| **Chọn: ô ảnh ×0.5 + giờ +2.0 + số người +1.0 + người ×0.25** | **0.629** | **0.333** | **0.29** | **0.41** | **0.53** | **0.57** |

Tức là trên đề thi thật: MRR **+36%**, R@10 0.32 → 0.41, ảnh đúng vào top-30 từ 36% lên 53% truy vấn. Các cấu hình
đứng đầu bộ chỉnh chênh nhau < 0.003 MRR; chọn trọng số người nhỏ (0.25) cho an toàn (**03/12 đêm: đã tắt, `person_weight: 0`** — đo lại với bản dịch mới + index người mới cho thấy không có lợi). Đã bật trong `config.yaml`.

## Theo từng câu và mốc gợi ý (hạng ảnh đúng, GỐC → mới; – = ngoài top-300)

| Câu | h1 (0 s) | h2 (50 s) | h3 (100 s) | h4 (150 s) | h5 (200 s) | h6 (250 s) |
|---|---|---|---|---|---|---|
| KIS02 | 1 → 2 | 1 → 2 | 4 → 22 | 3 → 7 | 2 → 1 | 3 → 3 |
| KIS07 | 39 → 13 | 6 → 3 | 4 → **1** | 7 → **1** | 3 → **1** | 4 → **1** |
| KIS10 | 230 → 174 | 29 → **1** | – → 9 | 167 → 4 | 173 → 8 | 114 → **1** |
| KIS11 | 1 → 24 | 1 → 1 | 1 → 2 | 1 → 1 | 1 → 1 | 1 → 1 |
| KIS13 | – → 229 | – → 29 | 155 → 28 | 215 → 36 | – → 44 | – → 44 |
| KIS14 | 72 → 17 | 114 → 29 | 110 → 26 | 91 → 20 | 9 → 5 | 4 → **1** |
| KIS16 | 110 → 139 | 90 → 44 | 20 → **1** | 33 → **1** | 38 → **1** | 38 → **1** |

(KIS06, KIS09: hạng 1 ở mọi mốc cả trước và sau. KIS01, KIS03, KIS04, KIS05, KIS08, KIS12, KIS15: vẫn ngoài top-5.)

- Số câu có ảnh đúng ở **top-5 tại ít nhất 1 mốc gợi ý: 6 → 8** (thêm KIS10 từ giây 50, KIS16 từ giây 100);
  KIS07 sớm hơn 1 mốc (giây 50 thay vì 100), KIS14 sớm hơn 1 mốc; KIS11 chậm 1 mốc (giây 50 thay vì 0).
- Theo mốc: top-5 h1 4 → 3, h2 4 → 6, h3 5 → 5, h4 4 → 6, h5 5 → 7, h6 6 → 8 câu (trên 16).
- KIS16 (15/16 đội làm được, đội mình trượt) và KIS10 (13/16 đội làm được) là 2 câu "dễ" bị trượt lúc thi
  → giờ lên hạng 1.

## Hạn chế

- Bộ chỉnh chỉ 24 câu, bộ kiểm 16 câu — chênh lệch vài câu đã đổi số đáng kể; nên đọc như xu hướng.
- Các bảng ở đây dùng ngưỡng đếm người cũ. Đo lại với ngưỡng mới: MRR lệch không quá 0.002.
- Chưa đo lại bằng các câu đội đã gõ lúc thi (`bench/replay_log.py`) với đúng cấu hình chốt. Lần chạy lại ngày 03/12
  dùng ô ảnh 1.0 và giờ 1.0: điểm ước lượng gần như không đổi.
- Ô ảnh tốn thêm ~30 ms/truy vấn và ~350 MB RAM (2 model × 40 000 ô).
