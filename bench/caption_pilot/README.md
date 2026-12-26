# Thử nhỏ: mô tả ảnh (caption) + BM25 — 04/12/2026, kết quả ÂM

Mục đích: kiểm tra trước khi làm "caption + chỉ mục đảo BM25 + lai với CLIP" (bài giảng B2 tr.24, B3, B4 tr.55, B7 tr.41)
xem mô tả ảnh có gọi đúng tên đồ vật nhỏ mà CLIP hay trượt không. Chạy trên CPU máy cá nhân, Florence-2 bản native của
transformers 5.13 (`florence-community/Florence-2-base` / `-large`, không cần trust_remote_code).

| File | Nội dung |
|---|---|
| `pick.py` | chọn ảnh đáp án + 4 ảnh sai CLIP xếp cao nhất (cấu hình chốt, bản dịch v2) cho 16 câu đề thi h6 |
| `caption.py`, `caps.json` | Florence-2-base `<MORE_DETAILED_CAPTION>`, 52 ảnh của 8 câu thất bại + 2 câu đối chứng (~4 s/ảnh CPU) |
| `score.py` | BM25 trên mô tả, xếp lại trong từng nhóm (đáp án vs ảnh sai) |
| `cap2.py`, `od_base.json`, `cap_large.json` | `<OD>` (liệt kê vật thể) bản base; mô tả chi tiết bản large (~15 s/ảnh) cho ảnh đáp án câu đồ vật nhỏ |
| `tilecap.py`, `tilecaps.json` | mô tả từng ô (8 ô 448×448 như `build_tiles.py`) cho 5 câu đồ vật nhỏ, ảnh đáp án + 1 ảnh sai |

Đường dẫn trong script là đường dẫn máy chạy thử (scratchpad, `E:/HK5/IR/doan/data`) — sửa trước khi chạy lại.
Kết quả và kết luận: `docs/TONG_HOP_CHO_TEAM.md` mục 11.12.
