# Thư mục `bench/` — file nào ra số liệu nào trong báo cáo

Lệnh chạy lại từng nhóm số liệu: README gốc và Phụ lục A của báo cáo.

| Thư mục / file | Số liệu trong báo cáo |
|---|---|
| `kis_official.jsonl`, `kis_all.jsonl`, `kis_dev45.jsonl` | Ba bộ câu đo: đề thi (96), bộ chỉnh (24), bộ 135 câu |
| `ablation_recheck.csv`, `report_metrics.csv` | Bảng 9: từng cải tiến, cấu hình chốt (chạy lại 25/12; P@10, MAP, nDCG@10 đo 31/12) |
| `colab_20261203_v2/ablation_v2_people.csv` | Bảng 9: lần đo 03/12 (MRR 0.353) |
| `colab_20261203/ablation_results.csv` | Mục 5.4: cấu hình chốt chỉ 0.320 khi chưa có bảng thuật ngữ |
| `bang10/` | Bảng 10: PRF, làm mượt, RRF, một mô hình |
| `colab_20261203_v2/bench_official_v2.csv`, `bench_official_v2_chain.csv` | Mục 5.4: kiểm chứng top-10 bằng Qwen2.5-VL (0.376), chuỗi ATLAS (4/4 so với 2/4) |
| `colab_20261203_v2/people_v2.csv`, `count_gt.jsonl` | Chỉ mục người: 13.028 người ở 3.769 ảnh; ngưỡng đếm người (20/22) |
| `verify_ui_results.txt` | Mục 5.4: phản hồi đúng/sai cảnh, lọc theo buổi, tua frame |
| `qwen_test_results.txt`, `text_cache_qwen.npz` | Mục 5.4: Qwen3-VL-Embedding-2B |
| `combined_results.txt` | Bảng 13: Qwen + reranker (MRR 0.414) |
| `dot3/` (+ `docs/nang_cap_dot3.md`) | Bảng 14: đo lại trên ba bộ câu; CLIP cỡ tỷ tham số; xếp lại 40 sự kiện |
| `dot4/` (+ `docs/nang_cap_dot4.md`) | Phụ lục C: hỏi đáp QA, mô tả ảnh, bản 8B |
| `colab_20261203*/text_cache*.npz` | Vector câu đã mã hoá sẵn, để đo lại không cần GPU |
| `../docs/ket_qua_thi.md`, `phan_tich_log.md`, `diem_bi_mat.md` | Mục 5.2–6: bảng xếp hạng, nhóm lỗi, Bảng 16 |

# Bộ test KIS nhỏ (Batch3)

`kis_batch3.jsonl` — 12 câu hỏi kiểu KIS tự soạn có công cụ AI hỗ trợ, sau khi xem ảnh Batch3 (22/11/2026).
`targets` = mọi frame trong Batch3 thoả mô tả (đã xem ±5 frame quanh mỗi khoảnh khắc) — theo luật,
nộp frame nào trong sự kiện cũng đúng.

Giới hạn — đọc trước khi tin số liệu:
- Chỉ 12 câu, chỉ Batch3 (1380 ảnh). Benchmark tự giới hạn tìm kiếm trong Batch3, vì ảnh ở Batch1/2
  có thể cũng khớp mô tả mà chưa ai kiểm tra.
- Chỉ gán nhãn một lượt, chưa có người thứ hai soát; frame lân cận ngoài ±5 không được kiểm tra hết.
- Câu hỏi thật của BTC có thể khác văn phong. Hãy thêm câu KIS thật đã biết đáp án (từ buổi luyện tập)
  vào file này — đó mới là bộ test đáng tin nhất.
- Câu KIS mẫu trên Viewer ("người đàn ông mở cửa tủ lạnh… thầy Linh áo len xanh") KHÔNG có trong bộ này
  vì chưa có đáp án được DRES xác nhận.

## Bản mở rộng (29/11/2026)

- `kis_all.jsonl` — 24 câu KIS: 12 câu cũ (Batch3) + 12 câu mới trên Batch1/Batch2 (giờ 08, 09, 12, 14, 15,
  16, 18, 20). Câu mới được viết bằng cách **xem ảnh trực tiếp**, không nhìn kết quả tìm kiếm của hệ thống
  (tránh vòng lặp tự xác nhận — bài học AIC26). Mỗi câu vẫn chỉ tìm trong batch của nó (`batch`).
- `qa_set.jsonl` (11 câu QA, Batch1/2) đã được gộp vào `qa_all.jsonl` theo định dạng của `qa_bench.py`
  (thêm `scene`, `scene_en`, `batch`). `qa_all.jsonl` = 25 câu QA tự soạn trên Batch3 (bên dưới) + 11 câu đó; `qa_bench.py` dùng
  file này mặc định.
- Màn hình test card "CASTLE 2024 Dataset" xuất hiện ở **3 giờ** (08, 13, 20): câu `testcard` chỉ đúng khi
  giới hạn trong Batch3. Câu hỏi thật về test card sẽ có nhiều đáp án đúng.
- Snapshot: `benchmark.py --snapshot snap.json` lưu hạng sự kiện + top-10 từng câu; lần sau thêm
  `--compare snap.json` để thấy câu nào tốt lên / tệ đi sau khi sửa (không cần nhìn bảng tổng).
- Vẫn là bộ nhỏ, do 1 người gán nhãn: dùng để so tương đối giữa 2 cấu hình, không phải độ chính xác tuyệt đối.
  Nguồn đáng tin hơn: câu thật đã được DRES chấm CORRECT (xem `query_log.jsonl` + `submissions.jsonl`).
- `chain_set.jsonl` — 4 câu chuỗi "A rồi B (rồi C)" (giờ 08, 12, 15, 20), mỗi sự kiện có đáp án riêng.
  `benchmark.py --chain bench/chain_set.jsonl` so ATLAS (α = 0.01 và 0.05) với cách cũ chỉ tìm câu của sự kiện cuối.
- Biến thể `+ người x0.5 / x1.0`: cộng điểm "người khớp mô tả nhất trong ảnh" (chỉ mục người) vào điểm ảnh.
  Mặc định tắt (`search.person_weight: 0` trong config.yaml); chỉ bật nếu benchmark cho thấy có lợi.
- `analyze_log.py` — sau buổi thi: ghép `query_log.jsonl` với `submissions.jsonl`, in từng lần nộp (hạng, thời gian,
  kết quả) và xuất các câu KIS đã được DRES chấm CORRECT thành câu benchmark (`--export`).

# Bộ test QA nhỏ (Batch3)

25 câu đầu của `qa_all.jsonl` — câu hỏi kiểu QA tự soạn có công cụ AI hỗ trợ, sau khi xem ảnh Batch3 ở độ phân giải gốc (29/11/2026).
Mỗi câu có: `question` (tiếng Việt), `type`, `answer` + `accept` (các cách viết được tính đúng), `evidence` (ảnh
chứa đáp án), `scene` / `scene_en` (mô tả cảnh viết tay để đo phần tìm ảnh), `note`.

Loại câu: đếm người trong 1 cảnh (5), đếm vật ngoài COCO (2: đèn thả, quả dứa), đọc chữ / nhãn hiệu (3: test card,
tạp dề W3C, tủ lạnh Samsung), màu (4), **đang cầm gì (5, trong đó 2 câu hỏi về NHIỀU người: 11_971, 11_1003)**,
đang mở gì (1), vị trí (2), hành động (1), có/không (1), thời gian (1). Thêm ngày 29/11 (lần 2): qa20–qa25.

Giới hạn — đọc trước khi tin số liệu:
- 25 câu, chỉ kiểm một lượt, chỉ Batch3. KHÔNG phải câu hỏi của BTC; văn phong thật có thể khác.
- Số người do đếm bằng mắt trên ĐÚNG ảnh `evidence[0]`; khung lân cận có thể chênh ±1.
- Đáp án "thời gian" = giờ trong tên file (13_2481 → 13). Nếu BTC hỏi giờ đồng hồ thật thì cần quy đổi khác.
- Không có câu "đông nhất cả bộ dữ liệu": không đếm tay hết 1380 ảnh được. Quan sát khi xem: giờ 11 có khoảnh khắc
  ≥ 10 người (11_952), YOLO11s chỉ đếm 9 → đây là kiểu câu dễ sai nhất, phải đếm bằng mắt.
- `is_match` chấp nhận câu VLM dài nếu chứa nguyên cụm đáp án; cột "nộp được" mới là điều kiện thật (≤ 5 từ, nộp
  nguyên văn).

Thêm câu QA thật (đã biết đáp án sau mỗi buổi thi thử) vào file này — đó là bộ test đáng tin nhất.
- Chưa có câu "ai", "món ăn", "trước/sau": đáp án của các dạng này khó chấm tự động (nhiều cách diễn đạt).
- Phần C (VLM) CHƯA được đo trong môi trường phát triển (không tải được Qwen) — chỉ chạy được trên Colab (cell 7b).

## Sau buổi thi chính thức (1/12): đáp án BTC, nhật ký thi, ô ảnh

Đầu vào (KHÔNG commit — có tên thành viên các đội): `Thi Chinh Thuc.json` (xuất evaluation từ DRES),
`scores-Thi Chinh Thuc.csv`, `query_log.jsonl` của app lúc thi.

| Lệnh | Ra |
|---|---|
| `python bench/dres_export.py kis "Thi Chinh Thuc.json"` | `bench/kis_official.jsonl` — 16 câu KIS × 6 mốc gợi ý (h1 = 0 s … h6 = 250 s), đáp án = mọi ảnh BTC nhận |
| `python bench/dres_export.py report "Thi Chinh Thuc.json"` | `docs/ket_qua_thi.md` — 16 đội: đúng/sai, từng câu, từng lần nộp của đội (lệch giờ / lệch frame) |
| `python bench/dres_export.py log "Thi Chinh Thuc.json" query_log.jsonl` | `docs/phan_tich_log.md` — lúc thi ảnh đúng có vào top-30 không; nhóm lỗi A/B/C; thói quen dùng công cụ |
| `python bench/dres_export.py loss "Thi Chinh Thuc.json" scores.csv --log query_log.jsonl` | `docs/diem_bi_mat.md` — đối chiếu công thức chấm với bảng điểm, tương quan với thứ hạng, điểm có thể đạt |
| `python benchmark.py --bench bench/kis_official.jsonl` (Colab, cell 7c) | so biến thể trên đáp án BTC; thêm cột `ảnh R@10 h1…h6` (ảnh đúng vào top-10 ở mốc gợi ý nào) |
| `python bench/replay_log.py --export … --log query_log.jsonl` (Colab, cell 7c) | chạy lại đúng các câu đội đã gõ lúc thi trên hệ thống mới |
| `python bench/report_metrics.py` | `bench/report_metrics.csv` — P@10, MAP, nDCG@10, RBP cùng R@k, MRR của 5 cấu hình trong Bảng 9 của báo cáo; CPU, vài giây |

Biến thể mới trong `benchmark.py`:
- `+ giờ gợi ý` — `src/timehint.py` đọc "buổi sáng", "7 giờ tối", "3h chiều", "sau bữa ăn trưa"… thành khoảng giờ;
  lọc hẳn hoặc cộng điểm. Lưu ý: 15/15 câu KIS có giờ trong gợi ý BTC đều có ảnh đúng trong giờ đọc được (gợi ý giờ thường chỉ xuất hiện ở gợi ý cuối, giây 250) — kiểm tra trên chính bộ dùng
  để đo, nên đây là trần trên của lợi ích.
- `+ ô ảnh` — `build_tiles.py` (Colab, cell 4c): 8 ô 448×448/ảnh. Model ép ảnh 1280×720 xuống 384×384 nên chai nước
  cam (~70 px) chỉ còn ~20×37 px; trong 1 ô còn ~60 px (`docs/figures/o_anh_chai_nuoc_cam.png`).
  Bật trong app bằng `search.tile_weight` sau khi benchmark cho thấy có lợi.

Mức ẢNH (khớp đúng ảnh BTC liệt kê) mới là luật chấm DRES; mức SỰ KIỆN (±30 frame) cho biết "đã tới đúng cảnh,
cần tua frame để chọn đúng ảnh".

## Đo lại không cần model: `--text-cache`

Mã hoá chữ (model SigLIP2 + DFN ~8 GB) chỉ cần làm 1 lần trên Colab. Cell 7c lưu vector mọi câu hỏi + bản dịch ra
`text_cache.npz` (vài chục MB). Tải file đó về máy rồi chạy:

    python benchmark.py --bench bench/kis_official.jsonl --text-cache text_cache.npz --out ket_qua.csv

→ chạy lại mọi biến thể (PRF, làm mượt thời gian, số người, giờ, …) trong vài giây. Câu nào chưa có trong cache thì báo lỗi
kèm cách khắc phục (chạy lại với `--save-text-cache` trên Colab). Chỉnh tham số trên `bench/kis_all.jsonl`, rồi kiểm lại trên
`bench/kis_official.jsonl` (đừng chỉnh thẳng trên bộ đề thi).

## Qwen3-VL trên đề thi (25–28/12)

Mọi lệnh dưới đây: chọn trọng số trên `bench/kis_all.jsonl`, báo số trên `bench/kis_official.jsonl`, chạy được trên CPU
với `--text-cache bench/colab_20261203_v2/text_cache_v2.npz` (vector câu SigLIP2/DFN đã mã hoá sẵn).

| Lệnh | Làm gì / ra file |
|---|---|
| `python bench/rerank_qwen3vl.py candidates / score / eval` | Qwen3-VL-Reranker (cross-encoder) chấm top-K; `eval --scores <file> --k 10` đo mọi file điểm cùng định dạng |
| `python bench/qwen_embed.py` (GPU) → `python bench/qwen_test.py --text-cache bench/text_cache_qwen.npz --no-model` | nhúng 5.000 ảnh bằng Qwen3-VL-Embedding-2B; đo thay DFN / thêm model thứ 3 |
| `python bench/combined_eval.py --config … --out-dir bench/combined` (cell 6 `colab_verify.ipynb`) | đo gộp 2/3 model × cửa sổ đếm, xuất ứng viên cho `rerank_qwen3vl.py --dir` |
| `python bench/verify_ui.py --text-cache …` | lọc theo buổi, số ảnh phải tua, mô phỏng 👍 |

## Đợt 3 (28/12): Qwen embedding + reranker, bộ câu lớn hơn — kết quả ở `docs/nang_cap_dot3.md`

**Bộ câu mới `kis_dev45.jsonl`** — 45 cảnh × 3 mốc gợi ý = 135 câu, dùng để CHỌN cấu hình. Mã cảnh nằm trong
khoảng D00–D63 nhưng không liên tục, vì những ảnh không viết được câu rõ ràng đã bị bỏ. Đọc trước khi tin số:
- Soạn bằng công cụ AI khi xem ảnh lấy ngẫu nhiên, **trước** khi xem kết quả của hệ thống; nhóm chưa soát lại. Không phải câu của BTC.
- Tìm trên cả 5.000 ảnh nên khó hơn `kis_all.jsonl` (chỉ tìm trong 1 batch). Ảnh gần giống mà không ghi trong `targets` vẫn bị tính là sai.
- 3 câu của `kis_all.jsonl` có cùng ảnh đáp án với đề thi: `testcard`–KIS11, `qr_laptop`–KIS09, `face_closeup`–KIS06.

| Lệnh | Làm gì |
|---|---|
| `python bench/final_table.py` | **bảng số cuối**: 2 model → + Qwen → + reranker, khoảng 90%, mức nhiễu, mô phỏng 👍. Đọc `bench/dot3/`, không cần GPU, ~1 phút |
| `python bench/opt_eval.py …` | bộ đo dùng chung cho 3 bộ câu (mức ảnh, mức sự kiện, bootstrap theo cảnh) |
| `python bench/text_variants.py …` (GPU) | dịch câu bằng Qwen3-VL-4B, mã hoá mọi câu cho 3 model |
| `python bench/rerank_opt3.py pool / eval` | gom ứng viên top-K ảnh và sự kiện; chọn K, β của reranker (`--ks`), so với cấu hình đang dùng (`--ref`). Chấm điểm bằng `bench/rerank_qwen3vl.py score` (GPU) |
| `python bench/clip_big.py --models pe_g mc2_g siglip2_g` (GPU, ~50 phút T4) | CLIP cỡ tỷ tham số: thêm hoặc thay cho SigLIP2, DFN → không có lợi |
| `python bench/rerank_k40.py` | xếp lại 40 sự kiện so với 20, ảnh 640 so với 896 px → giữ top-20, 896 px. Không cần GPU, ~10 giây |

Cấu hình luôn được chọn trên dev + tune, mỗi cảnh một phiếu
(`opt_eval.scene_mean`).

`bench/dot3/`: `text_vectors.npz` (vector câu của 3 model, float16), `translations.json` (bản dịch opus-mt), `rerank_scores_2b_vi.json`
(Qwen3-VL-Reranker-2B, câu tiếng Việt, ảnh 896 px, chạy trên T4), `rerank_scores_2b_vi_640.json` (40 sự kiện, ảnh 640 px),
`ket_qua_gpu_29-12.txt` (kết quả in ra của lần chạy 29/12).

## Đợt 4 (30/12): tab hỏi đáp, bản 8B — kết quả ở `docs/nang_cap_dot4.md`

| Lệnh | Làm gì |
|---|---|
| `python bench/qa_text_eval.py [--chi-tiet]` | tab QA nên tìm ảnh bằng câu chữ nào, model nào: 30 câu × 5 cách viết × 2 bộ model. Đọc `bench/dot4/`, không cần GPU, ~10 giây |
| `python bench/qa_bench.py --vlm` (GPU) | tab QA: tìm ảnh bằng chứng, đếm bằng YOLO, trả lời bằng Qwen2.5-VL-3B |
| `python bench/smoke_qwen_t4.py` (GPU) | chạy thử cả cấu hình Qwen: thời gian, VRAM, nhường chỗ cho model hỏi đáp |
| `python bench/chay_8b.py …` (GPU) → `python bench/gop_8b.py <thư mục>` | chấm bản 8B nén 4-bit trên máy có GPU, rồi gộp và so theo luật đã chốt (`docs/nang_cap_dot4.md` mục 5) → không hơn bản 2B |
| `python bench/qa_vlm.py viec / hoi (GPU) / cham` | so các model hỏi đáp trên 36 câu: ảnh đúng, ảnh đầu tiên và 3 ảnh đầu tìm được → Qwen3.5-9B nén 4-bit tốt nhất. Câu trả lời đã lưu ở `bench/dot4/qa_vlm/` |
| `python bench/dot_cuoi.py` | đợt đo cuối: reranker ảnh 1280 px, reranker 8B không nén, Qwen3.5-9B có/không so với cấu hình D → không hướng nào hơn rõ. Đọc điểm ở `bench/dot4/`, CPU, ~12 giây |
| `python bench/cau_ngan.py` | giảm hoặc tắt ô ảnh ở câu ngắn, kiểm trên bộ 135 câu và đề thi → không hơn rõ, giữ nguyên. Không cần GPU, ~20 giây |

`bench/dot4/`: `ket_qua_gpu_30-12.txt` (kết quả in ra của lần chạy T4), `qa_cau.json` (5 cách viết của 36 câu + 6 câu đề thi, bản dịch opus-mt),
`qa_vectors.npz` (vector các câu đó cho 3 model, float16).
