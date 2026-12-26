# Bộ test KIS nhỏ (Batch3)

`kis_batch3.jsonl` — 12 câu hỏi kiểu KIS do Claude tự viết sau khi xem ảnh Batch3 (22/11/2026).
`targets` = mọi frame trong Batch3 thoả mô tả (đã xem ±5 frame quanh mỗi khoảnh khắc) — theo luật,
nộp frame nào trong sự kiện cũng đúng.

Giới hạn — đọc trước khi tin số liệu:
- Chỉ 12 câu, chỉ Batch3 (1380 ảnh). Benchmark tự giới hạn tìm kiếm trong Batch3, vì ảnh ở Batch1/2
  có thể cũng khớp mô tả mà chưa ai kiểm tra.
- Do 1 người (Claude) viết và gán nhãn; frame lân cận ngoài ±5 không được kiểm tra hết.
- Câu hỏi thật của BTC có thể khác văn phong. Hãy thêm câu KIS thật đã biết đáp án (từ buổi luyện tập)
  vào file này — đó mới là bộ test đáng tin nhất.
- Câu KIS mẫu trên Viewer ("người đàn ông mở cửa tủ lạnh… thầy Linh áo len xanh") KHÔNG có trong bộ này
  vì chưa có đáp án được DRES xác nhận.

## Bản mở rộng (29/11/2026)

- `kis_all.jsonl` — 24 câu KIS: 12 câu cũ (Batch3) + 12 câu mới trên Batch1/Batch2 (giờ 08, 09, 12, 14, 15,
  16, 18, 20). Câu mới được viết bằng cách **xem ảnh trực tiếp**, không nhìn kết quả tìm kiếm của hệ thống
  (tránh vòng lặp tự xác nhận — bài học AIC26). Mỗi câu vẫn chỉ tìm trong batch của nó (`batch`).
- `qa_set.jsonl` (11 câu QA, Batch1/2) đã được gộp vào `qa_all.jsonl` theo định dạng của `qa_bench.py`
  (thêm `scene`, `scene_en`, `batch`). `qa_all.jsonl` = 25 câu `qa_batch3.jsonl` + 11 câu đó; `qa_bench.py` dùng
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

`qa_batch3.jsonl` — 25 câu hỏi kiểu QA do Claude tự đặt sau khi xem ảnh Batch3 ở độ phân giải gốc (29/11/2026).
Mỗi câu có: `question` (tiếng Việt), `type`, `answer` + `accept` (các cách viết được tính đúng), `evidence` (ảnh
chứa đáp án), `scene` / `scene_en` (mô tả cảnh viết tay để đo phần tìm ảnh), `note`.

Loại câu: đếm người trong 1 cảnh (5), đếm vật ngoài COCO (2: đèn thả, quả dứa), đọc chữ / nhãn hiệu (3: test card,
tạp dề W3C, tủ lạnh Samsung), màu (4), **đang cầm gì (5, trong đó 2 câu hỏi về NHIỀU người: 11_971, 11_1003)**,
đang mở gì (1), vị trí (2), hành động (1), có/không (1), thời gian (1). Thêm ngày 29/11 (lần 2): qa20–qa25.

Giới hạn — đọc trước khi tin số liệu:
- 25 câu, 1 người đặt và tự kiểm (Claude), chỉ Batch3. KHÔNG phải câu hỏi của BTC; văn phong thật có thể khác.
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
| `python bench/dres_export.py loss "Thi Chinh Thuc.json" scores.csv --log query_log.jsonl` | `docs/diem_bi_mat.md` — công thức chấm suy ra từ bảng điểm (R² 0,996) và điểm có thể đạt |
| `python benchmark.py --bench bench/kis_official.jsonl` (Colab, cell 7c) | so biến thể trên đáp án BTC; thêm cột `ảnh R@10 h1…h6` (ảnh đúng vào top-10 ở mốc gợi ý nào) |
| `python bench/replay_log.py --export … --log query_log.jsonl` (Colab, cell 7c) | chạy lại đúng các câu đội đã gõ lúc thi trên hệ thống mới |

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

## Nâng cấp đợt 2 (12/12): model vài tỷ tham số, luật, nhãn mở — kết quả ở `docs/nang_cap_dot2.md`

Mọi lệnh dưới đây: chọn trọng số trên `bench/kis_all.jsonl`, báo số trên `bench/kis_official.jsonl`, chạy được trên CPU
với `--text-cache bench/colab_20261203_v2/text_cache_v2.npz` (vector câu SigLIP2/DFN đã mã hoá sẵn).

| Lệnh | Làm gì / ra file |
|---|---|
| `python bench/person_attrs.py --pretrained <siglip2 .bin>` | nhãn zero-shot từng người (giới tính, 15 màu áo, hoạ tiết) → `index/people/attrs_siglip2.npz` |
| `python bench/yoloe_tags.py --data-root <ảnh> --weights yoloe-11l-seg-pf.pt` | nhãn vật từ vựng mở (4.585 tên) → `index/people/yoloe_objects.csv` (~45 phút CPU) |
| `python bench/upgrade_v2.py --text-cache …` | lưới luật (gender, cloth, obj, alone, oobj) + model thứ 3 (`--q3-key`); `--oracle [--oracle-tile]` = trần của router; ghi thêm `*_ranks.csv` (hạng từng lượt) |
| `python bench/build_metaclip2.py --data-root <ảnh>` | MetaCLIP 2 worldwide (đa ngôn ngữ) → `index/emb/metaclip2b16` + vector câu |
| `python bench/build_qwen3vl.py cand --model <Qwen3-VL-Embedding-2B> --data-root <ảnh>` | Qwen3-VL-Embedding chỉ cho ảnh top-30 (tầng xếp hạng lại, CPU) → `bench/upgrade_v2/rerank_scores_qwen3vl2b.json` |
| `python bench/build_qwen3vl.py images … --device cuda` | (GPU) nhúng cả 5.000 ảnh → `index/emb/qwen3vl2b*` |
| `python bench/rerank_qwen3vl.py candidates / score / eval` | Qwen3-VL-Reranker (cross-encoder) chấm top-K; `eval --scores <file> --k 10` đo mọi file điểm cùng định dạng |
| `python bench/count_window_eval.py --text-cache …` | cửa sổ đếm người [n−lo, n+hi] × trọng số × n tối thiểu (bộ chỉnh không có câu nói số người → đối chiếu thêm `bench/count_gt.jsonl`) |
| `python bench/tile_router_eval.py --text-cache …` | router luật cho trọng số ô ảnh (theo câu có nhắc vật / tả người), chọn trên bộ chỉnh |
| `python bench/qwen_embed.py` (GPU) → `python bench/qwen_test.py --text-cache bench/text_cache_qwen.npz --no-model` | nhúng 5.000 ảnh bằng Qwen3-VL-Embedding-2B; đo thay DFN / thêm model thứ 3 |
| `python bench/combined_eval.py --config … --out-dir bench/combined` (cell 6 `colab_verify.ipynb`) | đo gộp 2/3 model × cửa sổ đếm, xuất ứng viên cho `rerank_qwen3vl.py --dir` |
| `python bench/verify_ui.py --text-cache …` | lọc theo buổi, số ảnh phải tua, mô phỏng 👍 |
| `python bench/nnn_eval.py`, `python bench/clean_query_eval.py` | chuẩn hoá hubness NNN; bỏ câu "Sau đó/Trước đó" khỏi phần CLIP |
| `python bench/vlm_label.py` → `python bench/labels_eval.py --labels …` | (GPU) VLM gắn nhãn JSON từng ảnh → tìm bằng mô tả + luật trên nhãn VLM |
