# Kế hoạch: nâng cấp 2 model truy vấn chính bằng model nhúng vài tỷ tham số

_Viết 12/12/2026 để một model / phiên khác thực hiện. Đọc kèm `docs/nang_cap_dot2.md` (kết quả đợt 2) và
`bench/README.md` (lệnh). Mọi con số ở đây đã đo; chỗ nào chưa chắc ghi "(kiểm tra)"._

> **Cập nhật 26/12:** Bước 1–2 cho bản 2B đã xong (nhóm chạy 25/12, `bench/qwen_embed.py` / `qwen_test.py`, ảnh 960 px):
> thêm Qwen làm model thứ 3 đạt đề thi 0,348 → 0,386, bộ chỉnh 0,632 → 0,670 → **qua cổng** ở Bước 3
> (`nang_cap_dot2.md` 3.11). Còn lại: đo gộp với reranker và cửa sổ đếm mới, chỉnh lại trọng số ô ảnh / giờ / số người
> cho 3 model, Bước 4–6.

## 0. Vì sao còn phải làm

- Hệ thống có **2 model truy vấn**, gộp z-score (`config.yaml` → `models:`):
  - **SigLIP2 so400m**: `ViT-SO400M-16-SigLIP2-384`, webli; đọc cả câu Việt lẫn câu dịch Anh.
  - **DFN**: `ViT-H-14-378-quickgelu`, dfn5b; chỉ đọc tiếng Anh.

  Cộng thêm ô ảnh 0,5, giờ 2,0 và số người 1,0 (cửa sổ [n−1, n]). Kết quả: đề thi (96 lượt) MRR **0,360**, bộ chỉnh
  (24 câu) **0,632**. Với cửa sổ cũ [n−3, n+1] thì đề thi là 0,353.
- Từng model đứng một mình (cosine thô):
  - SigLIP2: bộ chỉnh 0,303 (câu Việt) / 0,288 (câu Anh); đề thi 0,176 / 0,211.
  - DFN (câu Anh): bộ chỉnh 0,322, đề thi 0,224.
  - MetaCLIP 2 B/16: kém hơn cả hai → âm (mục 3.4).
- **Qwen3-VL-Embedding-2B mới chỉ được thử làm tầng xếp hạng lại top-30**, chạy CPU, ảnh 640 px (mục 3.5): bộ chỉnh
  0,631 → 0,681 nhưng đề thi 0,350 → 0,274. Thử như vậy **chưa trả lời** câu "thay / gộp model truy vấn chính bằng Qwen
  vài tỷ tham số", vì:
  1. Xếp hạng lại không kéo được ảnh ngoài top-30 vào. Trong khi đó 46/96 lượt có đáp án nằm ngoài top-30
     (R@30 = 0,521). Muốn có lợi về recall thì phải nhúng **cả 5.000 ảnh**.
  2. Ảnh 640 px làm mất vật nhỏ (dứa, thớt, mã QR); Qwen3-VL đọc được ảnh 896–1280 px.
  3. SigLIP2 chỉ đọc 64 token, cắt mất 6/16 câu đầy đủ. DFN chỉ đọc 77 token và chỉ tiếng Anh, nên phụ thuộc bản dịch
     (lỗi "quả thơm" → "scented fruit"). Qwen đọc tới 32K token và hiểu tiếng Việt.

## 0b. Chạy ở đâu — GPU Kaggle / Colab, mục tiêu chính là THAY CẢ 2 MODEL

- Hệ thống thật chạy trên **Colab GPU** (app + chỉ mục ở `MyDrive/dres`), không chạy trên máy cá nhân. Vì vậy giới hạn
  "máy không có GPU" **không áp dụng**:
  - mã hoá câu lúc dùng app cũng chạy trên GPU → dùng được cả model 8B (nén 4-bit);
  - T4 16 GB chứa đủ SigLIP2 giant (fp16) + Qwen3-VL-Embedding-8B 4-bit — kiểm lại VRAM khi nạp thật.
- **Kaggle** dùng để nhúng ảnh (đỡ tốn quota Colab): GPU T4 ×2 hoặc P100, khoảng 30 giờ GPU/tuần (kiểm tra lại quota
  của tài khoản). Cách làm:
  1. Tải ảnh Batch1–3 lên thành Kaggle Dataset riêng tư (đọc ở `/kaggle/input/...`).
  2. Bật Internet cho notebook để tải model từ HF.
  3. Chạy mỗi model trên một GPU (`CUDA_VISIBLE_DEVICES=0` / `1`) → 2 model chạy song song.
  4. Ghi ra `/kaggle/working/`, tải về hoặc đẩy lên Drive, rồi đặt vào `index/emb/<key>`.
- **Đường chính:** thay cả SigLIP2 và DFN bằng 2 model lớn (các cặp ở Bước 5, có dựng lại ô ảnh). Phép đo từng model
  riêng ở Bước 2 chỉ để biết model nào góp phần, **không phải điều kiện** để thử cặp mới. Chạy song song: Kaggle GPU 0
  chạy Qwen3-VL-Embedding, GPU 1 chạy SigLIP2 giant, sau đó PE-Core-bigG / MetaCLIP 2 giant.
- Vẫn phải qua cổng ở Bước 3 trước khi đổi `config.yaml`. Lý do: mô hình lớn đã từng thua trên đề thi (mục 0), nên
  cặp mới thắng hay thua phải để số đo quyết định.

## 0c. Kết quả reranker (đã xong 12/12)

Qwen3-VL-Reranker-2B xếp lại top-10: bộ chỉnh 0,631 → 0,718, đề thi 0,350 → 0,371 (R@1 0,312 → 0,333) → **qua cổng**
(mục 3.10 của nang_cap_dot2). Việc thêm: (1) đo tốc độ trên T4; (2) thử top-20/30 trên GPU (cell 7h phần B); (3) thử
bản Reranker-8B; (4) nếu nhanh đủ thì tích hợp vào app như một bước sau lượt tìm đầu, β = 0,7 — hỏi người dùng trước.
Mục 1.1 bên dưới đã xong.

## 1. Việc dở dang — làm trước

1. **Qwen3-VL-Reranker-2B (top-10, CPU) đang chạy nền** (task `bagabs76w`).
   - Log: `bench/upgrade_v2/reranker_cpu.log`. File ra: `bench/upgrade_v2/rerank_scores_Qwen3-VL-Reranker-2B.json`.
   - File ra ghi tiếp được: nếu tiến trình bị dừng thì chạy lại đúng lệnh cũ:
     `python -u bench/rerank_qwen3vl.py score --model E:/AIC/models/Qwen3-VL-Reranker-2B --data-root E:/HK5/IR/doan/data --device cpu --k 10 --max-side 640 --batch 2 --lang vi --threads 14`
   - Xong thì đo: `python bench/rerank_qwen3vl.py eval --scores bench/upgrade_v2/rerank_scores_Qwen3-VL-Reranker-2B.json --k 10 --lang vi`.
     So với mốc "trước rerank" trong top-10: bộ chỉnh 0,631, đề thi 0,350. Ghi kết quả vào dòng 10 của bảng mục 0 và
     mục 3.10 trong `docs/nang_cap_dot2.md`.
2. Người dùng **chưa xác nhận** giữ `search.count_window: [1, 0]` trong `config.yaml` (giá trị cũ [3, 1]). Phải hỏi
   lại, không tự quyết.

## 2. Ứng viên

| Model | Thay cho | Cỡ | Tiếng Việt | Giấy phép | Chạy ở đâu | Ưu tiên |
|---|---|---|---|---|---|---|
| **Qwen3-VL-Embedding-2B** | DFN (hoặc cả hai) | 2B | có (33 ngôn ngữ) | Apache-2.0 | Colab T4, fp16 | **1** |
| Qwen3-VL-Embedding-8B | DFN / SigLIP2 | 8B | có | Apache-2.0 | T4 nén 4-bit | 2 (khi bản 2B có triển vọng) |
| SigLIP2 giant `ViT-gopt-16-SigLIP2-384` (kiểm tra tên) | SigLIP2 so400m | ~1–2B (ước) | như so400m | Apache-2.0 | T4 | 3 — cùng open_clip, chỉ đổi config |
| Perception Encoder `PE-Core-bigG-14-448` (kiểm tra tên) | DFN | ~2B (ước) | chủ yếu tiếng Anh | (kiểm tra) | T4 | 4 |
| MetaCLIP 2 worldwide giant-378 | DFN | ViT-bigG | có (300+ ngôn ngữ) | (kiểm tra) | T4 — cell 7h phần E đã viết | 5 |
| GME-Qwen2-VL-2B/7B | — | 2B / 7B | "không đảm bảo" (chỉ huấn luyện tiếng Anh) | Apache-2.0 | T4 | tuỳ chọn |

Không dùng jina-embeddings-v4 (giấy phép Qwen Research License, chỉ cho nghiên cứu). Trước khi chạy, kiểm tra tên
model: `open_clip.list_pretrained()` và model card trên HF.

## 3. Các bước

### Bước 1 — Colab T4: nhúng cả 5.000 ảnh bằng Qwen3-VL-Embedding-2B (cell 7h, phần A)

- **Người dùng** upload lại `E:/HK5/IR/doan/dres_retrieval.zip` (67 file, làm lại ngày 12/12) lên `MyDrive/dres/`
  trước khi chạy.
- Lệnh có sẵn trong cell:
  - `python bench/build_qwen3vl.py images --data-root <ảnh> --device cuda --dtype float16 --max-side 896 --key qwen3vl2b_896`
  - `python bench/build_qwen3vl.py texts --device cuda --dtype float16 --out <...>/qwen3vl_text_cache.npz`

  Chạy `--limit 16` trước để đo tốc độ.
- **Sửa nhỏ `build_qwen3vl.py`**: thêm cờ `--prompt` cho câu chỉ dẫn phía câu truy vấn, để tạo 3 bộ vector câu, mỗi bộ
  một file cache riêng (phía ảnh giữ nguyên):
  - P0 (đang dùng): "Retrieve images that match the user's description of a scene."
  - P1: "Find the frame from a fixed kitchen camera that matches this description."
  - P2: không có câu chỉ dẫn.
- (Tuỳ chọn, nếu còn GPU) nhúng thêm bản 1280 px với `--key qwen3vl2b_1280` để xem độ phân giải có giúp thấy vật nhỏ.
- Kết quả để ở `MyDrive/dres/upgrade_v2/emb_qwen3vl2b_896/`. Mỗi part phải ≤ 10 MB, vì connector Drive không đọc được
  file lớn hơn (250 ảnh × 2048 chiều × 4 byte ≈ 2 MB là được). Sau đó chép về `index/emb/qwen3vl2b_896/` trên máy.

### Bước 2 — Đo trên máy (CPU, vài phút): từng model riêng, thay thế, gộp

- Viết **`bench/model_swap_eval.py`** (script mới):
  1. Lấy điểm **từng model riêng**: SigLIP2 (câu Việt + Anh như config), DFN (câu Anh), Qwen (câu Việt / Anh / cả hai).
     Chuẩn hoá z-score giống `SearchEngine.fuse` / `text_scores` trong `src/search.py`. Vector câu SigLIP2/DFN lấy từ
     `bench/colab_20261203_v2/text_cache_v2.npz` qua `benchmark.load_text_cache`; dùng lại `bench/ablation.py` khi được.
  2. Thử lưới trọng số w_sig, w_dfn, w_q ∈ {0; 0,5; 1; 1,5; 2}, bỏ tổ hợp toàn 0. Giữ ô ảnh 0,5 / giờ 2 / số người như
     config. Chọn trên bộ chỉnh, báo trên đề thi.
  3. **Bắt buộc in** các dòng: gốc (1, 1, 0); thay DFN (1, 0, 1); thay SigLIP2 (0, 1, 1); chỉ Qwen (0, 0, 1); gộp 3 model
     (cấu hình tốt nhất trên bộ chỉnh).
  4. Mỗi dòng in MRR, R@1, R@5, R@10, R@30, MRR theo mốc gợi ý h1…h6 và R@10 mức sự kiện. Ghi hạng từng lượt ra
     `*_ranks.csv`, giống `upgrade_v2.py`.
- **Kênh ô ảnh** hiện vẫn là của SigLIP2 + DFN. Khi "thay model", báo 2 bản: một bản giữ kênh ô cũ, một bản tắt ô (tile 0)
  để thấy riêng sức của model mới.
- Cùng script, đo thêm:
  - Qwen đọc câu Việt / bản dịch Anh / cả hai.
  - 3 câu chỉ dẫn P0–P2 (chọn trên bộ chỉnh).
  - Đưa cả câu vào Qwen (đọc được câu dài) so với tách câu con như đang làm cho SigLIP2.
  - 896 px so với 1280 px, nếu có bản 1280.
- Đối chiếu nhanh kiểu "cộng thêm model thứ 3" bằng lệnh có sẵn:
  `python bench/upgrade_v2.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz --q3-key qwen3vl2b_896 --q3-cache <cache> --q3-mode vi --only q3`

### Bước 3 — Cổng quyết định (định trước; không sửa sau khi đã nhìn số)

- **Bật** cấu hình mới chỉ khi thoả **tất cả**:
  - bộ chỉnh MRR ≥ gốc − 0,005;
  - đề thi MRR ≥ gốc + 0,01;
  - h1 trên đề thi không giảm quá 0,02;
  - R@30 không giảm.
- Chênh lệch dưới 0,02 MRR coi là ngang nhau (đề thi chỉ có 96 lượt). Lần thử cascade trước, bộ chỉnh tăng mà đề thi
  giảm, tụt mạnh nhất ở h1 (gợi ý ngắn) → phải xem kỹ h1.
- Đạt → làm Bước 4 (8B), rồi Bước 6 (tích hợp app; hỏi người dùng trước khi sửa `config.yaml`).
- Dù đạt hay không, vẫn làm Bước 4 và Bước 5 (thay cả 2 model). Cổng này chỉ quyết định cấu hình nào được đưa vào
  app, không quyết định có thử tiếp hay không.

### Bước 4 — Qwen3-VL-Embedding-8B nén 4-bit (cell 7h, phần C)

- `python bench/build_qwen3vl.py images --model Qwen/Qwen3-VL-Embedding-8B --quant 4bit --device cuda --max-side 896 --key qwen3vl8b_896`,
  thêm lệnh `texts` với cùng model. Khoảng 60–90 phút trên T4. Đo như Bước 2.
- App chạy trên Colab GPU nên dùng được 8B. Đo thời gian mã hoá 1 câu trên T4, mục tiêu dưới 0,5 giây.

### Bước 5 — CLIP lớn hơn, cùng họ (đổi config, không cần code mới)

- Thay SigLIP2 so400m bằng SigLIP2 giant; thay DFN bằng PE-Core-bigG hoặc MetaCLIP 2 giant. Kiểm tra tên trước:
  `python -c "import open_clip; print([p for p in open_clip.list_pretrained() if 'SigLIP2' in p[0] or 'PE-Core' in p[0]])"`
- Nhúng ảnh trên Colab bằng `build_index.py`. Viết một config riêng (vd `config_big.yaml`), **không sửa `config.yaml`
  chính**. Làm thêm ô ảnh bằng `build_tiles.py` nếu còn thời gian: 8 ô × 5.000 ảnh = 40.000 ảnh cắt, tức lâu gấp
  khoảng 8 lần.
- Vector câu: mã hoá lại câu của đề thi và bộ chỉnh bằng model mới trên Colab, theo cách đã tạo
  `bench/colab_20261203_v2/text_cache_v2.npz` → ra cache mới. Đo bằng `model_swap_eval.py`.
- **Thay cả 2 model cùng lúc** — bắt buộc có trong bảng kết quả, kể cả khi từng model mới đứng riêng không thắng:
  - (A) SigLIP2 giant + Qwen3-VL-Embedding (2B hoặc 8B);
  - (B) SigLIP2 giant + PE-Core-bigG (hoặc MetaCLIP 2 giant);
  - (C) Qwen3-VL-Embedding-8B + PE-Core-bigG.

  Với mỗi cặp, đo hai bản: (1) giữ kênh ô ảnh cũ; (2) dựng lại ô ảnh bằng chính 2 model mới (`build_tiles.py`). Lý do:
  ô ảnh đang góp phần lớn vào mức tăng MRR 0,245 → 0,353, nên thay model mà bỏ ô thì so sánh không công bằng. Giữ đúng
  nguyên tắc 1 model đọc được tiếng Việt + 1 model mạnh tiếng Anh, và 2 model khác họ để bổ sung cho nhau.

### Bước 6 — Tích hợp app (chỉ khi qua cổng ở Bước 3 **và** người dùng đồng ý)

- `src/search.py`: thêm loại model mã hoá câu bằng sentence-transformers cho Qwen3-VL-Embedding. Model nạp lười, chỉ
  khi cần. Ảnh lấy từ `index/emb/<key>`. Trong `models:` của config có `weight` và `query_lang: vi`.
- Đo trên Colab T4: thời gian mã hoá 1 câu, VRAM khi nạp cả 2 model mới, thời gian khởi động app. Phải có đường lui:
  thiếu model hoặc embedding thì app vẫn chạy với SigLIP2 + DFN.
- Nhớ upload lại `index/emb/<key>` (cả ô ảnh) mới lên `MyDrive/dres/index/` và cập nhật zip code.
- Thêm test cho đường nạp model (số chiều, chuẩn hoá). `python -m pytest -q` phải qua hết (hiện 121 test).

### Bước 7 — Ghi kết quả

- `docs/nang_cap_dot2.md`:
  - thêm mục 3.11 "Thay / gộp 2 model truy vấn chính": bảng từng model đứng một mình, bảng thay thế / gộp, số theo
    mốc gợi ý, kết luận;
  - thêm 1–3 dòng vào bảng mục 0.
- `README.md`: thêm vào bảng "Đợt 2". `bench/README.md`: thêm script mới.
- Làm lại `dres_retrieval.zip` (nằm ngoài repo): các file đang có trong zip cũ + các file mới, đặt dưới thư mục gốc
  `dres_retrieval/`.

## 4. Thời gian ước tính

| Việc | Ở đâu | Thời gian |
|---|---|---|
| Bước 1 (2B, 896 px, 3 bộ câu chỉ dẫn) | Colab T4 | 40–60 phút |
| Bước 2 (viết script + đo) | máy | 1–2 giờ viết, vài phút chạy |
| Bước 4 (8B nén 4-bit) | Colab T4 | 60–90 phút |
| Bước 5 (mỗi CLIP lớn, chưa tính ô ảnh) | Colab T4 | 20–40 phút / model (ước — đo bằng `--limit` trước) |
| Bước 6 (tích hợp app) | máy | 1–2 giờ |

## 5. Quy tắc cho người / model thực hiện

- **Cách làm việc**
  - Trả lời người dùng bằng tiếng Việt.
  - Chọn tham số trên bộ chỉnh (`bench/kis_all.jsonl`), báo số trên đề thi (`bench/kis_official.jsonl`). Nếu đã lỡ nhìn
    số đề thi trước khi chọn thì ghi rõ trong tài liệu.
  - Không sửa `config.yaml` khi chưa hỏi người dùng.
  - Không commit / push khi chưa được yêu cầu.
  - Chỉ dừng tiến trình do chính mình chạy.
- **An toàn & riêng tư**
  - Không bao giờ nộp bài lên DRES.
  - Không lưu mật khẩu DRES hay session id vào file.
  - Không chia sẻ link gradio.live / trycloudflare.
  - Không đưa vào repo: `Thi Chinh Thuc.json`, file điểm CSV, `query_log.jsonl`, `submissions.jsonl`.
  - Không ghi tên đăng nhập DRES hay tên thành viên đội khác vào tài liệu.
- **Máy cá nhân**
  - i7-13700H, 32 GB RAM, Iris Xe (không có CUDA); `HF_HOME=E:\AIC\hf_cache`.
  - Model đã tải về `E:\AIC\models\`: Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B,
    `siglip2/open_clip_pytorch_model.bin`, `yoloe/`.
  - Ảnh nằm ở `E:\HK5\IR\doan\data\Batch1-3`.
  - Tải HF trên máy hay bị treo → tải chia đoạn bằng curl.
  - Tokenizer SigLIP2 cần mạng: đừng đặt `HF_HUB_OFFLINE=1` khi nạp model.
  - In tiếng Việt trên Windows: đặt `PYTHONIOENCODING=utf-8`.
