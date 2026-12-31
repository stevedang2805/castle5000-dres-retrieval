# Castle5000 — hệ thống truy vấn ảnh tương tác (KIS / QA) nộp bài lên DRES

Đồ án cuối kỳ môn **Rút trích và truy vấn thông tin (DS314.R11)** — Trường ĐH Công nghệ Thông tin, ĐHQG-HCM.
Giảng viên: TS. Trần Quang Linh. Nhóm **RongChoiw**.

## Thành viên

| STT | Họ tên | MSSV | Phần chính |
|---|---|---|---|
| 1 | Đặng Nguyên Thọ | 24521715 | Chỉ mục ảnh, tab tìm ảnh KIS, lớp bảo vệ nộp bài, phân tích nhật ký thi và so sánh các đội; cùng làm tab hỏi đáp QA |
| 2 | Mai Dương Hải Đăng | 24520253 | Các cải tiến sau thi, bộ câu truy vấn, bộ đo và thử nghiệm mô hình Qwen; cùng làm tab hỏi đáp QA |

## Mô tả ngắn

Cho 5.000 ảnh camera cố định trong một nhà bếp (bộ Castle5000, lấy từ CASTLE 2024) và một câu mô tả tiếng Việt,
hệ thống tìm đúng ảnh được mô tả (task **KIS**) hoặc giúp trả lời câu hỏi về dữ liệu (task **QA**, thường là đếm),
rồi nộp đáp án lên máy chủ **DRES** của cuộc thi.

- **Tìm kiếm:** dense retrieval bằng hai mô hình ảnh–chữ, **SigLIP2 SO400M** (đọc thẳng tiếng Việt) và
  **CLIP DFN-5B ViT-H/14** (tiếng Anh, sau khi dịch Việt → Anh). Điểm hai mô hình chuẩn hoá z-score rồi cộng.
  Câu dài được tách câu; ảnh gần nhau trong ±30 frame gom thành một sự kiện.
- **Sau buổi thi:** ô ảnh (lưới 4×2, cho vật nhỏ), đọc giờ trong câu, ưu tiên số người (YOLO), bảng thuật ngữ dịch,
  phản hồi đúng/sai cảnh, tua frame liền kề, ô chọn buổi trong ngày.
- **Giao diện:** Gradio, hai tab KIS và QA; lớp bảo vệ chặn nộp trùng, nộp nhầm loại task, nộp QA khi bài trước còn chờ chấm.
- **Kết quả buổi thi 01/12/2026:** 7/16 câu KIS, 6/6 câu QA, hạng 13/16. Sau thi, đo trên chính 96 truy vấn của đề thi:
  MRR mức ảnh 0.245 → **0.348** (R@30 0.40 → 0.52).
- **Tuỳ chọn, cần GPU (28/12):** thêm Qwen3-VL-Embedding-2B làm mô hình thứ ba và Qwen3-VL-Reranker-2B xếp lại 20 sự kiện đầu → MRR mức sự kiện
  trên đề thi **0.421 → 0.497**, trên 135 câu mới **0.216 → 0.288**. Bật bằng cell 3b của notebook; mặc định tắt.
  Bảng đầy đủ và các hướng không có lợi: [docs/nang_cap_dot3.md](docs/nang_cap_dot3.md); chạy thử trên T4, bản 8B và tab QA:
  [docs/nang_cap_dot4.md](docs/nang_cap_dot4.md).

```
 Colab GPU (một lần)                                  Máy cá nhân hoặc Colab
 data/Batch*/*.jpg ─► build_index.py ─┐
                      build_tiles.py ─┼─► index/ ───► app.py (Gradio) ─► DRES API v2
                      build_people.py ┘               search_cli.py (dòng lệnh)
```

## Yêu cầu môi trường

- Python **3.10–3.12**, khoảng 10 GB trống (trọng số 2 mô hình ~8 GB tải từ Hugging Face ở lần chạy đầu).
- **Dựng chỉ mục:** nên dùng GPU (Colab T4: ~10–20 phút cho chỉ mục chính, ~25 phút cho ô ảnh, ~20–30 phút cho YOLO).
- **Chạy app / truy vấn / đánh giá:** CPU là đủ (mã hoá một câu ~0.3–1 s; chấm 5.000 ảnh ~4–8 ms).
- Mạng: dịch dùng Google Dịch, không gọi được thì tự dùng mô hình offline `Helsinki-NLP/opus-mt-vi-en`.

## Cài đặt

```bash
git clone https://github.com/stevedang2805/castle5000-dres-retrieval.git
cd castle5000-dres-retrieval
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # có GPU NVIDIA thì bỏ --index-url
pip install -r requirements.txt
python -m pytest tests -q            # kiểm tra cài đặt (không cần ảnh, không cần mô hình)
```

## Dữ liệu

Kho mã không chứa ảnh và chỉ mục (quá lớn). Cần hai thứ:

1. **Ảnh**: `Batch1.zip`, `Batch2.zip`, `Batch3.zip` (5.000 ảnh JPG 1280×720, giờ 08–20) do BTC cuộc thi cấp cho lớp.
   Giải nén vào `data/` để có `data/Batch1/*.jpg`, `data/Batch2/*.jpg`, `data/Batch3/*.jpg`.
2. **Chỉ mục** (`index/`, ~300 MB): tải sẵn thư mục
   [index trên Google Drive](https://drive.google.com/drive/folders/1lwk4gMEHCRIKfdQhsJwMMqIKpKldB6fV)
   và đặt thành `index/` ở thư mục gốc, **hoặc** tự dựng bằng lệnh ở mục dưới. Thư mục gồm:
   `meta.csv` (đường dẫn, giờ, frame của từng ảnh), `emb/siglip2`, `emb/dfn` (vector ảnh),
   `tiles/` (vector 8 ô mỗi ảnh), `people/` (người và vật YOLO phát hiện), `emb/qwen3vl` (chỉ cần khi bật Qwen, cell 3b).

Đường dẫn chỉnh trong `config.yaml` (`data_root`, `index_dir`).

## Lệnh chạy

### 1. Dựng chỉ mục (bỏ qua nếu đã tải `index/`)

```bash
python build_index.py --batch-size 64     # vector ảnh SigLIP2 + DFN -> index/emb/, index/meta.csv
python build_tiles.py --batch-size 16     # vector 8 ô mỗi ảnh       -> index/tiles/
python build_people.py                    # YOLO người + vật          -> index/people/
```

Trên Colab: mở `colab_build_index.ipynb` (cell 1–4c), dữ liệu để trong `MyDrive/dres/`.

### 2. Truy vấn từ dòng lệnh

```bash
python search_cli.py "1 người đàn ông đang sửa camera"
python search_cli.py "Buổi tối, cửa tủ lạnh màu đen mở ra" --k 10
```

### 3. Đánh giá (số liệu trong báo cáo)

```bash
# R@k, MRR, P@10, MAP, nDCG@10 của 5 cấu hình trong Bảng 9 (vài giây)
python bench/report_metrics.py
# từng cải tiến + lưới 144 cấu hình, chọn trên 24 câu tự gán nhãn, báo số trên 96 truy vấn đề thi
python bench/ablation.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
# lọc theo buổi, khoảng cách tua frame, mô phỏng phản hồi 👍
python bench/verify_ui.py --text-cache bench/colab_20261203_v2/text_cache_v2.npz
# Qwen3-VL-Embedding-2B (cần index/emb/qwen3vl: dựng bằng bench/qwen_embed.py trên GPU)
python bench/qwen_test.py --text-cache bench/text_cache_qwen.npz --no-model
# bảng số mới nhất: 2 mô hình -> + Qwen -> + reranker, trên 3 bộ câu (~1 phút)
python bench/final_table.py
# so từng yếu tố (mô hình, trọng số, zsum/RRF, VI/EN, tách câu), có cả mức sự kiện
python benchmark.py --bench bench/kis_official.jsonl --text-cache bench/colab_20261203_v2/text_cache_v2.npz
```

File `text_cache*.npz` lưu sẵn vector của các câu truy vấn nên các lệnh trên **không cần GPU và không tải mô hình chữ**.
Notebook `colab_verify.ipynb` chạy `ablation.py`, `verify_ui.py` và `qwen_test.py` trên Colab.

### 4. Demo giao diện

```bash
python app.py            # mở http://127.0.0.1:7860   (trên Colab: python app.py --share)
```

Không có GPU thì tab KIS vẫn tìm ảnh bình thường; tab QA vẫn tìm cảnh và đếm người, vật bằng YOLO, còn câu hỏi màu, hành động… thì người dùng
xem ảnh rồi tự trả lời (mô hình hỏi đáp Qwen2.5-VL mặc định tắt, notebook Colab tự bật).

Có GPU (Colab T4) thì chạy thêm **cell 3b** của `colab_build_index.ipynb` để bật Qwen embedding + reranker: kết quả hiện ngay như cũ, khoảng 5 giây sau
20 sự kiện đầu tự xếp lại. Thiếu GPU hoặc thiếu chỉ mục Qwen thì app báo rồi chạy bằng 2 mô hình gốc. Cần `sentence-transformers>=5.4`.

Muốn nộp bài thật lên DRES: điền `dres.base_url` và `dres.username` trong `config.yaml`; **mật khẩu nhập lúc chạy,
không ghi vào file** (notebook hỏi bằng `getpass`). Chỉ máy tick "🔓 Tôi là người nộp bài" mới nộp được;
máy khác hiện biểu ngữ "chỉ xem". Kiểm tra kết nối: `python submit.py evals`.

## Ví dụ đầu vào / đầu ra

**Truy vấn KIS** — câu mốc đầu của KIS06 trong đề thi:

```text
$ python search_cli.py "1 người đàn ông đang sửa camera"
Câu: 1 người đàn ông đang sửa camera
Tiếng Anh: A man is fixing the camera.
 1. 20_3449    Batch2/20_3449.jpg     giờ 20  điểm 7.08     <- đáp án của BTC
 2. 14_3505    Batch1/14_3505.jpg     giờ 14  điểm 6.36
 3. 08_1294    Batch1/08_1294.jpg     giờ 08  điểm 5.72
 4. 12_1307    Batch2/12_1307.jpg     giờ 12  điểm 5.64
 5. 08_272     Batch1/08_272.jpg      giờ 08  điểm 5.64
```

Câu có giờ (KIS09, mốc cuối) — hệ thống tự đọc "buổi sáng" và cộng điểm cho ảnh giờ 08–11:

```text
$ python search_cli.py "1 người đàn ông nâng 1 cái máy tính có chứa mã QR code được zoom sát lên camera. Có 4 người trong bức ảnh và vào buổi sáng"
Tiếng Anh: A man lifts a computer containing QR Code that's zoomed into a camera. There are four people in the photo and in the morning.
Giờ đọc từ câu: [8, 9, 10, 11]
 1. 08_353     Batch1/08_353.jpg      giờ 08  điểm 17.18    <- đáp án của BTC
 2. 13_341     Batch3/13_341.jpg      giờ 13  điểm 12.20
 3. 09_1780    Batch1/09_1780.jpg     giờ 09  điểm 8.80
 ...
```

(Chạy trên CPU với chỉ mục đầy đủ, mỗi lệnh khoảng 1 phút, phần lớn là thời gian nạp mô hình. Lần đầu tải thêm khoảng 8 GB trọng số từ Hugging Face.)

**Bài nộp lên DRES** (app tự tạo từ ảnh đã chọn):
- KIS: ảnh `20_3449.jpg` → `{"mediaItemName": "day1_Kitchen_20_3449", "mediaItemCollectionName": "castle5000"}`
- QA: đáp án ngắn → `{"text": "3"}`

**Đánh giá** — dòng cấu hình chốt khi chạy `bench/ablation.py`:

```text
#4 ô ảnh x0.5 + giờ +2.0 + số người +1.0   CHỈNH MRR 0.632 R@10 0.79 | KIỂM (đề thi) MRR 0.348 R@1 0.30 R@10 0.42 R@30 0.52 sự kiện R@10 0.58
```

## Kiểm chứng số liệu trong báo cáo

| Số liệu trong báo cáo | Lệnh | Kết quả đã lưu |
|---|---|---|
| Từng cải tiến, cấu hình chốt (Bảng 9, Hình 7) | `bench/ablation.py` | `bench/ablation_recheck.csv` |
| P@10, MAP, nDCG@10 (Bảng 9) | `bench/report_metrics.py` | `bench/report_metrics.csv` |
| Phản hồi 👍, lọc theo buổi, tua frame (mục 5.4) | `bench/verify_ui.py` | `bench/verify_ui_results.txt` |
| Đo gộp Qwen + reranker trên đề thi (Bảng 13) | `bench/combined_eval.py` | `bench/combined_results.txt` |
| Qwen embedding + reranker trên 3 bộ câu (Bảng 14), mô phỏng 👍 | `bench/final_table.py` | `docs/nang_cap_dot3.md`, `bench/dot3/` |
| Tab QA: cách viết câu để tìm ảnh, mô hình trả lời (30/12) | `bench/qa_text_eval.py` | `docs/nang_cap_dot4.md`, `bench/dot4/` |
| Các hướng thử cuối: ảnh 1280 px, reranker 8B không nén, Qwen3.5-9B có/không (Phụ lục C); giảm ô ảnh ở câu ngắn | `bench/dot_cuoi.py`, `bench/cau_ngan.py` | `docs/nang_cap_dot4.md` mục 8 và 9, `bench/dot4/do_dot_cuoi.txt` |
| Qwen3-VL-Embedding-2B (Bảng 12) | `bench/qwen_embed.py`, `bench/qwen_test.py` | `bench/qwen_test_results.txt` |
| Các cách không hơn: PRF, làm mượt, RRF, một mô hình (Bảng 10) | `benchmark.py`, đặt `tile_weight: 0` trong `config.yaml` | `bench/bang10/` |
| Điểm nếu sửa từng loại lỗi (Bảng 16), tương quan với thứ hạng | `bench/dres_export.py loss` (cần file xuất từ DRES) | `docs/diem_bi_mat.md` |
| Số người YOLO tìm được (13.028 người ở 3.769 ảnh) | `build_people.py` | `bench/colab_20261203_v2/people_v2.csv` |
| Kiểm lại top-10 bằng VLM (0.376, 21.8 giây mỗi câu), tìm chuỗi ATLAS (4/4 so với 2/4) | `benchmark.py --vlm-rerank 10 --chain bench/chain_set.jsonl` (GPU) | `bench/colab_20261203_v2/bench_official_v2.csv` (dòng cuối), `bench_official_v2_chain.csv` |
| Ngưỡng đếm người (20/22 ảnh) | `bench/count_bench.py` | `bench/count_gt.jsonl` |

Ghi chú: ở KIS11 có 7 ảnh giống hệt nhau nên bằng điểm, trong đó chỉ 6 ảnh nằm trong danh sách đáp án. Ảnh nào đứng đầu tuỳ máy,
nên MRR của cấu hình chốt có thể ra 0.348 (số dùng trong báo cáo) hoặc 0.353. Số liệu bảng xếp hạng và log thi lấy từ file xuất của DRES, không nằm trong kho mã
vì chứa thông tin tài khoản các đội.

## Cấu trúc thư mục

```
config.yaml          cấu hình dữ liệu, mô hình, trọng số tìm kiếm, DRES, định dạng nộp
build_index.py       vector ảnh -> index/emb/<model>/, index/meta.csv
build_tiles.py       vector 8 ô mỗi ảnh -> index/tiles/<model>/
build_people.py      YOLO người + vật -> index/people/
app.py               giao diện Gradio (tab KIS, tab QA)
search_cli.py        truy vấn từ dòng lệnh
submit.py            nộp bài / kiểm tra DRES từ dòng lệnh (qua lớp bảo vệ)
benchmark.py         đo R@K, MRR mức ảnh và mức sự kiện
src/search.py        tìm kiếm, gộp z-score, ô ảnh, gom sự kiện, frame lân cận
src/qwen_vl.py       (tuỳ chọn, GPU) Qwen3-VL-Embedding và reranker xếp lại top-20
src/gpu.py           chia VRAM giữa reranker và mô hình hỏi đáp
src/qa.py            nhận loại câu hỏi, tách phần tả cảnh, chuẩn hoá đáp án
src/vlm.py           hỏi đáp trên ảnh bằng Qwen2.5-VL, tuỳ chọn Qwen3.5-9B (GPU)
src/chain.py         tìm chuỗi "A rồi B" (ATLAS)
src/translate.py     dịch Việt -> Anh + bảng thuật ngữ
src/timehint.py      đọc giờ, buổi, số người trong câu
src/guard.py         lớp bảo vệ nộp bài
src/dres.py          client DRES API v2
bench/               bộ câu hỏi có đáp án, các script đo và kết quả đã lưu
tests/               test tự động (pytest)
docs/                kết quả thi, kết quả đo; hướng dẫn đầy đủ từng tính năng: docs/HUONG_DAN_CHI_TIET.md
```
