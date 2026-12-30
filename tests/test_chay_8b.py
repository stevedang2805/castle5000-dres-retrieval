"""Bộ chạy 8B trên máy của thành viên (bench/chay_8b.py): chia việc theo số GPU, một phần lỗi không làm mất phần kia. Không cần GPU, không cần mạng."""
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import chay_8b as c  # noqa: E402

T4 = "Tesla T4, 15360 MiB"


@pytest.fixture
def may(tmp_path, monkeypatch):
    """Máy giả kiểu Kaggle: không tải ảnh, không cài thư viện; mỗi bước 8B chỉ ghi file kết quả nhỏ và ghi lại đã chạy trên GPU nào."""
    out, goi = tmp_path / "working/castle5000_8b", []
    monkeypatch.setattr(c, "TAM", tmp_path / "tam")
    monkeypatch.setattr(c, "KAGGLE", True)
    monkeypatch.setattr(c, "noi_luu", lambda drive: (out, True))
    monkeypatch.setattr(c, "cai", lambda: None)
    monkeypatch.setattr(c, "lay_anh", lambda: None)
    monkeypatch.setattr(c, "ram_gb", lambda: 29.0)

    def rerank(bo, out, show, card=0):
        goi.append(("rerank", bo, card, may_.cho()))
        if may_.loi:
            raise c.Dung("reranker hỏng")
        (out / "rerank8b").mkdir()
        (out / "rerank8b/rerank_scores_Qwen3-VL-Reranker-8B_vi.json").write_text("{}")

    def nhung(out, card=0):
        goi.append(("nhung", card, may_.cho()))
        (out / "qwen3vl8b").mkdir()
        np.save(out / "qwen3vl8b/part_0004.npy", np.zeros((2, 4), np.float16))
        np.savez(out / "cau_8b.npz", qwen3vl8b__texts=np.array(["a"]), qwen3vl8b__vecs=np.ones((1, 4), np.float32))

    monkeypatch.setattr(c, "rerank", rerank)
    monkeypatch.setattr(c, "nhung", nhung)

    class May:
        loi, rao = False, None

        def cho(self):  # hai việc phải gặp nhau ở đây thì mới đúng là chạy cùng lúc
            if self.rao:
                self.rao.wait()
            return bool(self.rao)

        def chay(self, gpu, phan="1+2+3"):
            monkeypatch.setattr(c, "gpu", lambda: gpu)
            c.main(phan)
            z = tmp_path / f"working/ket_qua_8b_phan{phan.replace('+', '')}.zip"
            return goi, sorted(zipfile.ZipFile(z).namelist()) if z.exists() else None

    may_ = May()
    return may_


def test_hai_gpu_chay_cung_luc(may, capsys):
    may.rao = threading.Barrier(2, timeout=10)
    goi, zf = may.chay([T4, T4])
    assert sorted(goi) == [("nhung", 1, True), ("rerank", "test,tune,dev", 0, True)]
    assert zf == ["cau_8b_f16.npz", "part_0004.npy", "rerank_scores_Qwen3-VL-Reranker-8B_vi.json"]
    assert "✅ XONG phần 1+2+3" in capsys.readouterr().out


@pytest.mark.parametrize("gpu, ram", [([T4], 29.0), ([T4, T4], 12.7)])
def test_mot_gpu_hoac_it_ram_thi_lan_luot(may, monkeypatch, gpu, ram):
    monkeypatch.setattr(c, "ram_gb", lambda: ram)
    goi, zf = may.chay(gpu)
    assert goi == [("rerank", "test,tune,dev", 0, False), ("nhung", 0, False)] and len(zf) == 3


@pytest.mark.parametrize("gpu", [[T4], [T4, T4]])
def test_mot_phan_loi_van_giu_phan_kia(may, capsys, gpu):
    may.loi = True
    goi, zf = may.chay(gpu)
    ra = capsys.readouterr().out
    assert len(goi) == 2 and zf == ["cau_8b_f16.npz", "part_0004.npy"]
    assert "❌ Chưa xong: reranker hỏng" in ra and "chứa phần đã làm được" in ra and "✅" not in ra


@pytest.mark.parametrize("gpu, chu", [([], "chưa có GPU"), (["Tesla P100-PCIE-16GB, 16384 MiB"], "P100")])
def test_khong_co_gpu_dung_duoc_thi_dung_ngay(may, capsys, gpu, chu):
    goi, zf = may.chay(gpu)
    assert goi == [] and zf is None and chu in capsys.readouterr().out


def test_rut_gon_loi_giu_dong_dau_va_loi_that():
    dai = "Bước X dừng với mã 1. Các dòng cuối:\n" + "\n".join(f"  File {i}" for i in range(12)) + "\nOSError: hết chỗ\nXem thêm…"
    assert c.gon(dai).split("\n     ") == ["Bước X dừng với mã 1. Các dòng cuối:", "…", "OSError: hết chỗ", "Xem thêm…"]
    assert c.gon("Không tải được Batch1.zip\nThử lại") == "Không tải được Batch1.zip\n     Thử lại"


def test_chi_chay_phan_duoc_giao(may):
    assert may.chay([T4, T4], "2")[0] == [("rerank", "dev", 0, False)]


def test_tien_trinh_con_chi_thay_dung_1_gpu(may, tmp_path):
    c.TAM.mkdir()
    rc, duoi = c.chay("thu", [sys.executable, "-c", "import os; print('[thu] card', os.environ['CUDA_VISIBLE_DEVICES'])"], tmp_path, 1)
    assert (rc, duoi) == (0, "[thu] card 1") and not c.DANG_CHAY and (tmp_path / "log_thu.txt").exists()


@pytest.mark.parametrize("tran, gb", [(None, 29.0), ("max", 29.0), (str(12 * 2 ** 30), 12.0)])
def test_ram_lay_theo_gioi_han_cua_may_ao(tmp_path, tran, gb):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc/meminfo").write_text(f"MemTotal:       {29 * 2 ** 20} kB\nMemFree:  1 kB\n")
    if tran:
        (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
        (tmp_path / "sys/fs/cgroup/memory.max").write_text(tran + "\n")
    assert c.ram_gb(tmp_path) == gb


def test_khong_doc_duoc_ram_thi_chay_lan_luot(tmp_path):
    assert c.ram_gb(tmp_path) == 0.0


def test_nut_dung_dung_ca_hai(may, tmp_path):
    c.TAM.mkdir()

    def bam_dung(card):
        while not c.DANG_CHAY:
            time.sleep(0.02)
        raise KeyboardInterrupt

    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        c.lam([("dừng", bam_dung), ("ngủ", lambda k: c.chay("ngu", [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, k))], True)
    assert time.time() - t0 < 30 and not c.DANG_CHAY


def test_qua_gio_thi_tu_dung_va_giu_log(may, monkeypatch, tmp_path):
    (tmp_path / "tam").mkdir()
    monkeypatch.setattr(c, "NHIP", 0.05)
    monkeypatch.setattr(c, "HAN", time.time() + 0.5)
    t = time.time()
    with pytest.raises(c.Dung, match="giờ tự dừng"):
        c.chay("x", [sys.executable, "-c", "import time; print('[x] 3 câu', flush=True); time.sleep(60)"], tmp_path)
    assert time.time() - t < 20 and "[x] 3 câu" in (tmp_path / "log_x.txt").read_text(encoding="utf-8") and not c.DANG_CHAY


def test_thieu_vram_thi_giam_batch(may, monkeypatch, tmp_path):
    monkeypatch.undo()  # dùng lại rerank() thật
    monkeypatch.setattr(c, "TAM", tmp_path)
    monkeypatch.setattr(c, "DL", tmp_path)
    (tmp_path / "rerank_candidates.json").write_text(json.dumps([]))
    lan = []

    def chay(ten, lenh, out, card=0):
        lan.append((lenh[lenh.index("--batch") + 1], card))
        return (1, "torch.OutOfMemoryError: CUDA out of memory") if len(lan) < 3 else (0, "")

    monkeypatch.setattr(c, "chay", chay)
    c.rerank("dev", tmp_path / "ra", False, 1)
    assert lan == [(8, 1), (4, 1), (2, 1)]
