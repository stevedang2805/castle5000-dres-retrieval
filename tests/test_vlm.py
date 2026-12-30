"""Nạp model hỏi đáp (src/vlm.py) và chấm phép so sánh model (bench/qa_vlm.py). Không tải model, không cần GPU."""
import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import qa_vlm  # noqa: E402

from src import gpu, vlm  # noqa: E402


@pytest.fixture
def nap(monkeypatch):
    """Giả GPU đời `major` rồi trả về các tham số mà VLMAssistant dùng để nạp model."""
    import transformers

    def chay(cfg, major=7):
        ghi = {}
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (major, 5))
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # đúng như T4 thật: báo có vì giả lập được
        monkeypatch.setattr(gpu, "make_room", lambda *a: None)
        monkeypatch.setattr(gpu, "loaded", lambda *a: None)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: types.SimpleNamespace())
        monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained",
                            lambda ten, **k: ghi.update(k, ten=ten) or types.SimpleNamespace(eval=lambda: None))
        vlm.VLMAssistant(cfg).load()
        return ghi

    return chay


@pytest.mark.parametrize("major, kieu", [(7, "float16"), (8, "bfloat16")])
def test_t4_khong_dung_bf16_gia_lap(nap, major, kieu):
    assert nap({}, major)["torch_dtype"] == getattr(torch, kieu)


def test_ep_kieu_so_va_nen_4bit(nap):
    assert nap({"dtype": "bf16"})["torch_dtype"] == torch.bfloat16
    k = nap({"model": "x/y-9B", "quant": "4bit"})
    q = k["quantization_config"]
    assert k["ten"] == "x/y-9B" and q.load_in_4bit and q.bnb_4bit_compute_dtype == torch.float16 and "visual" in q.llm_int8_skip_modules


def test_tat_che_do_suy_nghi():
    v = vlm.VLMAssistant({})
    v.processor = types.SimpleNamespace(apply_chat_template=lambda m, **k: json.dumps(k))
    assert json.loads(v._prompt([]))["enable_thinking"] is False


def test_cham_dem_dung_va_bao_cau_hong(tmp_path, capsys):
    cau = qa_vlm.cau_hoi()
    dung = {it["id"]: str(it["accept"][0]) for it in cau}
    for t, sua in (("goc", {cau[0]["id"]: "sai bét", cau[1]["id"]: "!!!!"}), ("moi", {})):
        (tmp_path / f"{t}.json").write_text(json.dumps({"model": f"x/{t}", "quant": "", "dtype": "torch.float16", "vram_gb": 1, "giay": {},
                                                        "tra_loi": {"bang_chung": {**dung, **sua}}}), encoding="utf-8")
    qa_vlm.cham(types.SimpleNamespace(files=[str(tmp_path / "goc.json"), str(tmp_path / "moi.json")], goc="goc", chi_tiet=False))
    o = capsys.readouterr().out
    assert "đúng 34/36" in o and "đúng 36/36" in o and "HỎNG 1 câu" in o and "thêm đúng 2, mất 0" in o


def test_kiem_dinh_dau():
    assert qa_vlm.dau(0, 0) == 1 and qa_vlm.dau(5, 5) == 1 and abs(qa_vlm.dau(8, 0) - 2 / 256) < 1e-9


def test_nen_san_mot_lan(tmp_path, monkeypatch):
    lan = []

    def load(self):
        assert self.quant == "4bit"
        lan.append(self.name)
        self.model = self.processor = types.SimpleNamespace(save_pretrained=lambda d: (d.mkdir(exist_ok=True), (d / "a.json").write_text("{}")))

    monkeypatch.setattr(vlm.VLMAssistant, "load", load)
    ra = tmp_path / "ban_nen"
    ra.mkdir()  # bản dở của lần trước: chưa có xong.txt nên phải làm lại
    (ra / "do_dang").write_text("x")
    for _ in range(2):
        assert vlm.nen_san("x/y-9B", str(ra)) == str(ra)
    assert lan == ["x/y-9B"] and (ra / "xong.txt").exists() and not (ra / "do_dang").exists() and not (tmp_path / "ban_nen_tam").exists()
