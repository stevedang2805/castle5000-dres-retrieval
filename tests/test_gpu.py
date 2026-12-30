"""Chia VRAM giữa các model nặng (src/gpu.py): chỉ nhường khi thiếu chỗ, và model bị bỏ tự nạp lại khi cần."""
import threading

import numpy as np
import pytest

from src import gpu, qwen_vl
from src.vlm import VLMAssistant


class Fake:
    def __init__(self, name, gb, card):
        self.name, self.gb, self.card, self.on, self.busy = name, gb, card, False, threading.Lock()

    def load(self, need=None):
        gpu.make_room(self, need or self.gb)
        self.card["used"] += self.gb
        self.on = True
        gpu.loaded(self)

    def unload(self):
        self.card["used"] -= self.gb
        self.on = False


@pytest.fixture
def card(monkeypatch):
    c = {"used": 4.5, "total": 14.7}  # T4 đã có sẵn 2 model câu CLIP
    monkeypatch.setattr(gpu, "_LOADED", [])
    monkeypatch.setattr(gpu, "free_gb", lambda: c["total"] - c["used"])
    monkeypatch.setattr(gpu, "_empty", lambda: None)
    return c


def test_t4_kis_models_fit_together(card):
    enc, rr = Fake("embed", 3.4, card), Fake("rerank", 4.3, card)
    enc.load(4.0)
    rr.load(5.0)
    assert enc.on and rr.on


def test_t4_qa_model_pushes_others_out_and_back(card):
    enc, rr, vlm = Fake("embed", 3.4, card), Fake("rerank", 4.3, card), Fake("vlm", 7.5, card)
    enc.load(4.0)
    rr.load(5.0)
    vlm.load(8.5)
    assert vlm.on and not rr.on and not enc.on and card["used"] <= card["total"]
    enc.load(4.0)  # quay lại KIS
    rr.load(5.0)
    assert enc.on and rr.on and not vlm.on


def test_big_gpu_keeps_everything(card):
    card["total"] = 24.0
    ms = [Fake("embed", 3.4, card), Fake("rerank", 4.3, card), Fake("vlm", 7.5, card)]
    for m, need in zip(ms, (4.0, 5.0, 8.5)):
        m.load(need)
    assert all(m.on for m in ms)


def test_unload_waits_for_running_model(card):
    enc, vlm = Fake("embed", 3.4, card), Fake("vlm", 7.5, card)
    enc.load(4.0)
    done = threading.Event()
    enc.busy.acquire()
    t = threading.Thread(target=lambda: (vlm.load(8.5), done.set()))
    t.start()
    assert not done.wait(0.2) and enc.on  # đang chạy dở thì chưa bị bỏ
    enc.busy.release()
    assert done.wait(2) and not enc.on
    t.join()


def test_text_encoder_reloads_after_unload(monkeypatch):
    monkeypatch.setattr(gpu, "_LOADED", [])
    made = []

    class Emb:
        def __init__(self, *a, **k):
            made.append(1)
            self.net = type("N", (), {"visual": object()})()

        def encode_text(self, texts):
            return np.ones((len(texts), 2), np.float32)

    monkeypatch.setattr(qwen_vl, "QwenEmbedder", Emb)
    enc = qwen_vl.QwenTextEncoder(allow_cpu=True)
    assert enc.emb.net.visual is None and enc.encode_text(["a"]).shape == (1, 2)
    enc.unload()
    assert enc.encode_text(["a", "b"]).shape == (2, 2) and len(made) == 2


def test_heavy_models_share_one_lock():
    vlm = VLMAssistant({})
    assert vlm.lock is gpu.LOCK and vlm.busy is not None
    vlm.model = vlm.processor = object()
    vlm.unload()
    assert vlm.model is None and vlm.processor is None
