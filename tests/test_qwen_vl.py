"""Phần Qwen tuỳ chọn: thiếu GPU / thiếu chỉ mục thì app vẫn chạy bằng 2 model cũ; công thức trộn điểm khi xếp lại."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src import qwen_vl
from src.search import SearchEngine


def _index(tmp_path, keys):
    meta = pd.DataFrame([{"relpath": f"Batch1/08_{f}.jpg", "batch": "Batch1", "video": "08", "frame": f, "stem": f"08_{f}"}
                         for f in range(4)])
    meta.to_csv(tmp_path / "meta.csv", index=False)
    for k in keys:
        (tmp_path / "emb" / k).mkdir(parents=True)
        np.save(tmp_path / "emb" / k / "part_0000.npy", np.eye(4, dtype=np.float32))
    return {"index_dir": str(tmp_path), "data_root": str(tmp_path),
            "models": [{"key": "m", "arch": "x", "pretrained": "y", "weight": 1.0},
                       {"key": "qwen3vl", "arch": qwen_vl.EMBED_ID, "pretrained": "hf", "weight": 1.0, "query_lang": "both"}]}


class _Enc:
    def __init__(self, *a, **k):
        pass

    def encode_text(self, texts):
        return np.eye(4, dtype=np.float32)[[len(t) % 4 for t in texts]]


def test_engine_skips_qwen_when_encoder_fails(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("cần GPU")

    monkeypatch.setattr(qwen_vl, "QwenTextEncoder", boom)
    monkeypatch.setattr("src.encoders.OpenCLIPEncoder", _Enc)
    eng = SearchEngine(_index(tmp_path, ["m", "qwen3vl"]))
    assert [m["key"] for m in eng.models] == ["m"]
    assert "BỎ QUA model 'qwen3vl'" in capsys.readouterr().out
    assert eng.text_scores("một người", "a man").shape == (4,)


def test_engine_uses_qwen_when_available(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_vl, "QwenTextEncoder", _Enc)
    monkeypatch.setattr("src.encoders.OpenCLIPEncoder", _Enc)
    eng = SearchEngine(_index(tmp_path, ["m", "qwen3vl"]))
    assert [m["key"] for m in eng.models] == ["m", "qwen3vl"]


def test_engine_skips_qwen_without_index(tmp_path, monkeypatch):
    monkeypatch.setattr("src.encoders.OpenCLIPEncoder", _Enc)
    eng = SearchEngine(_index(tmp_path, ["m"]))  # chưa dựng index/emb/qwen3vl
    assert [m["key"] for m in eng.models] == ["m"]


def test_blend_keeps_order_at_zero_and_follows_reranker_at_one():
    old, new = [3.0, 2.0, 1.0], [0.1, 0.9, 0.5]
    assert list(np.argsort(-qwen_vl.blend(old, new, 0.0))) == [0, 1, 2]
    assert list(np.argsort(-qwen_vl.blend(old, new, 1.0))) == [1, 2, 0]


def test_blend_matches_bench_formula():
    """App và bộ đo (bench/rerank_qwen3vl.py eval) phải dùng cùng công thức."""
    rng = np.random.default_rng(0)
    old, new = rng.normal(size=10), rng.random(10)
    z = lambda x: (x - np.nanmean(x)) / (np.nanstd(x) + 1e-6)  # noqa: E731
    assert np.allclose(qwen_vl.blend(old, new, 0.6), 0.4 * z(old) + 0.6 * z(new), atol=1e-5)


def test_reorder_twice_gives_the_same_list():
    """Lỗi gặp khi thử giao diện 28/12: bấm 'Xếp lại' lần 2 cộng dồn điểm reranker, hạng 1 lại đổi."""
    rng = np.random.default_rng(1)
    rows, scores = list(range(40)), sorted(rng.normal(size=40).tolist(), reverse=True)
    rel = dict(zip(rows, rng.random(40).tolist()))
    once = qwen_vl.reorder(rows, scores, [rel[r] for r in rows[:20]], 0.6)
    assert once[0] != rows and sorted(once[0]) == rows and once[0][20:] == rows[20:]
    assert all(scores[r] == s for r, s in zip(*once[:2]))  # điểm gốc vẫn đi theo đúng ảnh
    again = qwen_vl.reorder(once[0], once[1], [rel[r] for r in once[0][:20]], 0.6)
    assert again[0] == once[0]
    # nới N từ 20 lên 40 sau khi đã xếp lại: y như xếp lại top-40 ngay từ đầu
    assert qwen_vl.reorder(once[0], once[1], [rel[r] for r in once[0]], 0.6)[0] == \
        qwen_vl.reorder(rows, scores, [rel[r] for r in rows], 0.6)[0]


def test_reranker_scores_each_pair_once(monkeypatch):
    r, seen = qwen_vl.QwenReranker({}), []
    monkeypatch.setattr(r, "_score", lambda t, ps: seen.extend(ps) or [len(p) / 10 for p in ps])
    assert r.score("câu", ["a", "bb"]) == [0.1, 0.2]
    assert r.score("câu", ["bb", "ccc", "a", "bb"]) == [0.2, 0.3, 0.1, 0.2] and seen == ["a", "bb", "ccc"]
    r.score("câu khác", ["a"])
    assert seen == ["a", "bb", "ccc", "a"]


def test_reranker_config_defaults_and_empty_query():
    r = qwen_vl.QwenReranker({"enabled": True})
    assert (r.name, r.top_k, r.beta, r.max_side) == (qwen_vl.RERANK_ID, 20, 0.6, 896)
    with pytest.raises(ValueError):
        r.score("  ", ["a.jpg"])
    assert r.model is None  # câu rỗng thì không tải model


def test_blend_all_equal_scores_keeps_original_order():
    assert list(np.argsort(-qwen_vl.blend([1, 1, 1], [0.5, 0.5, 0.5], 0.6), kind="stable")) == [0, 1, 2]


def test_blend_logit_khong_doi_khi_nen_4bit_keo_lech_logit():
    """Nén 4-bit làm mọi logit lệch cùng một lượng: trộn theo logit phải ra đúng thứ tự cũ, trộn theo xác suất thì không chắc."""
    rng = np.random.default_rng(0)
    old, x = rng.normal(size=20), rng.normal(size=20)
    s = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    a, b = (qwen_vl.blend(old, s(x + d), 0.6, True) for d in (0, -1.44))
    assert np.allclose(a, b, atol=1e-6)
    assert not np.allclose(qwen_vl.blend(old, s(x), 0.6), qwen_vl.blend(old, s(x - 1.44), 0.6), atol=1e-3)
    assert np.isfinite(qwen_vl.blend(old[:2], [0.0, 1.0], 0.6, True)).all()


def test_reranker_ban_nen_mac_dinh_tron_theo_logit():
    assert not qwen_vl.QwenReranker({}).logit
    assert qwen_vl.QwenReranker({"quant": "4bit"}).logit
    assert not qwen_vl.QwenReranker({"quant": "4bit", "logit": False}).logit


def test_index_arch_note_in_info_json(tmp_path):
    cfg = _index(tmp_path, ["m", "qwen3vl"])
    (tmp_path / "emb" / "qwen3vl" / "info.json").write_text(json.dumps({"arch": qwen_vl.EMBED_ID, "pretrained": "hf"}))
    eng = SearchEngine(cfg, load_text_models=False)
    assert eng.models[1]["emb"].shape == (4, 4)


def test_engine_can_skip_gpu_model_per_call(tmp_path, monkeypatch):
    calls = []

    class Spy(_Enc):
        def encode_text(self, texts):
            calls.append(len(texts))
            return super().encode_text(texts)

    monkeypatch.setattr(qwen_vl, "QwenTextEncoder", Spy)
    monkeypatch.setattr("src.encoders.OpenCLIPEncoder", _Enc)
    eng = SearchEngine(_index(tmp_path, ["m", "qwen3vl"]))
    a = eng.text_scores("một người", "a man", skip={"qwen3vl"})
    assert not calls  # tab QA: không đụng tới model cần GPU
    b = eng.text_scores("một người", "a man")
    assert calls and a.shape == b.shape


def test_scene_mean_moi_canh_mot_phieu():
    """Cảnh có 3 mốc gợi ý không được nặng gấp 3 cảnh có 1 câu; đề thi không được lọt vào điểm dùng để chọn."""
    from types import SimpleNamespace

    from bench.opt_eval import scene_mean

    b = SimpleNamespace(set=np.array(["dev"] * 3 + ["tune", "test"]), task=np.array(["dev:A"] * 3 + ["tune:x", "test:K"]))
    assert scene_mean(b, [1.0, 1.0, 1.0, 0.0, 9.0]) == 0.5
    assert scene_mean(b, [0.0, 0.3, 0.6, 0.5, 9.0], ("dev",)) == pytest.approx(0.3)


def test_pick_phai_hon_ro_tren_ca_dev_lan_de_thi():
    """Chọn theo dev + tune (không nhìn đề thi), rồi chỉ khuyên đổi khi hơn rõ trên cả hai bộ."""
    from types import SimpleNamespace

    from bench.opt_eval import pick

    n = 20
    b = SimpleNamespace(set=np.repeat(["dev", "test"], n), task=np.array([f"{s}:{i}" for s in ("dev", "test") for i in range(n)]))
    old, dev_only = np.full(2 * n, 4), np.repeat([1, 4], n)
    assert pick(b, old, {"a": np.ones(2 * n)}, "cũ") == "a"
    assert pick(b, old, {"a": dev_only}, "cũ") is None
    assert pick(b, old, {"dev": dev_only, "đề thi": np.repeat([2, 1], n)}, "cũ") is None


def test_reranker_path_sua_repo_khai_bao_lech_thu_muc(tmp_path):
    """Repo Qwen3-VL-Reranker-8B: modules.json ghi 1_CausalScoreHead, thư mục thật là 1_LogitScore."""
    def repo(name, declared):
        d = tmp_path / name
        (d / "1_LogitScore").mkdir(parents=True)
        (d / "1_LogitScore" / "config.json").write_text('{"true_token_id": 9693, "false_token_id": 2152}')
        (d / "modules.json").write_text(json.dumps([{"idx": 0, "path": ""}, {"idx": 1, "path": declared}]))
        return d

    bad, good = repo("bad", "1_CausalScoreHead"), repo("good", "1_LogitScore")
    for _ in range(2):  # nạp lại lần 2 vẫn được
        assert qwen_vl.reranker_path(str(bad)) == str(bad)
    assert json.loads((bad / "1_CausalScoreHead" / "config.json").read_text())["true_token_id"] == 9693
    assert qwen_vl.reranker_path(str(good)) == str(good) and len(list(good.iterdir())) == 2
    (bad / "modules.json").write_text(json.dumps([{"idx": 2, "path": "2_Khac"}]))
    with pytest.raises(FileNotFoundError):
        qwen_vl.reranker_path(str(bad))
    assert qwen_vl.reranker_path() == qwen_vl.RERANK_ID  # bản 2B đang dùng: không gọi mạng


def test_reranker_8b_giu_nguyen_phan_mat_va_lop_cham_diem(monkeypatch):
    """Nén 4-bit mà đụng tới lm_head thì điểm yes/no sai; đưa kèm device thì bitsandbytes báo lỗi khi .to()."""
    seen = {}
    monkeypatch.setattr(qwen_vl, "nf4", lambda dtype, skip, device: {"device_map": {"": device}, "skip": skip})
    monkeypatch.setattr(qwen_vl, "reranker_path", lambda m: m)
    gia = types.SimpleNamespace(CrossEncoder=lambda name, **kw: seen.update(kw, name=name))  # gói tuỳ chọn: máy có thể chưa cài
    monkeypatch.setitem(sys.modules, "sentence_transformers", gia)
    qwen_vl.load_reranker("8B", "fp16", "4bit")
    assert "lm_head" in seen["model_kwargs"]["skip"] and "model.visual" in seen["model_kwargs"]["skip"]
    assert seen["model_kwargs"]["device_map"] == {"": 0} and "device" not in seen
    seen.clear()
    qwen_vl.load_reranker(dtype="fp16")
    assert seen["device"] == "cuda" and "device_map" not in seen["model_kwargs"]
