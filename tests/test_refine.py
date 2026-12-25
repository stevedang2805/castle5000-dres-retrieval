"""PRF, làm mượt thời gian, ưu tiên số người (src/search.py) — index giả, không cần model."""
import numpy as np
import pandas as pd
import pytest

from src.search import SearchEngine, add_count_prior, load_person_counts


class FakeEnc:
    def encode_text(self, texts):
        out = []
        for t in texts:
            v = np.array([("cup" in t) * 1.0, ("plate" in t) * 1.0, 0.01, 0.0], np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


@pytest.fixture
def engine(tmp_path):
    n = 12
    vids = ["08"] * 6 + ["09"] * 6
    meta = pd.DataFrame({"relpath": [f"B/{v}_{i}.jpg" for i, v in enumerate(vids)], "batch": "B", "video": vids,
                         "frame": list(range(n)), "stem": [f"{v}_{i}" for i, v in enumerate(vids)]})
    E = np.zeros((n, 4), np.float32)
    E[:, 2] = 1.0                    # nền: không có gì
    E[1] = [1.0, 0.0, 0.0, 1.0]      # ảnh 1: cốc rõ + cảnh bếp (trục 3)
    E[2] = [0.8, 0.4, 0.0, 1.0]      # ảnh 2: cùng cảnh, cốc lẫn đĩa
    E[3] = [0.1, 0.0, 0.0, 1.0]      # ảnh 3: cùng cảnh bếp nhưng cốc bị che -> chữ gần như không thấy
    E[8] = [0.6, 0.0, 0.8, 0.0]      # ảnh 8 (giờ 09): hơi giống cốc nhưng cảnh khác hẳn
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    (tmp_path / "emb" / "m").mkdir(parents=True)
    np.save(tmp_path / "emb" / "m" / "part_00000000.npy", E)
    meta.to_csv(tmp_path / "meta.csv", index=False)
    cfg = {"index_dir": str(tmp_path), "data_root": str(tmp_path),
           "models": [{"key": "m", "arch": "x", "pretrained": "y", "weight": 1.0, "query_lang": "en"}]}
    return SearchEngine(cfg, encoder_factory=lambda m: FakeEnc())


def test_refine_defaults_off(engine):
    s = engine.text_scores("", "a cup")
    assert engine.refine(s) is s  # config không có khoá nào -> không đổi, không sao chép


def test_prf_pulls_in_same_scene(engine):
    s = engine.text_scores("", "a cup")
    assert np.argmax(s) == 1
    r0 = list(np.argsort(-s)).index(3)
    s2 = engine.refine(s, prf_weight=3.0, prf_k=1)
    r1 = list(np.argsort(-s2)).index(3)
    assert r1 < r0                       # ảnh 3 cùng cảnh với top-1 -> được kéo lên trên ảnh 8 khác cảnh
    assert list(np.argsort(-s2)).index(8) > r1
    assert np.argmax(s2) == 1            # top-1 vẫn giữ


def test_temporal_smooth_averages_neighbours_in_same_hour(engine):
    s = np.zeros(12, np.float32)
    s[2] = 6.0
    out = engine.temporal_smooth(s, window=1, gamma=1.0)
    assert out[1] == pytest.approx(2.0) and out[2] == pytest.approx(2.0) and out[3] == pytest.approx(2.0)
    assert out[0] == 0.0 and out[4] == 0.0
    s = np.zeros(12, np.float32)
    s[5] = 6.0                            # ảnh cuối giờ 08: không lan sang đầu giờ 09 (ảnh 6)
    assert engine.temporal_smooth(s, 1, 1.0)[6] == 0.0
    assert engine.temporal_smooth(s, 1, 0.0) is s


def test_smoothing_rescues_noisy_frame(engine):
    s = np.zeros(12, np.float32)
    s[[1, 3]] = 5.0                       # ảnh 2 (giữa) bị nhiễu thấp dù cùng sự kiện
    assert np.argmax(s) != 2 and np.argmax(engine.temporal_smooth(s, 1, 1.0)) == 2


def test_count_prior_only_for_large_counts():
    sc = np.zeros(5, np.float32)
    counts = np.array([0, 2, 7, 9, 10])
    out = add_count_prior(sc, counts, 10, 1.0)
    assert list(out) == [0, 0, 1, 1, 1]                 # 7..11 người
    assert add_count_prior(sc, counts, 2, 1.0) is sc    # 'n người' nhỏ không nói lên gì -> bỏ qua
    assert add_count_prior(sc, None, 10, 1.0) is sc and add_count_prior(sc, counts, None, 1.0) is sc
    assert add_count_prior(sc, counts, 10, 0) is sc


def test_load_person_counts(tmp_path):
    (tmp_path / "people").mkdir()
    pd.DataFrame({"row": [0, 0, 0, 2], "conf": [0.9, 0.5, 0.2, 0.31]}).to_csv(tmp_path / "people" / "people.csv", index=False)
    assert list(load_person_counts(tmp_path, 4)) == [2, 0, 1, 0]
    assert load_person_counts(tmp_path / "nope", 4) is None


def test_text_cache_roundtrip(engine, tmp_path):
    import pytest as _pt

    from benchmark import load_text_cache, save_text_cache

    s_live = engine.text_scores("", "a cup")
    f = tmp_path / "tc.npz"
    save_text_cache(engine, f, {"cốc": "a cup"})
    save_text_cache(engine, f, {"đĩa": "a plate"})          # ghi lần 2 gộp với lần 1, không mất
    eng2 = SearchEngine(engine.cfg, load_text_models=False)
    tr = load_text_cache(eng2, f)
    assert tr == {"cốc": "a cup", "đĩa": "a plate"}
    assert np.allclose(eng2.text_scores("", "a cup"), s_live)    # cùng điểm khi không có model chữ
    with _pt.raises(KeyError, match="text-cache"):
        eng2.text_scores("", "a plate")                          # câu chưa lưu -> báo rõ cách khắc phục


def test_feedback_scores_basic(engine):
    assert list(engine.feedback_scores([], [])) == [0.0] * engine.N
    assert np.allclose(engine.feedback_scores([1]), engine.image_scores(1))
    assert np.allclose(engine.feedback_scores([], [8]), -engine.image_scores(8))
    assert np.allclose(engine.feedback_scores([1], [8]), engine.image_scores(1) - engine.image_scores(8))
    assert np.allclose(engine.feedback_scores([1, 2]), (engine.image_scores(1) + engine.image_scores(2)) / 2)


def test_feedback_rescues_same_scene_over_wrong_scene_distractor(engine):
    """Câu chữ 'a cup' bị chai che ở ảnh 3 (cùng cảnh bếp với ảnh 1) nên chấm thấp, còn ảnh 8 (cảnh khác, không
    liên quan) lại chấm cao hơn cả 2 ảnh cùng cảnh bếp (2, 3) nhờ trùng concept 'cup' một phần -> 👍 ảnh 1 (rõ cốc,
    cùng cảnh với ảnh 2, 3) phải kéo CẢ 2 ảnh đó vượt lên trên ảnh 8 (đúng như đo trên đề thi thật: top-5 36% -> 52%,
    docs/ket_qua_ablation.md)."""
    s = engine.text_scores("", "a cup")
    rank = list(np.argsort(-s))
    assert rank.index(8) < rank.index(2) and rank.index(8) < rank.index(3)  # TRƯỚC 👍: cảnh sai (8) đứng trên cả 2
    combined = s + 3.0 * engine.feedback_scores([1])
    rank2 = list(np.argsort(-combined))
    assert rank2.index(2) < rank2.index(8) and rank2.index(3) < rank2.index(8)  # SAU 👍: cảnh đúng vượt lên
    assert np.argmax(combined) == 1               # ảnh đã 👍 vẫn đứng đầu (tự giống chính nó nhất)
