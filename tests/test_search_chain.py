"""SearchEngine.chain trên 1 index giả nhỏ (không cần model / ảnh thật)."""
import numpy as np
import pandas as pd
import pytest

from src.search import SearchEngine


@pytest.fixture
def engine(tmp_path):
    # 2 giờ: "08" frame 0..99, "09" frame 0..99 (frame ≈ giây). Embedding 3 chiều = 3 "khái niệm".
    rows, emb = [], []
    for vid in ("08", "09"):
        for f in range(0, 100):
            rows.append({"relpath": f"Batch3/{vid}_{f}.jpg", "batch": "Batch3", "video": vid, "frame": f,
                         "stem": f"{vid}_{f}"})
            emb.append([0.1, 0.1, 0.1])
    meta = pd.DataFrame(rows)
    E = np.array(emb, np.float32)

    def put(vid, f, axis):
        E[meta.index[(meta.video == vid) & (meta.frame == f)][0]] = np.eye(3)[axis]

    put("08", 10, 0); put("08", 15, 1); put("08", 90, 2)  # đúng thứ tự, E2→E3 xa (75)
    put("09", 40, 0); put("09", 45, 1); put("09", 60, 2)  # đúng thứ tự, khoảng cách gần
    put("09", 5, 2)                                       # E3 nằm TRƯỚC E1 -> không được dùng
    (tmp_path / "emb" / "m").mkdir(parents=True)
    np.save(tmp_path / "emb" / "m" / "part_00000000.npy", E)
    meta.to_csv(tmp_path / "meta.csv", index=False)
    cfg = {"index_dir": str(tmp_path), "data_root": str(tmp_path),
           "models": [{"key": "m", "arch": "x", "pretrained": "y", "weight": 1.0}]}
    return SearchEngine(cfg, load_text_models=False)


def _scores(engine, axis):
    q = np.eye(3, dtype=np.float32)[axis]
    return engine.models[0]["emb"] @ q


def _stems(engine, rows):
    return tuple(engine.meta.stem.iat[r] for r in rows)


def test_chain_orders_events_and_maps_to_rows(engine):
    s = [_scores(engine, a) for a in range(3)]
    res = engine.chain(s, [(0, 10), (0, 30)], k=5, alpha=0.05, beta=0.05)
    assert _stems(engine, res[0][0]) == ("09_40", "09_45", "09_60")
    for rows, _ in res:  # mọi chuỗi: cùng giờ, frame tăng dần
        assert len({engine.video[r] for r in rows}) == 1
        assert list(engine.frame[list(rows)]) == sorted(engine.frame[list(rows)])
        assert len(set(engine.frame[list(rows)])) == len(rows)


def test_chain_without_gap_limits_prefers_raw_score_and_respects_mask(engine):
    s = [_scores(engine, a) for a in range(3)]
    mask = (engine.meta.video == "08").to_numpy()
    res = engine.chain(s, [None, None], k=3, mask=mask)
    assert _stems(engine, res[0][0]) == ("08_10", "08_15", "08_90")
    assert all(engine.video[r] == "08" for rows, _ in res for r in rows)


def test_chain_dedup_drops_near_duplicate_chains(engine):
    s = [_scores(engine, a) for a in range(2)]
    raw = engine.chain(s, [(0, 60)], k=50)
    ded = engine.chain(s, [(0, 60)], k=50, dedup_gap=30)
    assert len(ded) < len(raw)
    for i, (a, _) in enumerate(ded):  # mỗi chuỗi = 1 lần xảy ra khác: không chung sự kiện nào (±30)
        for b, _ in ded[:i]:
            same_vid = engine.video[a[0]] == engine.video[b[0]]
            assert not (same_vid and any(abs(int(engine.frame[x]) - int(engine.frame[y])) <= 30
                                         for x, y in zip(a, b)))
    assert ded[0] == raw[0]  # chuỗi tốt nhất luôn được giữ


def test_chain_never_crashes_on_empty_mask(engine):
    s = [_scores(engine, a) for a in range(2)]
    assert engine.chain(s, [(0, 60)], k=5, mask=np.zeros(engine.N, bool)) == []
