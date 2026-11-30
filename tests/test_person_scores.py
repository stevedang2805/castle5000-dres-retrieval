"""Cộng điểm 'người khớp mô tả nhất trong ảnh' (search.person_weight)."""
import types

import numpy as np
import pandas as pd

from src.people import PeopleIndex
from src.search import add_person_scores


class _Enc:
    def encode_text(self, texts):
        return np.tile(np.array([[1.0, 0.0, 0.0]], np.float32), (len(texts), 1))  # "áo đỏ" = trục 0


def _people(tmp_path):
    d = tmp_path / "people"
    d.mkdir()
    # ảnh 0: 1 người khớp (trục 0); ảnh 1: 2 người không khớp; ảnh 2: không có người; ảnh 3: 1 người khớp vừa
    pd.DataFrame({"row": [0, 1, 1, 3], "x1": 0, "y1": 0, "x2": 10, "y2": 10, "conf": 0.9, "model": "m"}).to_csv(
        d / "people.csv", index=False)
    np.save(d / "emb_m.npy", np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0.8, 0]], np.float16))
    eng = types.SimpleNamespace(models=[{"key": "m", "enc": _Enc(), "query_lang": "en"}])
    return PeopleIndex({"index_dir": str(tmp_path), "models": [{"key": "m"}]}, eng)


def test_frame_scores_take_best_person_and_floor_empty_frames(tmp_path):
    s = _people(tmp_path).frame_scores("", "a man in red", 4)
    assert s[0] > s[3] > s[1]
    assert s[2] == s.min()  # ảnh không có người = không có bằng chứng


def test_add_person_scores_weight_zero_is_identity_and_positive_reorders():
    base = np.array([1.0, 1.1, 0.9, 1.0], np.float32)
    person = np.array([0.9, 0.0, 0.0, 0.5], np.float32)
    assert add_person_scores(base, person, 0) is base
    out = add_person_scores(base, person, 1.0)
    assert int(np.argmax(out)) == 0 and out.shape == base.shape
