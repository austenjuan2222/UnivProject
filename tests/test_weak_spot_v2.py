"""弱點改進第二輪（scripts/weak_spot_v2.py）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nationwide_eval import init_params  # noqa: E402
from weak_spot_fix import local_finetune  # noqa: E402
from weak_spot_v2 import add_gates, neighbor_features, neighbors, pick_gate, widen  # noqa: E402

from edge_numpy import grad_sum, per_sample_grads, predict  # noqa: E402


def test_neighbors_follow_travel_direction():
    ids = ["VD-N1-N-10.000-M-RS", "VD-N1-N-20.000-M-RS", "VD-N1-N-30.000-M-RS",
           "VD-N1-S-15.000-M-RS", "VD-N1-S-25.000-M-RS"]
    assert neighbors(ids) == [(None, 1), (0, 2), (1, None), (4, None), (None, 3)]


def test_neighbor_features_never_use_target_time():
    t = pd.date_range("2024-03-04", periods=20, freq="5min")
    s = pd.Series(np.arange(20.0), t)
    f = neighbor_features(t[[10, 1]].to_numpy(), [s, None])
    np.testing.assert_array_equal(f[0], [9, 3, 0, 0])     # 目標 t10 → 最後一筆 t9、和 t6 的差
    np.testing.assert_array_equal(f[1], [0, 0, 0, 0])     # t0 有值（0）、更早的缺值補 0


def test_widen_keeps_output():
    rng = np.random.default_rng(0)
    p, X = init_params(14, 32, rng), rng.normal(size=(50, 14)).astype(np.float32)
    Xn = np.concatenate([rng.normal(size=(50, 4)).astype(np.float32), X], 1)
    np.testing.assert_allclose(predict(widen(p, 4), Xn), predict(p, X), atol=1e-5)


def test_l1_finetune_learns_median_not_mean():
    rng = np.random.default_rng(0)
    X = np.zeros((4000, 14), np.float32)
    y = np.where(rng.random(4000) < 0.2, 5.0, 0.0).astype(np.float32)   # 中位數 0、平均 1
    p = local_finetune(init_params(14, 32, rng), X, y, 10, 64, 0.05, rng, "l1")
    assert abs(float(predict(p, X[:1])[0])) < 0.2


def test_grad_sum_equals_clipped_per_sample_grads():
    rng = np.random.default_rng(1)
    p = init_params(14, 32, rng)
    X, y = rng.normal(size=(40, 14)).astype(np.float32), rng.normal(size=40).astype(np.float32)
    per = per_sample_grads(p, X, y)
    norms = np.sqrt(sum((v.reshape(40, -1) ** 2).sum(1) for v in per.values()))
    clip = float(np.median(norms))           # 一半的樣本會被裁
    ones, l1 = np.ones(40), 0.5 / np.abs(predict(p, X) - y)
    for kw, w in (({}, ones), ({"loss": "l1"}, l1), ({"clip": clip}, np.minimum(1, clip / (norms + 1e-6)))):
        got = grad_sum(p, X, y, **kw)
        for k in p:
            assert got[k].shape == p[k].shape
            np.testing.assert_allclose(got[k], np.tensordot(w, per[k], axes=1), rtol=1e-3, atol=1e-3)
    empty = grad_sum(p, X[:0], y[:0], clip=1.0)
    assert all(empty[k].shape == p[k].shape and not empty[k].any() for k in p)


def test_pick_gate_switches_only_where_naive_wins():
    last = np.repeat([30.0, 55.0, 90.0], 100)
    gain = np.repeat([2.0, -1.0, -1.0], 100)       # 只有 30 km/h 那群 naive 較好
    v = pd.DataFrame({"gain": gain, "last": last, "trend": 0.0})
    assert pick_gate(v) == (40, -np.inf)
    v["trend"] = np.where(last == 90, -25.0, 0.0)
    v["gain"] = np.repeat([-1.0, -1.0, 3.0], 100)  # 只有驟降那群 naive 較好
    assert pick_gate(v)[0] == 0 and -30 < pick_gate(v)[1] < 0


def test_gate60_replaces_only_when_last_is_jam():
    df = pd.DataFrame({"last": [50.0, 60.0], "trend": 0.0, "fold": "main", "seed": 1, "e_naive": [1.0, 1.0],
                       **{f"e_{m}": [5.0, 5.0] for m in ("base", "ft", "ftx5", "ftx5+nb")}})
    add_gates(df, pd.DataFrame({"gain": [-1.0], "last": [50.0], "trend": [0.0], "fold": "main", "seed": 1}))
    assert list(df["e_ft+gate60"]) == [1.0, 5.0] and list(df["e_ft+gateval"]) == [5.0, 5.0]
