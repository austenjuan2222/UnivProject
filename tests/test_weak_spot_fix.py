"""弱點改進實驗（scripts/weak_spot_fix.py）：新增輸入、本地選擇、時間對齊。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nationwide_eval import parse_fold, split_with_times  # noqa: E402
from weak_spot_fix import (N_EXTRA, augment, cells, extra_features, local_finetune,  # noqa: E402
                           select_mask, train_target_times)

from edge_numpy import predict  # noqa: E402


def _frame(days=10, seed=0):
    t = pd.date_range("2024-03-04", periods=days * 288, freq="5min")
    rng = np.random.default_rng(seed)
    v = 90 + 10 * np.sin(np.arange(len(t)) / 40) + rng.normal(0, 2, len(t))
    v[[30, 31, 500, 2000, 2001, 2002]] = np.nan
    return pd.DataFrame({"time": t, "speed": v})


def test_train_times_align_with_train_targets():
    df = _frame()
    for fold in (parse_fold("main"), ("x", "2024-03-10", "2024-03-13")):
        d = split_with_times(df, fold, 12, "tod")
        tt = train_target_times(df, fold, 12)
        assert len(tt) == len(d["y_train"])
        raw = df.set_index("time")["speed"].reindex(pd.DatetimeIndex(tt)).to_numpy()
        np.testing.assert_allclose(raw, d["y_train"] * d["std"] + d["mean"], rtol=1e-4)


def test_augment_keeps_last_speed_and_raw_values():
    df = _frame()
    d = split_with_times(df, parse_fold("main"), 12, "tod")
    d["vdid"] = "VD-N1-N-27.970-M-RS"
    da = augment(d, 12)
    for s in ("train", "test"):
        assert da[f"X_{s}"].shape[1] == d[f"X_{s}"].shape[1] + N_EXTRA
        np.testing.assert_array_equal(da[f"X_{s}"][:, N_EXTRA:], d[f"X_{s}"])   # 原輸入不動，X[:, -1] 仍是最後一筆
    raw_last = d["X_test"][:, -1] * d["std"] + d["mean"]
    np.testing.assert_allclose(da["X_test"][:, 0] * 100, raw_last, rtol=1e-5)
    assert np.allclose(da["X_test"][:, 3], 27.970 / 373) and np.all(da["X_test"][:, 4] == 1.0)
    ef = extra_features(d["X_test"], d["mean"], d["std"], 12, "VD-N1-S-27.970-M-RS")
    assert np.all(ef[:, 4] == 0.0)


def test_cells_split_band_and_jam():
    t = pd.to_datetime(["2024-03-04 08:00", "2024-03-04 08:00", "2024-03-04 12:00", "2024-03-04 23:00"])
    c = cells(t, np.array([50.0, 90.0, 50.0, 90.0]))
    assert list(c) == [1, 0, 5, 6]   # 晨峰塞、晨峰順、離峰塞、夜間順


def test_select_mask_uses_naive_only_where_naive_better_on_train():
    cell_tr = np.repeat([0, 1], 50)
    em = np.r_[np.full(50, 1.0), np.full(50, 3.0)]   # 格 0 模型好、格 1 naive 好
    en = np.full(100, 2.0)
    m = select_mask(em, en, cell_tr, np.array([0, 1, 2]))
    assert list(m) == [False, True, False]            # 格 2 沒有訓練樣本 → 維持模型
    assert not select_mask(em[:60], en[:60], cell_tr[:60], np.array([1]))[0]   # 樣本不足 20 → 維持模型


def test_local_finetune_reduces_train_error():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (400, 14)).astype(np.float32)
    y = (X[:, -1] + 0.5 * X[:, 0]).astype(np.float32)
    shapes = {"net.0.weight": (8, 14), "net.0.bias": (8,), "net.2.weight": (8, 8), "net.2.bias": (8,),
              "net.4.weight": (1, 8), "net.4.bias": (1,)}
    p = {k: rng.uniform(-0.3, 0.3, s).astype(np.float32) for k, s in shapes.items()}
    before = np.abs(predict(p, X) - y).mean()
    q = local_finetune(dict(p), X, y, 5, 32, 0.05, np.random.default_rng(1))
    assert np.abs(predict(q, X) - y).mean() < before
