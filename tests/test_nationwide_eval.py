"""全線多時段評估（scripts/nationwide_eval.py）：切法與時間對齊要和 data.split_series 一致。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nationwide_eval import parse_fold, region, split_with_times, time_band  # noqa: E402

from data import calendar_features, split_series  # noqa: E402


def _frame(days=10, seed=0):
    t = pd.date_range("2024-03-04", periods=days * 288, freq="5min")
    rng = np.random.default_rng(seed)
    v = 90 + 10 * np.sin(np.arange(len(t)) / 40) + rng.normal(0, 2, len(t))
    v[[30, 31, 500, 2000, 2001, 2002, 2003, 2004]] = np.nan   # 短缺口與長缺口都要讓視窗捨棄
    return pd.DataFrame({"time": t, "speed": v})


def test_main_fold_matches_split_series_and_times_align():
    df = _frame()
    d = split_with_times(df, parse_fold("main"), 12, "tod")
    ref = split_series(df["speed"].to_numpy(float), 12, 0.8, 1, calendar_features(df["time"], "tod"))
    for k in ("X_train", "y_train", "X_test", "y_test"):
        np.testing.assert_array_equal(d[k], ref[k])
    assert d["split_index"] == ref["split_index"]
    # 目標時間點的原始車速 = 還原後的 y
    raw = df.set_index("time")["speed"].reindex(pd.DatetimeIndex(d["t_test"])).to_numpy()
    np.testing.assert_allclose(raw, d["y_test"] * d["std"] + d["mean"], rtol=1e-4)
    assert (pd.DatetimeIndex(d["t_test"]) >= df["time"][d["split_index"]]).all()


def test_date_fold_trains_before_and_tests_inside_window():
    df = _frame(days=14)
    d = split_with_times(df, ("x", "2024-03-11", "2024-03-14"), 12, "tod")
    t = pd.DatetimeIndex(d["t_test"])
    assert t.min() >= pd.Timestamp("2024-03-11 01:00") and t.max() < pd.Timestamp("2024-03-14")
    assert d["split_index"] == 7 * 288
    raw = df["speed"].to_numpy()[:7 * 288]
    assert d["mean"] == pytest.approx(np.nanmean(raw))     # 標準化只用訓練段
    with pytest.raises(ValueError):
        split_with_times(df, ("x", "2024-05-01", "2024-05-02"), 12, "tod")


def test_bands_and_regions():
    h = np.array([0, 5.9, 6, 7, 8.99, 9, 16.5, 17, 18.9, 19, 21.9, 22, 23.5])
    assert list(time_band(h)) == ["夜間", "夜間", "離峰", "晨峰", "晨峰", "離峰", "離峰", "昏峰", "昏峰",
                                  "離峰", "離峰", "夜間", "夜間"]
    assert [region(k) for k in (0, 99.9, 100, 249.9, 250, 372.9)] == ["北段", "北段", "中段", "中段", "南段", "南段"]
    assert parse_fold("w4") == ("w4", "2024-03-25", "2024-04-01")
    assert parse_fold("w2:2024-03-11:2024-03-18") == ("w2", "2024-03-11", "2024-03-18")


def test_vd_with_empty_training_segment_yields_no_test_windows():
    df = _frame(days=10)
    df.loc[: 8 * 288, "speed"] = np.nan          # 前 80% 全缺（2 月某台 VD 的實況），測試段有資料
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        d = split_with_times(df, parse_fold("main"), 12, "tod")
    assert len(d["y_test"]) == len(d["t_test"]) == 0
