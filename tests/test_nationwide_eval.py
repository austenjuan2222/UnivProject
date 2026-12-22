"""全線多時段評估（scripts/nationwide_eval.py）：切法與時間對齊要和 data.split_series 一致。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nationwide_eval import main, parse_fold, region, road_name, split_with_times, time_band  # noqa: E402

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


def test_road_name_from_vdids():
    assert road_name(["VD-N1-N-0.590-M-RS"]) == "國道 1 號"
    assert road_name(["VD-N3-S-15.700-M-LOOP", "VD-N1-N-10.060-M-RS"]) == "國道 1、3 號"


def _write_road(d, road, seed):
    d.mkdir()
    clients = []
    for i, name in enumerate([f"VD-{road}-N-10.000-M-RS", f"VD-{road}-S-20.000-M-RS"]):
        df = _frame(days=8, seed=seed + i)
        df.assign(volume=1.0, occupancy=1.0).to_csv(d / f"{name}.csv", index=False)
        clients.append({"partition": i, "vdid": name, "file": f"{name}.csv", "valid_ratio": 1.0})
    (d / "manifest.json").write_text(json.dumps({"clients": clients}), encoding="utf-8")


def test_models_from_reuses_trained_model_without_training(tmp_path, monkeypatch):
    import nationwide_eval as ne

    class InlinePool:   # 同一個行程內跑，monkeypatch 才有效
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *e): pass
        def map(self, f, jobs, chunksize=1): return [f(j) for j in jobs]

    monkeypatch.setattr(ne, "Pool", InlinePool)
    _write_road(tmp_path / "n1", "N1", 0)
    _write_road(tmp_path / "n3", "N3", 5)
    base = ["--folds", "main", "--configs", "dp", "--seeds", "1", "--rounds", "1"]
    main(["--data-dir", str(tmp_path / "n1"), "--out", str(tmp_path / "a"), *base])
    monkeypatch.setattr(ne, "train_fedavg", lambda *a: pytest.fail("換路測試不該訓練"))
    models = ["--models-from", str(tmp_path / "a" / "models")]
    main(["--data-dir", str(tmp_path / "n1"), "--out", str(tmp_path / "b"), *base, *models])
    main(["--data-dir", str(tmp_path / "n3"), "--out", str(tmp_path / "c"), *base, *models])
    a, b, c = (pd.read_csv(tmp_path / k / "per_vd.csv") for k in "abc")
    pd.testing.assert_frame_equal(a, b)          # 存檔再讀回，結果相同
    assert c["vdid"].str.contains("N3").all() and np.isfinite(c["mae"]).all()
