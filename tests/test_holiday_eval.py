"""連假測試（scripts/holiday_eval.py）：切法不洩漏、對照組星期相同、前處理與原本一致、流量配對正確。"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import holiday_eval as H  # noqa: E402

from vd_preprocess import preprocess  # noqa: E402

VDS = ["VD-N1-N-10.000-M-RS", "VD-N1-S-120.000-M-LOOP"]
MINI = {"name": "測試", "train_start": "2024-03-04", "test_start": "2024-03-07", "test_end": "2024-03-15",
        "periods": {"連假": ["2024-03-14"], "平常日": ["2024-03-07"], "連假前一天": ["2024-03-13"],
                    "平常日（前一天）": ["2024-03-13"]}}


@pytest.mark.parametrize("key", list(H.FOLDS))
def test_folds_train_before_test_and_controls_match_weekdays(key):
    f = H.FOLDS[key]
    assert (pd.Timestamp(f["test_start"]) - pd.Timestamp(f["train_start"])).days == 28
    for ds in f["periods"].values():
        assert all(f["test_start"] <= d < f["test_end"] for d in ds)
    dow = lambda p: Counter(pd.Timestamp(d).dayofweek for d in f["periods"][p])  # noqa: E731
    for hol, ctl in H.PAIRS:
        assert not set(f["periods"][hol]) & set(f["periods"][ctl])
        h, c = dow(hol), dow(ctl)
        assert set(h) == set(c) and len({c[k] / h[k] for k in h}) == 1   # 星期比例完全相同


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """11 天每分鐘資料；3/14（連假）流量是平常的 1.5 倍、北向 08:00–10:00 塞車。"""
    root, rng = tmp_path_factory.mktemp("raw"), np.random.default_rng(0)
    for d in H.days("2024-03-04", "2024-03-14"):
        t = pd.date_range(d, periods=1440, freq="min")
        for_day = []
        for v in VDS:
            sp = 90 + rng.normal(0, 3, 1440)
            if d == "2024-03-14" and "-N-" in v:
                sp[480:600] = 30 + rng.normal(0, 3, 120)
            for_day.append(pd.DataFrame({"vdid": v, "time": t.strftime("%Y-%m-%dT%H:%M:%S+08:00"), "speed": sp,
                                         "volume": 30 if d == "2024-03-14" else 20, "occupancy": 5.0, "status": 0}))
        df = pd.concat(for_day)
        df.loc[df["time"].str[11:16].between("03:00", "03:09"), "speed"] = np.nan   # 短缺口
        df.to_csv(root / f"vd_minute_{d.replace('-', '')}.csv", index=False)
    return root


def test_prep_matches_original_preprocess(raw, tmp_path):
    m = H.prep(MINI, [raw], VDS + ["VD-N1-N-99.000-M-RS"], tmp_path / "a", workers=2)
    preprocess(raw, tmp_path / "b", vd_ids=VDS)
    assert list(m["dropped"]) == ["VD-N1-N-99.000-M-RS"] and len(m["clients"]) == 2
    for c in m["clients"]:
        a, b = (pd.read_csv(tmp_path / x / c["file"]) for x in "ab")
        assert list(a["time"]) == list(b["time"])
        np.testing.assert_allclose(a.drop(columns="time"), b.drop(columns="time"), atol=2e-3)


def test_missing_day_is_an_error(raw, tmp_path):
    with pytest.raises(FileNotFoundError):
        H.prep(MINI | {"test_end": "2024-03-17"}, [raw], VDS, tmp_path)


def test_end_to_end_small(raw, tmp_path, monkeypatch):
    monkeypatch.setitem(H.FOLDS, "qm", MINI)
    (tmp_path / "m.json").write_text(json.dumps({"clients": [{"vdid": v} for v in VDS]}), encoding="utf-8")
    data, out = str(tmp_path / "d"), tmp_path / "o"
    H.main(["prep", "--fold", "qm", "--raw", str(raw), "--vd-manifest", str(tmp_path / "m.json"), "--data", data, "--workers", "1"])
    H.main(["run", "--fold", "qm", "--data", data, "--out", str(out), "--seeds", "1", "2", "--rounds", "2", "--workers", "1"])
    g = pd.read_csv(out / "groups.csv")
    allh = g[(g.period == "連假") & (g.group == "全部")]
    assert set(allh.method) == set(H.METHODS) and (allh.n == 2 * 288).all() and not allh.enough.any()
    jam = g[(g.period == "連假") & (g.group == "塞車（實際<60）") & (g.method == "base")].iloc[0]
    assert jam.n == 24 and jam.vds == 1                                      # 2 小時 × 12 筆，只有北向
    p = pd.read_pickle(out / "pred_s1.pkl")
    assert allh.naive.iloc[0] == pytest.approx((p["last"] - p["y"]).abs()[p.time >= "2024-03-14"].mean(), rel=1e-4)
    gate = g[(g.period == "連假") & (g.group == "已在塞（最後一筆<60）") & (g.method == "base+ft+gate60")].iloc[0]
    assert gate.mae == pytest.approx(gate.naive, rel=1e-6)                   # 已在塞就完全等於 naive
    v = pd.read_csv(out / "volume.csv")
    assert v[v.group == "連假"].volume_change_pct.iloc[0] == pytest.approx(50, abs=0.1)


def test_bootstrap_refuses_too_few_days():
    rng = np.random.default_rng(0)
    assert np.isnan(H.boot(np.ones(2), np.ones(2), rng)).all()
    assert np.allclose(H.boot(np.ones(4), np.ones(4), rng), 1)
