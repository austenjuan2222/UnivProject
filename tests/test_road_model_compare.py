"""換路／合訓比較（scripts/road_model_compare.py）：分組、樣本少標記、和自己訓練模型的配對差值。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from road_model_compare import main, summarize  # noqa: E402


def _frame(shift):
    n = 2000
    y = np.where(np.arange(n) % 10 == 0, 30.0, 90.0)
    last = np.full(n, 90.0)
    f = pd.DataFrame({"y": y, "last": last, "trend": np.where(np.arange(n) % 4 == 0, -20.0, 0.0),
                      "date": pd.to_datetime("2024-03-18") + pd.to_timedelta(np.arange(n) % 5, unit="D"),
                      "band": "晨峰", "region": "北段", "dir": "N", "vdid": [f"v{i % 12}" for i in range(n)],
                      "e_naive": np.abs(last - y)})
    f["n3|raw"] = f["n3|ft"] = 2.0 + shift
    f["joint|raw"], f["joint|ft"] = 1.5 + shift, 2.5 + shift
    return f


def test_groups_counts_and_paired_difference():
    s = pd.DataFrame(summarize("n3", "w3", [_frame(0.0), _frame(0.1)], "n3")).set_index(["group", "model", "stage"])
    r = s.loc[("全部", "joint", "raw")]
    assert (r.n, r.vds, r.days, bool(r.small)) == (2000, 12, 5, False)
    assert r.vs_own == pytest.approx(-0.5) and r.vs_own_hi < 0 and r.seeds_beat_own == 2
    assert s.loc[("全部", "joint", "ft")].vs_own == pytest.approx(0.5)
    assert r.naive == pytest.approx(6.0)
    for g in ("塞車（<60）", "嚴重塞車（<40）", "下一筆驟降"):
        assert s.loc[(g, "n3", "raw")].n == 200 and s.loc[(g, "n3", "raw")].small
    assert s.loc[("正在急減速", "n3", "raw")].n == 500


def test_road_needs_its_own_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["--roads", "n3=x", "--models", "joint=y", "--out", str(tmp_path)])
