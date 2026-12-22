"""遞迴預測要和網頁用的 forecast_live.forecast 算出一樣的數字，比較才公平。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import direct_vs_recursive as dr  # noqa: E402
from data import calendar_features  # noqa: E402
from forecast_live import forecast  # noqa: E402
from task import TrafficModel  # noqa: E402


def test_shift_tod_matches_calendar_features():
    t = pd.date_range("2024-03-29 23:40", periods=6, freq="5min")
    cal = calendar_features(t, "tod")
    np.testing.assert_allclose(dr.shift_tod(cal[:4], 2), cal[2:], atol=1e-12)
    np.testing.assert_allclose(dr.shift_tod(cal[2:], -2), cal[:4], atol=1e-12)


def test_recursive_matches_website_forecast():
    torch.manual_seed(0)
    m = TrafficModel(12, 32, True, 2).eval()
    p = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    s = pd.Series(np.linspace(95, 60, 12), index=pd.date_range("2024-03-29 07:00", periods=12, freq="5min"))
    web = forecast(m, {"lookback": 12, "calendar": "tod"}, s, 80.0, 10.0, steps=3)
    X = np.concatenate([calendar_features([web[-1][0]], "tod"), (s.to_numpy()[None] - 80) / 10], 1)
    np.testing.assert_allclose(dr.recursive(p, X, 3)[0] * 10 + 80, web[-1][1], rtol=1e-5)
