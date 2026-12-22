"""預測網頁的歷史回放（web-vercel/tools/make_replay.py）：預測和線上模型一致、只用測試段、實際值對齊。"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

WEB = Path(__file__).parents[1] / "web-vercel"
sys.path.insert(0, str(WEB / "api" / "_lib"))
import forecast_core as fc  # noqa: E402

spec = importlib.util.spec_from_file_location("make_replay", WEB / "tools" / "make_replay.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
BUNDLE = WEB / "api" / "_lib" / "model_bundle.json"


def fake_data(d: Path, vds, days=10, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-03-01 00:00", periods=days * 288, freq="5min")
    for k, v in enumerate(vds):
        s = 90 + 10 * np.sin(np.arange(len(t)) / 40 + k) + rng.normal(0, 2, len(t))
        if k == 0:
            s[len(t) - 288 + 100] = np.nan  # 最後一天 08:20 缺一筆
        pd.DataFrame({"time": t, "speed": s, "volume": 10, "occupancy": 1}).to_csv(d / f"{v}.csv", index=False)
    return t


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.cfg, cls.stats, _ = fc.load_bundle(BUNDLE)
        cls.vds = sorted(cls.stats)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        fake_data(cls.dir, cls.vds)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_matches_live_model_and_actuals(self):
        import datetime as dt
        r = mr.build(self.dir, BUNDLE, [dt.date(2024, 3, 10)], "08:00", "08:30")
        day = r["days"][0]
        self.assertEqual(day["steps"], 7)
        self.assertEqual(day["label"], "3/10（日）")
        v = day["vds"][1]
        self.assertEqual(len(v["actual"]), day["steps"] + 3)
        s = pd.read_csv(self.dir / f"{v['vdid']}.csv", parse_dates=["time"]).set_index("time")["speed"]
        hist = s.loc[:"2024-03-10 08:10"]
        want = [round(k, 1) for _, k in fc.forecast(self.model, self.cfg, hist, *self.stats[v["vdid"]])]
        self.assertEqual(v["preds"][2], want)
        self.assertEqual(v["actual"][3], round(float(s["2024-03-10 08:15"]), 1))
        self.assertEqual(set(day["mae"]), {"+5", "+10", "+15"})
        json.dumps(r, allow_nan=False)  # 網頁要的是合法 JSON，不能有 NaN

    def test_missing_value_blocks_prediction_but_not_others(self):
        import datetime as dt
        r = mr.build(self.dir, BUNDLE, [dt.date(2024, 3, 10)], "08:00", "08:30")
        v0 = r["days"][0]["vds"][0]
        self.assertIsNone(v0["actual"][4])  # 08:20 缺值
        self.assertIsNone(v0["preds"][4])   # 輸入含缺值就不預測
        self.assertIsNotNone(v0["preds"][3])

    def test_rejects_training_segment(self):
        import datetime as dt
        with self.assertRaises(ValueError):
            mr.build(self.dir, BUNDLE, [dt.date(2024, 3, 5)], "08:00", "08:30")


class ShippedReplayTest(unittest.TestCase):
    """repo 裡附的 public/replay.json：格式正確、日期在測試段、筆數對得上。"""

    def test_shipped_file(self):
        p = WEB / "public" / "replay.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(r["format"], "univproject-replay/1")
        _, _, stats, _ = fc.load_bundle(BUNDLE)
        for d in r["days"]:
            self.assertGreaterEqual(f"{d['date']} {d['start']}", r["test_from"])
            self.assertEqual(sorted(v["vdid"] for v in d["vds"]), sorted(stats))
            self.assertLess(d["focus"], d["steps"])
            for v in d["vds"]:
                self.assertEqual(len(v["preds"]), d["steps"])
                self.assertEqual(len(v["actual"]), d["steps"] + 3)


if __name__ == "__main__":
    unittest.main()
