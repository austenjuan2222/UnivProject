"""更新洩漏稽核：不加 DP 時單筆更新可以精確還原輸入；AUC 與事故注入的基本性質。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_leakage as ul  # noqa: E402
from edge_numpy import dp_step  # noqa: E402
from mec_sim import init_params  # noqa: E402


class LeakageTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.g = init_params(14, 32, self.rng)
        self.X = self.rng.normal(0, 1, (20, 14))
        self.y = self.X[:, -1] + 1.0

    def _recon_error(self, sigma, clip):
        e = []
        for i in range(20):
            new = dp_step(self.g, self.X[i:i + 1], self.y[i:i + 1], 0.2, sigma, clip, 1, np.random.default_rng(i))
            e.append(np.abs(ul.invert_single(self.g, new) - self.X[i]).mean())
        return float(np.median(e))

    def test_single_sample_update_reveals_input_without_noise(self):
        # 裁剪只是等比例縮小，相除後抵消：光裁剪擋不住還原，要靠雜訊
        self.assertLess(self._recon_error(0.0, ul.BIG), 1e-3)
        self.assertLess(self._recon_error(0.0, 1.0), 1e-2)

    def test_dp_noise_breaks_reconstruction(self):
        self.assertGreater(self._recon_error(1.1, 1.0), 0.5)

    def test_auc(self):
        self.assertEqual(ul.auc([2, 3], [0, 1]), 1.0)
        self.assertEqual(ul.auc([1, 1], [1, 1]), 0.5)

    def test_incident_only_changes_that_hour(self):
        s = np.full(100, 95.0)
        t = ul.add_incident(s, 40, self.rng)
        self.assertEqual(np.flatnonzero(s != t).tolist(), list(range(40, 52)))
        self.assertTrue((t[40:52] <= 20).all() and (s == 95).all())

    def test_direction_points_toward_incident_update(self):
        # 沒雜訊、全部資料一步：有事故的更新投影一定比較大
        y2 = self.y.copy()
        y2[3] -= 8
        v = ul.incident_direction(self.g, (self.X, y2), (self.X, self.y), 1.0)
        up = [ul.flat(dp_step(self.g, self.X, yy, 0.2, 0.0, 1.0, 20, self.rng)) @ v for yy in (y2, self.y)]
        self.assertGreater(up[0], up[1])


if __name__ == "__main__":
    unittest.main()
