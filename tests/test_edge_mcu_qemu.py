"""int8 模型編成 Cortex-M 韌體在 QEMU 上跑，結果要和 Python 版逐位元相同（沒有工具鏈就跳過）。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import edge_mcu_qemu as mcu  # noqa: E402
from edge_int8 import quantize  # noqa: E402
from mec_sim import init_params  # noqa: E402


@unittest.skipUnless(mcu.available(), "沒有 arm-none-eabi-gcc／qemu-system-arm")
class McuTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.concatenate([rng.normal(0, 1, (30, 14)), np.full((1, 14), 99.0), np.full((1, 14), -99.0)])
        self.q = quantize(init_params(14, 32, rng), rng.normal(0, 1, (200, 14)))

    def test_firmware_matches_python_bit_for_bit(self):
        for board in mcu.BOARDS:
            r = mcu.run_board(self.q, self.X, board)
            self.assertEqual((r["mismatch"], r["n"]), (0, 32), board)
            # 1,504 次乘加：每次至少 1 個指令，太小代表計時或校正壞了
            self.assertGreater(r["instructions"], 1504, board)
            self.assertLess(r["instructions"], 100_000, board)
            self.assertGreater(r["stack_bytes"], 64, board)  # 兩層 int8 暫存就 64 B

    def test_repeat_count_does_not_change_per_prediction_cost(self):
        a, b = (mcu.run_board(self.q, self.X, "Cortex-M3", repeat=k)["instructions"] for k in (5, 40))
        self.assertLess(abs(a - b) / b, 0.02)

    def test_broken_model_is_detected(self):
        # 比對本身要抓得到錯：韌體用 q、期望值用另一個模型
        bad = quantize(init_params(14, 32, np.random.default_rng(9)), self.X[:30])
        orig = mcu.predict_int8
        mcu.predict_int8 = lambda q, X: orig(bad, X)
        try:
            self.assertGreater(mcu.run_board(self.q, self.X, "Cortex-M3")["mismatch"], 0)
        finally:
            mcu.predict_int8 = orig


if __name__ == "__main__":
    unittest.main()
