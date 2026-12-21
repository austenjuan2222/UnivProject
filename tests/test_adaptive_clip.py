"""Flower 1.26.1 的伺服器端自適應裁剪：計數的是「被裁剪」的比例，卻用 Andrew et al. 2021（未裁剪比例）的公式，
裁剪值往反方向走；雜訊又用「更新後」的裁剪值算。專案的 AdaptiveClipping 修正這兩點。"""
import unittest
from unittest import mock

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg, dp_adaptive_clipping

from robust_agg import AdaptiveClipping


class _Inner(FedAvg):
    def configure_train(self, rnd, arrays, config, grid):
        return []


def _run(update_value, rounds=3, c0=0.1):
    s = AdaptiveClipping(_Inner(), noise_multiplier=1.0, num_sampled_clients=4, initial_clipping_norm=c0,
                         clipped_count_stddev=1.0)
    zero = ArrayRecord({"w": Array(np.zeros(4, np.float32))})
    used, noised = [], []
    real = dp_adaptive_clipping.compute_stdv
    with mock.patch.object(dp_adaptive_clipping, "compute_stdv",
                           side_effect=lambda nm, c, n: noised.append(c) or real(nm, c, n)), \
         mock.patch("numpy.random.normal", side_effect=lambda loc=0.0, scale=1.0, size=None:
                    np.zeros(size) if size is not None else loc):
        for r in range(1, rounds + 1):
            s.configure_train(r, zero, ConfigRecord(), None)
            used.append(s.clipping_norm)
            replies = [Message(content=RecordDict({
                "arrays": ArrayRecord({"w": Array(np.full(4, update_value, np.float32))}),
                "metrics": MetricRecord({"num-examples": 10})}),
                reply_to=Message(content=RecordDict(), dst_node_id=100 + i, message_type="train")) for i in range(4)]
            s.aggregate_train(r, replies)
    return used, noised


class AdaptiveClippingTest(unittest.TestCase):
    def test_clip_grows_when_everything_is_clipped(self):
        used, _ = _run(update_value=10.0)  # 範數 20 ≫ C：全部被裁，C 應該往上調
        self.assertTrue(all(b > a for a, b in zip(used, used[1:])), used)

    def test_clip_shrinks_when_nothing_is_clipped(self):
        used, _ = _run(update_value=1e-4)
        self.assertTrue(all(b < a for a, b in zip(used, used[1:])), used)

    def test_noise_uses_the_clip_that_clipped_this_round(self):
        used, noised = _run(update_value=10.0)
        self.assertEqual(noised, used)


if __name__ == "__main__":
    unittest.main()
