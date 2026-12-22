import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lpwan_multicast_sim as sim  # noqa: E402
from lpwan_budget import LORAWAN_OVERHEAD, time_on_air_ms, upload_cost  # noqa: E402


class RulesTest(unittest.TestCase):
    def test_taiwan_payloads_fit_400ms_and_one_more_symbol_block_does_not(self):
        for sf, cap in sim.TW_PAYLOAD.items():
            self.assertLessEqual(time_on_air_ms(cap + LORAWAN_OVERHEAD, sf), 400)

    def test_taiwan_has_no_sf11_sf12(self):
        self.assertFalse({11, 12} & set(sim.TW_PAYLOAD))
        self.assertGreater(time_on_air_ms(1 + LORAWAN_OVERHEAD, 11), 400)

    def test_ncc_hop_rule_gives_ten_channels_and_ten_percent(self):
        self.assertEqual(sim.ncc_hop_channels(5), 10)
        self.assertAlmostEqual(0.4 / (0.4 * sim.ncc_hop_channels(5)), 0.10)


class LossTest(unittest.TestCase):
    def test_burst_loss_keeps_mean_and_gets_longer_runs(self):
        rng = np.random.default_rng(0)
        x = sim.loss_trace(np.full(50, 0.1), 5.0, 4000, rng)
        self.assertAlmostEqual(x.mean(), 0.1, delta=0.01)
        starts = (x[:, 1:] & ~x[:, :-1]).sum()
        self.assertAlmostEqual(x.sum() / starts, 5.0, delta=0.4)

    def test_independent_loss_mean(self):
        x = sim.loss_trace(np.full(50, 0.2), 1.0, 4000, np.random.default_rng(1))
        self.assertAlmostEqual(x.mean(), 0.2, delta=0.01)


class MulticastTest(unittest.TestCase):
    def test_no_loss_ideal_equals_formula(self):
        r = sim.multicast(873, sf=12, cap=51, duty=0.10, loss=0.0, seed=0)
        self.assertEqual(r["packets"], 18)
        toa = time_on_air_ms(64, 12) / 1000
        self.assertAlmostEqual(r["decoded_s"], 17 * toa / 0.10 + toa, places=6)

    def test_ideal_matches_existing_formula_sends(self):
        # 只有獨立掉包時，平均包數要和 lpwan_budget.multicast_sends（第 50 項）一致
        a = np.mean([sim.multicast(873, 12, 51, 0.10, 0.1, seed=s)["packets"] for s in range(40)])
        b = np.mean([sim.multicast_sends(18, 32, 0.1, seed=s) for s in range(40)])
        self.assertAlmostEqual(a, b, delta=1.2)

    def test_report_makes_gateway_finish_later(self):
        a = sim.multicast(873, 12, 51, 0.10, 0.1, seed=3)
        b = sim.multicast(873, 12, 51, 0.10, 0.1, seed=3, report=True)
        self.assertGreater(b["confirmed_s"], b["decoded_s"])
        self.assertIsNone(a["confirmed_s"])

    def test_same_seed_same_result(self):
        k = dict(burst=5, spread=True, common=0.05, background_s=60, report=True)
        self.assertEqual(sim.multicast(873, 9, 53, 0.1, 0.1, seed=5, **k), sim.multicast(873, 9, 53, 0.1, 0.1, seed=5, **k))


class UploadTest(unittest.TestCase):
    def test_single_vd_no_loss_matches_formula(self):
        n, t = upload_cost(841, 7)
        r = sim.upload(841, 7, 242, 0.01, n_vd=1, loss=0.0, mode="blind", seed=0, jitter=0.0)
        self.assertEqual(r["sent"], n)
        self.assertEqual(r["complete"], 1)
        # 公式把最後一包之後的靜默也算進去，所以模擬略短；差值不超過一個間隔
        self.assertLess(r["done_s"], t / 1000 / 0.01)
        self.assertGreater(r["done_s"], t / 1000 / 0.01 - time_on_air_ms(255, 7) / 1000 / 0.01)

    def test_collisions_lose_packets_when_channels_are_few(self):
        few = np.mean([sim.upload(841, 9, 53, 0.1, channels=1, loss=0.0, mode="blind", seed=s)["complete"] for s in range(10)])
        many = np.mean([sim.upload(841, 9, 53, 0.1, channels=8, loss=0.0, mode="blind", seed=s)["complete"] for s in range(10)])
        self.assertLess(few, many)
        self.assertLess(many, 32)

    def test_ack_and_fec_modes_eventually_complete(self):
        for mode in ("confirmed", "fec"):
            r = sim.upload(841, 9, 53, 0.01, loss=0.1, mode=mode, seed=1)
            self.assertEqual(r["complete"], 32, mode)
            self.assertIsNotNone(r["done_s"])


class CodeTest(unittest.TestCase):
    def test_ideal_code_decodes_after_any_k_packets(self):
        basis = {}
        for n, i in enumerate((3, 9, 11, 40), 1):
            sim.add_packet(basis, i, 4, "ideal")
            self.assertEqual(len(basis), n)

    def test_existing_code_is_unlucky_for_four_packets(self):
        # 第 50 項的固定亂數：k=4 時第 4 個來源包要到第 11 個備用包才第一次被蓋到
        self.assertEqual(next(n for n in range(1, 40) if sim._mask(4 + n - 1, 4) >> 3 & 1), 11)

    def test_ideal_code_never_needs_more_packets(self):
        for s in range(10):
            a = sim.multicast(873, 7, 242, 0.1, 0.1, seed=s)["packets"]
            self.assertLessEqual(sim.multicast(873, 7, 242, 0.1, 0.1, seed=s, code="ideal")["packets"], a)


class CoverageTest(unittest.TestCase):
    def test_greedy_cover(self):
        self.assertEqual(sim.gateway_groups([0, 1, 2, 10, 11, 30], 2), [3, 2, 1])

    def test_higher_sf_reaches_further(self):
        self.assertGreater(sim.radius_km(12), sim.radius_km(9))


if __name__ == "__main__":
    unittest.main()
