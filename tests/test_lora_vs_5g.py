"""LoRa 與 5G 同條件比較（scripts/lora_vs_5g.py）。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lora_vs_5g as c  # noqa: E402


def test_ideal_exchange_is_three_round_trips_plus_bytes():
    n = c.Net("x", 1e6, 1e6, rtt_s=0.1, rtt_sigma=0, loss=0, outage=0, outage_s=0)
    t = c.exchange_s(1000, n.up_bps, n, np.random.default_rng(0))
    assert t == pytest.approx(3 * 0.1 + (1000 + c.TLS_BYTES) * 8 / 1e6)


def test_loss_costs_at_least_one_retransmission_timeout():
    n = c.Net("x", 1e9, 1e9, 0.01, 0, 0.5, 0, 0)
    ts = [c.exchange_s(841, 1e9, n, np.random.default_rng(s)) for s in range(200)]
    assert min(ts) < 0.1 and max(ts) > c.RTO_S


def test_worse_network_is_slower_and_same_seed_repeats():
    t = {k: np.mean([c.fiveg_round_s(841, 873, n, seed=s) for s in range(20)]) for k, n in c.NETS.items()}
    assert t["台灣一般"] < t["很差"]
    n = c.NETS["很差"]
    assert c.fiveg_round_s(841, 873, n, seed=3) == c.fiveg_round_s(841, 873, n, seed=3)


def test_both_methods_use_the_same_sizes():
    from lpwan_multicast_sim import DOWN, UP
    import fiveg_budget as fb
    assert UP == fb.UPLOAD
    assert DOWN["4 位元"] == fb.DOWNLOAD["4 位元差值"] and DOWN["32 位元"] == fb.DOWNLOAD["32 位元"]
