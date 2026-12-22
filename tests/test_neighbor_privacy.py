"""有保護的相鄰測站分享（scripts/neighbor_privacy.py）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from neighbor_privacy import (attack_success, lag_features, release_jam, release_speed, shrink,  # noqa: E402
                              vehicle_epsilon)

T = pd.date_range("2024-03-04", periods=20000, freq="5min")


def test_speed_noise_is_z_times_120_over_count():
    n = np.where(np.arange(len(T)) % 2, 60.0, 240.0)
    s = release_speed(np.full(len(T), 80.0), n, 5, np.random.default_rng(0))
    assert (s - 80)[n == 60].std() == pytest.approx(10, rel=0.03)       # 5 × 120 / 60
    assert (s - 80)[n == 240].std() == pytest.approx(2.5, rel=0.03)


def test_filled_or_empty_readings_are_not_released():
    speed, n = np.array([80.0, 80, 80, np.nan]), np.array([100.0, np.nan, 0, 100])   # 正常、內插補的、沒車、缺值
    for out in (release_speed(speed, n, 0, np.random.default_rng(0)),
                release_jam(speed, n, np.inf, np.random.default_rng(0))):
        np.testing.assert_array_equal(np.isnan(out), [False, True, True, True])


def test_speed_is_clipped_before_noise():
    np.testing.assert_array_equal(release_speed(np.array([150.0]), np.array([10.0]), 0, np.random.default_rng(0)), [120])


def test_randomized_response_flip_rate_matches_epsilon():
    speed = np.where(np.arange(len(T)) % 2, 30.0, 90.0)
    truth = np.where(speed < 60, 1, -1)
    n = np.full(len(T), 100.0)
    np.testing.assert_array_equal(release_jam(speed, n, np.inf, np.random.default_rng(0)), truth)
    out = release_jam(speed, n, 2.0, np.random.default_rng(0))
    for side in (1, -1):
        assert (out[truth == side] == side).mean() == pytest.approx(np.exp(2) / (1 + np.exp(2)), abs=0.01)


def test_shrink_trusts_noisy_readings_less_and_is_plain_standardization_without_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(80, 10, 20000)
    z = shrink(x, np.zeros(len(x)), slice(None))
    np.testing.assert_allclose(z, (x - x.mean()) / x.std())
    sd = np.where(np.arange(len(x)) % 2, 2.0, 40.0)
    z = shrink(x + rng.normal(size=len(x)) * sd, sd, slice(None))
    assert z[sd == 40].std() < 0.4 < 0.9 < z[sd == 2].std()


def test_shrink_uses_training_part_only():
    x = np.r_[np.random.default_rng(0).normal(80, 10, 100), np.full(50, 1e4)]
    a = shrink(x, np.zeros(150), slice(0, 100))[:100]
    b = shrink(x[:100], np.zeros(100), slice(None))
    np.testing.assert_allclose(a, b)


def test_lag_features_never_use_target_time():
    s = pd.Series(np.arange(20.0), T[:20])
    f = lag_features(T[[10, 1]].to_numpy(), [s, None])
    np.testing.assert_array_equal(f, [[9, 8, 7, 6, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]])


def test_vehicle_epsilon_grows_with_stations_and_shrinks_with_noise():
    assert vehicle_epsilon(10, 1) < vehicle_epsilon(10, 20) < vehicle_epsilon(3, 20)
    assert vehicle_epsilon(0, 1) == np.inf


def test_attack_success_matches_simulated_best_attacker():
    # 攻擊者知道其他所有車，只猜這台車是 0 還是 120：K 筆的最佳判法是看總和
    z, K, rng = 10, 20, np.random.default_rng(0)
    obs = rng.normal(size=(20000, K)) * z + np.array([0, 1]).repeat(10000)[:, None]   # 以 120/n 為單位
    acc = ((obs.sum(1) > K / 2) == np.array([0, 1]).repeat(10000)).mean()
    assert attack_success(z, K) == pytest.approx(acc, abs=0.01)
