"""每輪工作金鑰（Lecture 7：長期金鑰與工作金鑰分開、RAND 挑戰）。"""
import pytest

from security import round_challenge, round_mac_key, sign_update, verify_update

K = bytes(range(32))


def test_challenge_is_fresh_128_bit_hex():
    a, b = round_challenge(), round_challenge()
    assert len(a) == 32 and int(a, 16) >= 0 and a != b


def test_round_key_is_deterministic_and_bound_to_round_vd_run_and_rand():
    r = "00" * 16
    k = round_mac_key(K, r, 3, 7)
    assert k == round_mac_key(K, r, 3, 7) and len(k) == 32 and k != K
    others = {round_mac_key(K, r, 4, 7), round_mac_key(K, r, 3, 8), round_mac_key(K, r, 3, 7, run=1),
              round_mac_key(K, "11" * 16, 3, 7), round_mac_key(bytes(32), r, 3, 7)}
    assert k not in others and len(others) == 5


def test_tag_from_old_challenge_fails_under_new_challenge():
    import numpy as np
    arrays = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    old = round_mac_key(K, "aa" * 16, 5, 0)
    new = round_mac_key(K, "bb" * 16, 5, 0)
    tag = sign_update(old, arrays, 5, 0)
    assert verify_update(old, arrays, 5, 0, tag)
    assert not verify_update(new, arrays, 5, 0, tag)


@pytest.mark.parametrize("bad", ["", "00" * 15, "zz" * 16, None])
def test_bad_rand_rejected(bad):
    with pytest.raises(ValueError):
        round_mac_key(K, bad, 1, 0)
