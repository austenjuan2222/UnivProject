"""scripts/ 共用零件（evalkit、plotkit）與金鑰讀寫、離群統計小工具的測試。"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

import evalkit as ek  # noqa: E402
import plotkit as pk  # noqa: E402
from guard import _median_mad  # noqa: E402
from secagg import _aad, _decrypt, _encrypt  # noqa: E402
from security import _retry_locked, key_hex, read_json  # noqa: E402


def test_add_options_takes_type_and_multiplicity_from_the_default():
    p = ek.parser("說明")
    ek.add_options(p, ft_lr=0.05, rounds=20, seeds=[1, 2])
    a = p.parse_args(["--ft-lr", "1", "--seeds", "7", "8", "9"])
    assert (a.ft_lr, a.rounds, a.seeds) == (1.0, 20, [7, 8, 9]) and isinstance(a.ft_lr, float)


def test_flat_and_unflat_are_inverse():
    p = ek.init_params(14, 32, np.random.default_rng(0))
    q = ek.unflat(ek.flat(p), p)
    assert all(np.array_equal(p[k], q[k]) and p[k].shape == q[k].shape for k in ek.KEYS)


def test_write_rows_creates_folder_and_header(tmp_path):
    ek.write_rows(tmp_path / "x" / "r.csv", [{"a": 1, "b": "塞車"}])
    with open(tmp_path / "x" / "r.csv", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [{"a": "1", "b": "塞車"}]


def test_time_band_boundaries():
    assert list(ek.time_band([6.99, 7, 9, 17, 19, 22, 5.9])) == ["離峰", "晨峰", "離峰", "昏峰", "離峰", "夜間", "夜間"]


def test_day_bootstrap_needs_two_days_and_brackets_a_constant_difference():
    rng = np.random.default_rng(0)
    assert np.isnan(ek.day_bootstrap(np.array([1.0]), np.array([1]), rng)).all()
    assert np.allclose(ek.day_ci([0.5] * 6, [1, 1, 2, 2, 3, 3], rng), 0.5)


def test_num_treats_blank_as_missing():
    assert pk.num("2.5") == 2.5 and pk.num("") is None


def test_median_mad_is_scaled_to_standard_deviation():
    med, mad = _median_mad([1, 2, 3, 4, 100])
    assert med == 3 and mad == pytest.approx(1.4826)


def test_encrypted_secret_is_bound_to_kind_and_length():
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    aead, aad = ChaCha20Poly1305(bytes(32)), _aad("share", 1, 2, 3, 4)
    ct = _encrypt(aead, b"x" * 32, aad)
    assert _decrypt(aead, ct, aad, 32) == b"x" * 32
    assert _decrypt(aead, ct, aad, 31) is None and _decrypt(aead, "zz", aad, 32) is None
    assert _decrypt(aead, ct, _aad("eshare", 1, 2, 3, 4), 32) is None


def test_read_json_default_only_when_file_is_missing(tmp_path):
    assert read_json(tmp_path / "no.json", []) == []
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):  # 檔案壞掉要報錯，不能當成空的（撤銷清單會因此失效）
        read_json(tmp_path / "bad.json", [])


def test_retry_locked_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr("security.time.sleep", lambda s: None)
    calls = []

    def locked(ok_after):
        calls.append(1)
        if len(calls) <= ok_after:
            raise PermissionError
        return "ok"
    assert _retry_locked(lambda: locked(3)) == "ok" and len(calls) == 4
    calls.clear()
    with pytest.raises(PermissionError):
        _retry_locked(lambda: locked(99), tries=5)
    assert len(calls) == 5


def test_key_hex_covers_private_and_public_keys():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.from_private_bytes(b"k" * 32)
    assert key_hex(k) == (b"k" * 32).hex() and key_hex(k.public_key()) == k.public_key().public_bytes_raw().hex()
