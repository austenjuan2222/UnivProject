"""Lecture 4（SSL/TLS 記錄協定）在 LPWAN／5G 上行的應用層版本：分段、加密、MAC、序號、警示。"""
import numpy as np
import pytest

from secure_record import (
    OVERHEAD, RecordError, RecordReceiver, RecordSender, decode_arrays, derive_keys, encode_arrays, session_pair,
)

MASTER = bytes(range(32))
CR, SR = b"c" * 16, b"s" * 16


def _pair(**kw):
    return session_pair(MASTER, CR, SR, **kw)


def test_key_material_four_secrets_and_direction_separation():
    km = derive_keys(MASTER, CR, SR)
    assert len({km.c2s_key, km.s2c_key}) == 2 and len(km.c2s_key) == 32
    assert len({km.c2s_iv, km.s2c_iv}) == 2 and len(km.c2s_iv) == 12
    # 換任一個亂數或主秘密，金鑰都不同（同一把長期金鑰每次連線拿到不同的工作金鑰）
    assert derive_keys(MASTER, CR, b"t" * 16).c2s_key != km.c2s_key
    assert derive_keys(MASTER, b"d" * 16, SR).c2s_key != km.c2s_key
    assert derive_keys(bytes(32), CR, SR).c2s_key != km.c2s_key


@pytest.mark.parametrize("bad", [b"", b"x" * 15])
def test_short_master_or_random_rejected(bad):
    with pytest.raises(ValueError):
        derive_keys(bad, CR, SR)
    with pytest.raises(ValueError):
        derive_keys(MASTER, bad, SR)


def test_roundtrip_fragments_fit_mtu_and_hide_plaintext():
    tx, rx = _pair()
    msg = b"speed=87.5;" * 200  # 2.2 KB，要切成多段
    recs = tx.seal(msg, mtu=115)
    assert len(recs) > 1 and all(len(r) <= 115 for r in recs)
    assert all(b"speed=" not in r for r in recs)  # 竊聽者看不到內容（機密性）
    out = [rx.open(r) for r in recs]
    assert out[:-1] == [None] * (len(recs) - 1) and out[-1] == msg


def test_reordered_fragments_still_reassemble():
    tx, rx = _pair()
    msg = bytes(range(256)) * 4
    recs = tx.seal(msg, mtu=64)
    got = [rx.open(r) for r in reversed(recs)]
    assert got[-1] == msg and got[:-1] == [None] * (len(recs) - 1)


def test_any_bit_flip_is_fatal_alert_and_closes_session():
    tx, rx = _pair()
    rec = bytearray(tx.seal(b"hello vd", mtu=242)[0])
    for pos in (0, 3, len(rec) - 1):  # 標頭、序號、標籤都受保護
        tx2, rx2 = _pair()
        r = bytearray(tx2.seal(b"hello vd", mtu=242)[0])
        r[pos] ^= 1
        with pytest.raises(RecordError) as e:
            rx2.open(bytes(r))
        assert e.value.level == "fatal"
        with pytest.raises(RecordError):  # fatal 之後整條連線關閉，合法紀錄也不收
            rx2.open(tx2.seal(b"next", mtu=242)[0])
    assert rx.open(bytes(rec)) == b"hello vd"


def test_replay_of_same_record_rejected():
    tx, rx = _pair()
    rec = tx.seal(b"round 3 update", mtu=242)[0]
    assert rx.open(rec) == b"round 3 update"
    with pytest.raises(RecordError) as e:
        rx.open(rec)
    assert e.value.description == "replay"


def test_record_older_than_window_rejected():
    tx, rx = _pair(window=8)
    old = tx.seal(b"old", mtu=242)[0]
    for _ in range(10):
        rx.open(tx.seal(b"new", mtu=242)[0])
    with pytest.raises(RecordError) as e:
        rx.open(old)
    assert e.value.description == "replay"


def test_reflection_to_other_direction_rejected():
    """VD 送出的紀錄被中間人反射回 VD：方向金鑰不同，解不開（Lecture 4：client/server write key 分開）。"""
    (vd_tx, srv_rx), (srv_tx, vd_rx) = _pair(), session_pair(MASTER, CR, SR, direction="s2c")
    rec = vd_tx.seal(b"to server", mtu=242)[0]
    with pytest.raises(RecordError):
        vd_rx.open(rec)


def test_other_session_keys_cannot_open():
    tx, _ = _pair()
    _, rx_other = session_pair(MASTER, CR, b"z" * 16)
    with pytest.raises(RecordError):
        rx_other.open(tx.seal(b"x", mtu=242)[0])


def test_missing_fragment_never_delivers_partial_message():
    tx, rx = _pair()
    recs = tx.seal(b"A" * 500, mtu=64)
    assert all(rx.open(r) is None for i, r in enumerate(recs) if i != 2)
    assert rx.pending() == 1


def test_mtu_too_small_and_oversized_message_rejected():
    tx, _ = _pair()
    with pytest.raises(ValueError):
        tx.seal(b"x", mtu=OVERHEAD)
    with pytest.raises(ValueError):
        tx.seal(b"x" * (256 * 20 + 1), mtu=OVERHEAD + 20)  # 超過 255 段


def test_pending_messages_bounded_and_oldest_evicted():
    """掉包留下收不齊的訊息：最多留 max_pending 則，滿了丟最舊的，新訊息照收（不會掉幾包就永遠卡住）。"""
    tx, rx = _pair(max_pending=2)
    for _ in range(3):
        assert rx.open(tx.seal(b"B" * 300, mtu=64)[0]) is None  # 只收到第一段
    assert rx.pending() == 2 and any("evicted" in a.description for a in rx.alerts)
    assert [rx.open(r) for r in tx.seal(b"C" * 300, mtu=64)][-1] == b"C" * 300


def test_empty_message_roundtrip():
    tx, rx = _pair()
    assert rx.open(tx.seal(b"", mtu=51)[0]) == b""


def test_encode_arrays_roundtrip_and_rejects_bad_input():
    arrays = {"fc1.weight": np.arange(6, dtype=np.float32).reshape(2, 3), "q": np.array([1, 2], dtype=np.uint8)}
    out = decode_arrays(encode_arrays(arrays))
    assert set(out) == set(arrays)
    for k in arrays:
        assert out[k].dtype == arrays[k].dtype and np.array_equal(out[k], arrays[k])
    blob = encode_arrays(arrays)
    with pytest.raises(ValueError):
        decode_arrays(blob[:-1])  # 截斷
    with pytest.raises(ValueError):
        decode_arrays(b"\x00\x00\x00\x05{bad}")
    with pytest.raises(ValueError):
        encode_arrays({"o": np.array([object()])})


def test_full_model_update_over_lora_sf7():
    """1,569 個 float32（約 6.3 KB）的模型更新，切成 LoRa SF7 封包後完整還原。"""
    rng = np.random.default_rng(0)
    arrays = {"w": rng.standard_normal(1569).astype(np.float32)}
    tx, rx = _pair()
    recs = tx.seal(encode_arrays(arrays), mtu=242)
    res = [rx.open(r) for r in recs][-1]
    assert np.array_equal(decode_arrays(res)["w"], arrays["w"])


def test_non_strict_mode_drops_bad_record_but_keeps_session():
    """DTLS 式：無線鏈路上一包壞掉只丟那包，避免攻擊者塞一包垃圾就斷掉整條連線。"""
    tx, rx = _pair(strict=False)
    bad = bytearray(tx.seal(b"a", mtu=242)[0])
    bad[-1] ^= 1
    with pytest.raises(RecordError) as e:
        rx.open(bytes(bad))
    assert e.value.level == "warning" and not rx.closed
    assert rx.open(tx.seal(b"b", mtu=242)[0]) == b"b"


def test_forged_record_does_not_advance_replay_window():
    tx, rx = _pair(window=4)
    recs = [tx.seal(b"m%d" % i, mtu=242)[0] for i in range(3)]
    forged = bytearray(recs[2])
    forged[1:5] = (1000).to_bytes(4, "big")  # 偽造一個很大的序號
    rx2 = session_pair(MASTER, CR, SR, window=4, strict=False)[1]
    with pytest.raises(RecordError):
        rx2.open(bytes(forged))
    assert [rx2.open(r) for r in recs] == [b"m0", b"m1", b"m2"]
