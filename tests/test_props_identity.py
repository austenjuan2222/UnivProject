"""過去修過的 bug 的屬性測試（二）：VD 身分綁定、撤銷、金鑰輪替與到期。方括號是當初修正的 commit。"""
import unittest
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import given, settings
from hypothesis import strategies as st

import security
from secagg import provision_agreement_keys
from security import (key_expiry, load_server_public_key, load_server_secrets, load_vd_key, load_vd_verify_keys,
                      provision_keys, revoke_vd, rotate_server, rotate_vd)
from tests.props import Server, key_of, train_metrics, train_reply

N = 4
_TEMPLATE = None


@contextmanager
def key_dir(n=N):
    """每個例子一份全新的金鑰資料夾（從範本複製，省掉重新產生）。"""
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = tempfile.TemporaryDirectory()
        provision_keys(_TEMPLATE.name, N)
        provision_agreement_keys(_TEMPLATE.name, N)
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(_TEMPLATE.name, d, dirs_exist_ok=True)
        yield Path(d)


# ---- 編號與節點的綁定 ----

# 一則訊息：（宣稱的編號, 從哪個節點送, 有沒有那個編號的正確金鑰）。節點 0～3 是誠實 VD 自己的，8、9 是攻擊者的
messages = st.lists(st.tuples(st.integers(0, 3), st.sampled_from([0, 1, 2, 3, 8, 9]), st.booleans()), max_size=8)


@given(rounds=st.lists(messages, min_size=1, max_size=4), order=st.randoms(use_true_random=False))
def test_bound_vd_can_never_be_blocked_or_impersonated(rounds, order):
    """[a14c052／49b5295] 已綁定的誠實 VD 曾能被「拿偷來的金鑰、從別的節點搶先送」擋掉；冒用者的更新也不能進平均。"""
    srv = Server(range(4))
    srv.train([train_reply(p) for p in range(4)])
    for r, attack in enumerate(rounds, 2):
        srv.start(r)
        # 攻擊訊息：節點和編號不符，或金鑰錯
        msgs = [(p, n, train_reply(p, metrics=train_metrics(p, r), rnd=r, node=100 + n, key=key_of(p) if ok else b"x" * 32))
                for p, n, ok in attack if p != n]
        # 被入侵的節點（會冒用別人編號的誠實編號節點）不要求它自己的更新一定被收
        shady = {n for _, n, _ in msgs}
        msgs += [(p, p, train_reply(p, metrics=train_metrics(p, r), rnd=r)) for p in range(4)]
        order.shuffle(msgs)
        srv.train([m for _, _, m in msgs], r)
        assert set(range(4)) - shady <= set(srv.used)
        assert len(srv.used) == len(set(srv.used))
        assert {p: 100 + p for p in range(4)} == srv.g._node_of_pid


@given(rounds=st.lists(messages, min_size=1, max_size=5))
def test_rejected_messages_leave_no_binding(rounds):
    """[c3d40ec] 被拒絕的訊息也留下綁定：攻擊者不必有金鑰，就能先把別人的編號綁到自己的節點。"""
    srv = Server(range(4))
    for r, msgs in enumerate(rounds, 1):
        srv.start(r)
        before = dict(srv.g._node_of_pid)
        srv.train([train_reply(p, metrics=train_metrics(p, r), rnd=r, node=100 + n, key=key_of(p) if ok else b"x" * 32)
                   for p, n, ok in msgs], r)
        proven = {(p, 100 + n) for p, n, ok in msgs if ok}
        now = srv.g._node_of_pid
        assert all(now[p] == before[p] for p in before)  # 已綁的不會被改
        assert all((p, n) in proven for p, n in now.items() if p not in before)
        assert {n: p for p, n in now.items()} == srv.g._pid_of_node  # 一對一


@given(nodes=st.lists(st.integers(0, 5), min_size=2, max_size=6))
def test_contested_new_id_goes_to_nobody_and_each_node_counts_once(nodes):
    """[c3d40ec／49b5295] 還沒綁的編號同輪被多個節點搶：先到的贏；同一節點重送的更新被平均算好幾次。"""
    srv = Server(range(4))
    srv.train([train_reply(0, node=200 + n) for n in nodes])
    assert srv.used == ([0] if len(set(nodes)) == 1 else [])


@given(revoked=st.sets(st.integers(0, 3)), rounds=st.integers(1, 3), nodes=st.sampled_from([(100,), (300,), (100, 300)]))
def test_revoked_vd_never_returns(revoked, rounds, nodes):
    """[5c45946] 撤銷後的 VD（或偷到它金鑰的人）從哪個節點送都不收；沒開驗證時撤銷沒有效果，要報錯而不是假裝成功。"""
    srv = Server(range(4))
    srv.train([train_reply(p) for p in range(4)])
    for p in revoked:
        srv.g.revoke(p)
    for r in range(2, 2 + rounds):
        srv.start(r)
        srv.train([train_reply(p, metrics=train_metrics(p, r), rnd=r, node=node) for p in range(4)
                   for node in ((n + p for n in nodes) if p in revoked else (100 + p,))], r)
        assert set(srv.used) == set(range(4)) - revoked
    with pytest.raises(ValueError):
        Server(range(4), vd_keys=None).g.revoke(0)


# ---- 金鑰檔 ----

ops = st.lists(st.tuples(st.sampled_from(["revoke", "rotate", "provision", "allow"]), st.integers(-1, 5)), max_size=6)


@given(ops)
def test_key_store_invariants_under_any_sequence_of_operations(sequence):
    """[b558e92] 每台各自的隨機金鑰（曾由一把主密鑰導出）；[7406f2c] 撤銷寫進檔案、刪掉舊金鑰；
    [c1ad6d4] 輪替打錯編號不能多出新身分、不能動到表格。"""
    with key_dir() as d:
        revoked, dead = set(), set()  # dead：撤銷或輪替過、不該再有效的金鑰
        for op, pid in sequence:
            _, table = load_server_secrets(d)
            files = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
            if op == "provision":
                provision_keys(d, N)
            elif op == "revoke" and 0 <= pid < N:
                dead |= {table[pid]} & set(table.values()) if pid in table else set()
                revoke_vd(d, pid)
                revoked.add(pid)
                assert not (d / f"vd-{pid}.key").exists() and not (d / f"vd-{pid}.ed25519").exists()
            elif op == "allow" and pid in revoked:  # 管理者從清單移除再重新配發
                (d / "server" / "revoked.json").write_text(json.dumps(sorted(revoked - {pid})))
                revoked.discard(pid)
                provision_keys(d, N)
            elif op == "rotate":
                if pid in table and pid not in revoked:
                    old_x = (d / f"vd-{pid}.x25519").read_text()
                    old_pub = load_vd_verify_keys(d)[pid].public_bytes_raw()
                    dead.add(table[pid])
                    rotate_vd(d, pid)
                    assert (d / f"vd-{pid}.x25519").read_text() != old_x
                    assert load_vd_verify_keys(d)[pid].public_bytes_raw() != old_pub
                else:
                    with pytest.raises(ValueError):
                        rotate_vd(d, pid)
                    assert files == {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
            _, table = load_server_secrets(d)
            assert not revoked & set(table) and not revoked & set(load_vd_verify_keys(d))
            assert set(table) == set(range(N)) - revoked
            assert not dead & set(table.values())
            assert len(set(table.values())) == len(table)
            for p, k in table.items():
                assert load_vd_key(d, p) == k  # VD 的檔案和伺服器的表一致
            assert not list(d.rglob("*.tmp"))
            if os.name == "posix":
                secrets = [*d.glob("vd-*.key"), *d.glob("vd-*.ed25519"), *d.glob("vd-*.x25519"), *(d / "server").iterdir()]
                loose = [p.name for p in secrets if p.name != "revoked.json" and p.stat().st_mode & 0o077]
                assert loose == []


NOW, DAY = 1_800_000_000.0, 86400
issued_values = st.one_of(st.none(), st.booleans(), st.text(max_size=4), st.sampled_from([float("nan"), float("inf"), float("-inf"), 10**400, 0, NOW + 2 * DAY, 1e300]),
                          st.floats(NOW - 60 * DAY, NOW + 5 * DAY))


@given(values=st.lists(issued_values, min_size=N, max_size=N), missing=st.sets(st.integers(0, N - 1)), age=st.integers(1, 40))
def test_bad_or_old_issue_dates_fail_closed(values, missing, age):
    """[21ad907／b5fac9f] 簽發紀錄缺漏、NaN、天文數字、在未來：一律當過期；啟動時剛好跨過期限的也要在第一輪移除。"""
    with key_dir() as d:
        path = d / "server" / "key_issued.json"
        path.write_text(json.dumps({str(p): v for p, v in enumerate(values) if p not in missing}))
        _, table = load_server_secrets(d, age, NOW)
        ok = {p for p, v in enumerate(values) if p not in missing and type(v) in (int, float)
              and NOW - age * DAY <= v <= NOW + DAY}
        assert set(table) == ok == set(load_vd_verify_keys(d, age, NOW))
        exp = key_expiry(d, age)
        assert ok <= set(exp)  # 載入的每一把都有到期日，不會載入後永遠不過期
        assert all(exp[p] == values[p] + age * DAY for p in ok)


@given(age=st.floats(1, 40), step=st.floats(0, 100), old=st.floats(1, 400))
def test_reprovisioning_never_extends_an_old_key(age, step, old):
    """[21ad907] 舊金鑰沒有簽發紀錄時被當成剛簽發：每次重開伺服器都自動延期。"""
    with key_dir() as d:
        (d / "server" / "key_issued.json").unlink()
        t = NOW - old * DAY
        for p in range(N):
            os.utime(d / f"vd-{p}.key", (t, t))
        for _ in range(2):
            with mock.patch.object(security.time, "time", return_value=NOW + step * DAY):
                provision_keys(d, N)
        issued = json.loads((d / "server" / "key_issued.json").read_text())
        assert all(v == pytest.approx(t, abs=1) for v in issued.values())


@given(expiry=st.lists(st.floats(0, 10), min_size=4, max_size=4), clocks=st.lists(st.floats(0, 12), min_size=1, max_size=4))
def test_keys_that_expire_mid_run_stop_working(expiry, clocks):
    """[b5fac9f] 有效期限只在啟動時檢查：執行到一半到期的金鑰一直能用到重開。"""
    now = [0.0]
    srv = Server(range(4), key_expiry=dict(enumerate(expiry)), clock=lambda: now[0])
    for r, t in enumerate(sorted(clocks), 1):
        now[0] = t
        srv.start(r)
        srv.train([train_reply(p, metrics=train_metrics(p, r), rnd=r) for p in range(4)], r)
        assert srv.used == [p for p in range(4) if t <= expiry[p]]


# ---- 伺服器簽章金鑰輪替 ----

class Crash(Exception):
    pass


@contextmanager
def crash_at(step):
    """第 step 次寫檔（寫秘密檔或換檔）之前斷電。"""
    count = [0]

    def wrap(real):
        def f(*a, **k):
            count[0] += 1
            if count[0] == step:
                raise Crash
            return real(*a, **k)
        return f
    with mock.patch.object(security, "_write_secret", wrap(security._write_secret)), \
            mock.patch.object(security.os, "replace", wrap(os.replace)):
        yield


def server_pub(d):
    return load_server_secrets(d)[0].public_key().public_bytes_raw()


@given(crashes=st.lists(st.integers(1, 6), min_size=1, max_size=4), vd_reads=st.lists(st.booleans(), min_size=4, max_size=4))
def test_server_rotation_survives_a_crash_at_any_step(crashes, vd_reads):
    """[b2c9ae7] 換伺服器金鑰寫到一半當掉：公告的公鑰和手上的私鑰對不上，所有 VD 從此拒收。"""
    with key_dir() as d:
        for step, read in zip(crashes, vd_reads):
            try:
                with crash_at(step):
                    rotate_server(d)
            except Crash:
                if read:
                    load_server_public_key(d)  # 當掉期間 VD 剛好來讀，也不能讓它之後回不來
                rotate_server(d)  # 重跑一次就要恢復
            assert load_server_public_key(d).public_bytes_raw() == server_pub(d)
            assert not (d / "server" / "ed25519.key.next").exists()


@settings(max_examples=60)
@given(rotations=st.integers(1, 3), entry=st.integers(0, 2), field=st.sampled_from(["pub", "sig"]), at=st.integers(0, 63),
       flip=st.integers(1, 15), cut=st.booleans())
def test_tampered_key_chain_is_never_accepted(rotations, entry, field, at, flip, cut):
    """[b2c9ae7] 金鑰鏈任何一段被改過，VD 都要拒絕，而且不能把假公鑰寫進釘住的 server.pub。"""
    with key_dir() as d:
        pin = (d / "server.pub").read_text()
        genuine = {bytes.fromhex(pin)}
        for _ in range(rotations):
            rotate_server(d)
            genuine.add(server_pub(d))
        path = d / "server_chain.json"
        chain = json.loads(path.read_text())
        e = chain[entry % rotations]
        s = e[field]
        e[field] = s[:-2] if cut else s[:at] + f"{int(s[at], 16) ^ flip:x}" + s[at + 1:]
        path.write_text(json.dumps(chain))
        with pytest.raises(ValueError):
            load_server_public_key(d)
        assert (d / "server.pub").read_text() == pin


@given(rotations=st.integers(1, 3), stolen=st.integers(0, 2))
def test_stolen_old_server_key_cannot_fork_the_chain(rotations, stolen):
    """[3349c2e] VD 跟上新公鑰後沒存下來：偷到舊私鑰的人能從舊公鑰另接一條鏈，讓 VD 改信他。"""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    with key_dir() as d:
        old = []
        for _ in range(rotations):
            old.append(load_server_secrets(d)[0])
            rotate_server(d)
        real = load_server_public_key(d).public_bytes_raw()  # VD 已跟上
        evil = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
        i = stolen % rotations
        path = d / "server_chain.json"
        chain = json.loads(path.read_text())[:i]
        path.write_text(json.dumps([*chain, {"pub": evil.hex(), "sig": old[i].sign(security._rollover_msg(evil)).hex()}]))
        try:
            assert load_server_public_key(d).public_bytes_raw() == real
        except ValueError:
            pass  # 拒絕也可以，只是不能信假的
        with mock.patch.object(security, "_write_atomic", side_effect=PermissionError), mock.patch.object(security.time, "sleep"):
            # 存不下來就不能用（在還沒跟上的 VD 上）
            (d / "server.pub").write_text(old[0].public_key().public_bytes_raw().hex())
            with pytest.raises(PermissionError):
                load_server_public_key(d)
