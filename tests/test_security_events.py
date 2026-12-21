"""資安事件紀錄、連續認證失敗鎖定（Lecture 3 ATM 三次鎖卡、Lecture 6 休眠／喚醒）、異常流量偵測。"""
import json

import pytest

from security_events import AuthLockout, SecurityEventLog, TrafficMonitor, compare_table


def test_log_counts_and_jsonl_roundtrip(tmp_path):
    log = SecurityEventLog()
    log.add(1, 3, "bad_hmac", "warning", vd=3, detail="tag mismatch")
    log.add(1, 4, "accepted", "info", vd=4)
    log.add(2, 3, "bad_hmac", "warning", vd=3)
    assert log.counts()["bad_hmac"] == 2 and log.counts()["accepted"] == 1
    assert log.counts(severity="warning") == {"bad_hmac": 2}
    p = tmp_path / "events.jsonl"
    log.write_jsonl(p)
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {"round": 1, "node": 3, "vd": 3, "kind": "bad_hmac", "severity": "warning",
                       "detail": "tag mismatch"}
    assert SecurityEventLog.read_jsonl(p).counts() == log.counts()


def test_bad_severity_rejected():
    with pytest.raises(ValueError):
        SecurityEventLog().add(1, 0, "x", "critical")


def test_three_consecutive_failures_lock_node_then_cooldown_expires():
    log = SecurityEventLog()
    lk = AuthLockout(max_failures=3, cooldown_rounds=2, log=log)
    for r in (1, 2, 3):
        assert lk.allowed(9, r)
        lk.failure(9, r)
    assert not lk.allowed(9, 4) and not lk.allowed(9, 5)
    assert lk.allowed(9, 6)  # 3 + 1 + 2 輪冷卻
    assert log.counts()["lockout"] == 1
    assert log.counts()["blocked_while_locked"] == 2


def test_success_resets_counter():
    lk = AuthLockout(max_failures=3)
    lk.failure(1, 1)
    lk.failure(1, 2)
    lk.success(1)
    lk.failure(1, 3)
    lk.failure(1, 4)
    assert lk.allowed(1, 5)


def test_lockout_is_per_node_not_per_claimed_vd():
    """攻擊者冒用 VD 3 的編號亂試：被鎖的是攻擊者的節點，真正的 VD 3（另一個節點）不受影響。"""
    lk = AuthLockout(max_failures=3, cooldown_rounds=10)
    for r in (1, 2, 3):
        lk.failure("attacker-node", r)
    assert not lk.allowed("attacker-node", 4)
    assert lk.allowed("vd3-node", 4)


def test_repeated_lockouts_recommend_revocation_but_do_not_revoke():
    log = SecurityEventLog()
    lk = AuthLockout(max_failures=1, cooldown_rounds=1, kill_after=2, log=log)
    lk.failure(5, 1)          # 第 1 次鎖，第 2 輪不能送
    assert not lk.allowed(5, 2)
    lk.failure(5, 3)          # 第 2 次鎖 → 建議撤銷（Kill 要管理者執行 scripts/revoke_vd.py）
    assert log.counts(severity="fatal") == {"revoke_recommended": 1}
    assert lk.allowed(5, 5)   # 只建議，不自動撤銷


def test_admin_wake_unlocks():
    log = SecurityEventLog()
    lk = AuthLockout(max_failures=1, cooldown_rounds=100, log=log)
    lk.failure(2, 1)
    assert not lk.allowed(2, 2)
    lk.wake(2, 2)
    assert lk.allowed(2, 2) and log.counts()["wake"] == 1


@pytest.mark.parametrize("kw", [{"max_failures": 0}, {"cooldown_rounds": 0}, {"kill_after": 0}])
def test_bad_lockout_params(kw):
    with pytest.raises(ValueError):
        AuthLockout(**kw)


def test_traffic_monitor_flags_flood_size_and_unknown_node():
    log = SecurityEventLog()
    tm = TrafficMonitor(known_nodes={0, 1, 2, 3, 4}, max_msgs_per_round=1, size_ratio=3.0, log=log)
    for n in range(4):
        tm.observe(1, n, 6300)
    tm.observe(1, 4, 6300 * 10)      # 太大
    for _ in range(5):
        tm.observe(1, 2, 6300)       # 同一輪送 6 份
    tm.observe(1, 99, 6300)          # 沒註冊的節點
    events = tm.close_round(1)
    kinds = {(e.kind, e.node) for e in events}
    assert ("size_anomaly", 4) in kinds and ("flood", 2) in kinds and ("unknown_node", 99) in kinds
    assert not any(e.node in (0, 1, 3) for e in events)


def test_traffic_monitor_normal_round_is_quiet_and_resets():
    tm = TrafficMonitor(known_nodes=set(range(8)))
    for n in range(8):
        tm.observe(1, n, 6300 + n)
    assert tm.close_round(1) == []
    assert tm.close_round(2) == []


def test_size_check_needs_enough_messages():
    tm = TrafficMonitor(size_ratio=3.0, min_for_size=3)
    tm.observe(1, 0, 10)
    tm.observe(1, 1, 10_000)
    assert tm.close_round(1) == []


def test_compare_table_lists_every_kind():
    a, b = SecurityEventLog(), SecurityEventLog()
    a.add(1, 0, "accepted", "info")
    b.add(1, 0, "accepted", "info")
    b.add(1, 1, "bad_hmac", "warning")
    t = compare_table({"正常": a, "攻擊": b})
    assert "| bad_hmac | warning | 0 | 1 |" in t and "| accepted | info | 1 | 1 |" in t
