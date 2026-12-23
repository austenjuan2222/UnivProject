"""過去修過的 bug 的屬性測試（三）：驗證檢查、更新長度上限、Krum 系列聚合。方括號是當初修正的 commit。"""
import unittest
from collections import Counter, deque

import numpy as np
import pytest
from flwr.serverapp.strategy import FedAvg
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from guard import HISTORY, ValidationFilter
from robust_agg import AGGREGATORS, _need, make_strategy
from tests.props import GLOBAL, Server, assert_sane, train_metrics, train_reply, update

score = lambda a: float(np.asarray(a["s"]).flat[0])  # noqa: E731 - 分數就是參數本身：越大越差


def ups(values) -> dict:
    return {p: {"s": np.array([float(v)])} for p, v in enumerate(values)}


def same_ids(n):
    return {p: p for p in range(n)}


normal = st.floats(4.9, 5.1)


# ---- 分組 ----

@given(n=st.integers(1, 40), group=st.integers(2, 6), seed=st.integers(0, 99))
def test_grouping_never_loses_or_repeats_an_update(n, group, seed):
    """[ce13adc] 最後一組併進前一組時寫錯位置，整組更新沒被檢查就放行。"""
    vals, seen = np.arange(n) * 1.0, []

    def record(a):
        seen.append(score(a))
        return 5.0
    f = ValidationFilter(record, group=group, seed=seed)
    f.screen(ups(vals))
    assert set(f.last_scores) == set(range(n))
    if n >= 2 * group:
        assert len(seen) == n // group  # 每組 group～2·group−1 份
    # 加權後的總和＝全部更新的總和：沒有遺漏也沒有重複
    marks = []
    f = ValidationFilter(lambda a: marks.append(score(a)) or float(len(marks)), group=group, seed=seed)
    f.screen(ups(vals))
    size = Counter(f.last_scores.values())
    assert sum(marks[int(g) - 1] * c for g, c in size.items()) == pytest.approx(vals.sum())


@given(secret=st.booleans(), group=st.integers(1, 4), bad=st.integers(0, 7), seed=st.integers(0, 5))
def test_secret_groups_never_leak_membership(secret, group, bad, seed):
    """[32c98a6／3857025] 分組要保密，紀錄卻寫出每台的組分數或被拒編號，等於公開分組。"""
    if secret and group == 1:
        with pytest.raises(ValueError):
            ValidationFilter(score, group=group, secret=True)
        return
    f = ValidationFilter(lambda a: float(np.asarray(a["a"]).flat[0]), group=group, secret=secret, seed=seed)
    srv = Server(range(8), validation_filter=f)
    srv.train([train_reply(p, update(50.0 if p == bad else 1.0 + p / 100)) for p in range(8)])
    text = srv.stats["val_rejected"]
    if secret:
        assert text == f"#{8 - len(srv.used)}" and srv.g.validation_scores == []
    else:
        assert sorted(text.split(";")) == sorted(str(p) for p in range(8) if p not in srv.used) or text == ""


@given(vals=st.lists(normal, min_size=1, max_size=5), group=st.integers(3, 4))
def test_small_rounds_still_update_last_scores(vals, group):
    """[32c98a6] 份數不夠分組、退回個別檢查時沒更新 last_scores，紀錄到上一輪的分數。"""
    f = ValidationFilter(score, group=group)
    f.screen(ups([1.0] * 12))
    f.screen(ups(vals))
    assert f.last_scores == {p: pytest.approx(v) for p, v in enumerate(vals)}


# ---- 重複編號 ----

@given(vals=st.lists(normal, min_size=5, max_size=8), dup=st.integers(0, 4), good_first=st.booleans(), bad=st.floats(20, 100))
def test_duplicate_id_cannot_shadow_a_bad_update(vals, dup, good_first, bad):
    """[a3a5296] 用自報編號當鍵：同一編號送一好一壞兩份，只檢查到其中一份，壞的混進平均。"""
    f = ValidationFilter(lambda a: float(np.asarray(a["a"]).flat[0]), margin=0.5)
    srv = Server([], vd_keys=None, validation_filter=f)
    rs = [train_reply(p, update(v), sign=False) for p, v in enumerate(vals)]
    rs.insert(0 if not good_first else len(rs), train_reply(dup, update(bad), sign=False, node=999))
    model = srv.train(rs)
    assert_sane(model)
    assert all(v.max() < 5.2 for v in model.values())
    assert sorted(srv.used) == list(range(len(vals)))  # 好的那份不受連累


@given(vals=st.lists(normal, min_size=5, max_size=9), who=st.data(), group=st.sampled_from([1, 2]))
def test_every_message_of_a_duplicated_id_is_rejected(vals, who, group):
    """[4110882／2ef3f74] 跨輪記憶模式下，同一編號同輪送兩份不同內容要全部拒絕，歷史只記一筆。"""
    n = len(vals)
    a, b = who.draw(st.lists(st.integers(0, n - 1), min_size=2, max_size=2, unique=True))
    ids = {**same_ids(n), a: b}
    f = ValidationFilter(score, memory=1.5, group=group)
    assert {a, b} <= f.screen(ups(vals), ids)
    assert len(f.history[b]) == 1 and a not in f.history


@given(copies=st.lists(st.integers(0, 4), max_size=6), vals=st.lists(normal, min_size=5, max_size=5))
def test_network_resend_of_identical_update_is_harmless(copies, vals):
    """[39c8120] 網路重送一模一樣的更新，被當成「同編號兩份」，誠實 VD 被拒絕。"""
    f = ValidationFilter(lambda a: float(np.asarray(a["a"]).flat[0]), margin=0.5, memory=2.9)
    srv = Server([], vd_keys=None, validation_filter=f)
    rs = [train_reply(p, update(v), sign=False) for p, v in enumerate(vals)]
    rs += [train_reply(p, update(vals[p]), sign=False) for p in copies]
    srv.train(rs)
    assert sorted(srv.used) == list(range(5))


# ---- 跨輪記憶 ----

@given(orders=st.lists(st.permutations(range(6)), min_size=1, max_size=6), z=st.floats(1, 5), outlier=st.floats(-100, 100))
def test_history_follows_the_vd_and_stays_within_bounds(orders, z, outlier):
    """[b0f9694] 歷史用「第幾份訊息」當鍵，回覆順序一變就記到別台；好的一輪記成負分，可以抵銷之後的壞分。"""
    vals = [4.9, 4.95, 5.0, 5.05, 5.1, 5.0 + outlier]
    f = ValidationFilter(score, z=z, memory=1e9)
    g = ValidationFilter(score, z=z, memory=1e9)
    for o in orders:
        f.screen({i: {"s": np.array([vals[vd]])} for i, vd in enumerate(o)}, dict(enumerate(o)))
        g.screen(ups(vals), same_ids(6))
    assert {k: list(v) for k, v in f.history.items()} == {k: pytest.approx(list(v)) for k, v in g.history.items()}
    assert all(0 <= x <= z for h in f.history.values() for x in h)


@given(seed=st.integers(0, 200), attackers=st.sets(st.integers(0, 23), max_size=2), kind=st.sampled_from([60.0, float("nan")]))
def test_group_memory_bans_only_repeat_offenders(seed, attackers, kind):
    """[2ef3f74／95987e2] 分組記憶用絕對門檻、永久排除：誠實 VD 碰巧常和攻擊者同組就回不來；讓模型輸出 NaN 的反而沒被記。"""
    f = ValidationFilter(score, group=4, memory=1.0, seed=seed)
    rng = np.random.default_rng(seed)
    out = Counter()
    for _ in range(40):
        f.screen({p: {"s": np.array([kind if p in attackers else rng.normal(5, 0.05)])} for p in range(24)}, same_ids(24))
        out.update(f.banned.keys())
        assert all(len(h) <= HISTORY and all(0 <= x <= f.z for x in h) for h in f.history.values())
        assert all(until - f._round <= 16 * 2 ** (f._strikes[vd] - 1) for vd, until in f.banned.items())  # 一定有期限
    for a in attackers:
        assert out[a] >= 16  # 一直作怪的大部分時間在外面
    honest = [out[p] for p in range(24) if p not in attackers]
    assert np.mean(honest) < 8


@given(strikes=st.integers(1, 4), clean=st.integers(8, 20))
def test_bans_double_expire_and_are_forgiven(strikes, clean):
    """[2ef3f74／95987e2] 再犯期限加倍；期滿清掉紀錄重新觀察；乾淨 8 輪後之前的紀錄不再加重。"""
    f = ValidationFilter(score, group=2, memory=1.0)

    def tick(bad):
        f._round += 1
        f._update_bans()
        for vd in range(8):
            if vd not in f.banned:
                f.history.setdefault(vd, deque(maxlen=HISTORY)).append(3.0 if vd == 0 and bad else 0.0)
    lengths = []
    for _ in range(strikes):
        while 0 not in f.banned:
            tick(True)
        lengths.append(f.banned[0] - f._round)
        while 0 in f.banned:
            tick(True)
    assert lengths == [16 * 2**i for i in range(strikes)]
    f.history[0].clear()
    for _ in range(clean + 1):
        tick(False)
    assert 0 not in f.banned and 0 not in f._strikes


# ---- 分層與對比 ----

@given(jam=st.integers(1, 2), free=st.integers(5, 8), bad=st.floats(20, 1000), noise=st.floats(0, 0.1))
def test_tiny_stratum_is_not_exempt_from_checking(jam, free, bad, noise):
    """[ff605f7] 某類路段這輪不到 3 份、判斷不了就直接放行：躲進小類別就不受檢查。"""
    vals = [bad] + [5.0] * (jam - 1) + [5.0 + noise * i / free for i in range(free)]
    strata = {p: "jam" if p < jam else "free" for p in range(len(vals))}
    f = ValidationFilter(score, margin=0.1, strata=strata)
    assert f.screen(ups(vals), same_ids(len(vals))) == {0}


@given(jam=st.lists(normal, min_size=5, max_size=8), broken=st.sampled_from([np.nan, np.inf, -np.inf]), tiny=st.floats(0, 1e-4), who=st.integers(0, 4))
def test_contrast_rejects_broken_free_flow_but_not_tiny_differences(jam, broken, tiny, who):
    """[1600f4f] 順暢分數是 NaN 的被放行；大家順暢誤差幾乎一樣時 MAD≈0，好一點點就被放大成可疑。"""
    f = ValidationFilter(lambda a: tuple(a["s"]), z=4.0, contrast=1.0)
    n = len(jam)
    assert who in f.screen({p: {"s": np.array([j, broken if p == who else 2.0])} for p, j in enumerate(jam)})
    med = np.median(jam)
    mad = np.median(np.abs(np.array(jam) - med)) * 1.4826
    # 塞車誤差只差 3 個 MAD（門檻 4）、順暢誤差只好一點點：不能被擋
    edge = med + 3 * mad
    bad = f.screen({p: {"s": np.array([edge if p == n else jam[p], 2.0 - tiny if p == n else 2.0])} for p in range(n + 1)})
    med2, vals2 = np.median([*jam, edge]), np.array([*jam, edge])
    mad2 = np.median(np.abs(vals2 - med2)) * 1.4826 + 1e-9
    if (edge - med2) / mad2 < 3.8:
        assert n not in bad


# ---- 更新長度上限 ----

@given(zeros=st.integers(0, 6), honest=st.lists(st.floats(0.5, 1.0), min_size=3, max_size=6), big=st.floats(10, 1000))
def test_zero_updates_cannot_drag_the_norm_cap_down(zeros, honest, big):
    """[7876caf] 攻擊者一直送「沒有變化」的更新，把長度中位數拉到 0，誠實 VD 全部被縮小。"""
    srv = Server(range(20), norm_cap=2.0)
    vals = [0.0] * zeros + honest + [big]
    srv.train([train_reply(p, update(v)) for p, v in enumerate(vals)])
    clipped = {int(x) for x in srv.stats["clipped"].split(";") if x}
    assert clipped == {len(vals) - 1}


# ---- Krum 系列 ----

@settings(max_examples=30)
@given(name=st.sampled_from(["krum", "multikrum", "bulyan"]), f=st.integers(1, 2), planned=st.integers(0, 4), lost=st.integers(0, 8),
       seed=st.integers(0, 99))
def test_krum_family_recomputes_limits_after_dropout(name, f, planned, lost, seed):
    """[3596a48] 有 VD 斷線後仍用原定人數：Multi-Krum 連惡意更新一起挑進來，或前提不成立還照樣聚合。"""
    cls = AGGREGATORS[name]
    n = _need(cls, f) + planned
    alive = n - min(lost, n - 1)
    assume(alive > f)

    rng = np.random.default_rng(seed)
    srv = Server(range(n))
    srv.g.inner = make_strategy(name, f, n, dict(train_metrics_aggr_fn=lambda rs, _k: srv.used.extend(rs) or None))
    # 還在線的裡面有 f 台攻擊者，遠遠偏離
    rs = [train_reply(p, {k: np.full(v.shape, 100.0 + p, np.float32) if p < f else rng.normal(1, 0.01, v.shape).astype(np.float32)
                          for k, v in GLOBAL.items()}, train_metrics(p)) for p in range(alive)]
    model = srv.train(rs)
    if alive < _need(cls, f):
        assert model is None
    else:
        assert_sane(model)
        assert all(abs(v - 1).max() < 0.5 for v in model.values())
        assert len(srv.used) == alive  # 指標記錄所有有效回覆，不只被選中的


@given(name=st.sampled_from(["krum", "multikrum", "bulyan"]), f=st.integers(-2, 5), n=st.integers(1, 30))
def test_impossible_byzantine_settings_fail_at_startup(name, f, n):
    """[7a5994a] byzantine-f 不足以成立時要在設定階段就報錯，不是跑到一半。"""
    if f < 0 or n < (4 * f + 3 if name == "bulyan" else 2 * f + 3):
        with pytest.raises(ValueError):
            make_strategy(name, f, n, {})
    else:
        assert isinstance(make_strategy(name, f, n, {}), FedAvg)
