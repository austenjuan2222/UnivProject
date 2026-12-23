"""過去修過的 bug 的屬性測試（一）：伺服器收回覆與聚合。每個測試開頭的方括號是當初修正的 commit。

共同的底線：一台持合法金鑰的 VD 不管回什麼，都不能讓整輪當掉、不能把全域模型弄成 NaN，也不能連累誠實 VD。
"""
import unittest
import io
import json
import math
import struct
from unittest import mock

import numpy as np
import pytest
from flwr.app import Array, ArrayRecord, ConfigRecord, MetricRecord, RecordDict
from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, dp_fixed_clipping
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

import results_log
from guard import (AUTH, CollusionFilter, _majority_metric_keys, _secagg_metrics_ok, _SECAGG_INT_METRICS,
                   attach_update_tag, npy_header, verify_reply)
from robust_agg import AdaptiveClipping
from security import canonical_metrics, sign_update, verify_update
from tests.props import (GLOBAL, Server, array_record, assert_sane, eval_metrics, eval_reply, key_of, quiet,
                         to_reply, train_metrics, train_reply, update, weird_numbers)

HONEST = [0, 1, 2]
BAD = 3
position = st.integers(0, 3)  # 壞回覆排第幾個：順序不能影響結果


def with_bad(bad, pos, reply=train_reply):
    rs = [reply(p) for p in HONEST]
    rs.insert(pos, bad)
    return rs


def honest_only(srv, model):
    """壞的那份被拒絕、誠實三台照常平均（它們都送 1.0）。"""
    assert_sane(model)
    assert srv.used == HONEST
    for v in model.values():
        np.testing.assert_allclose(v, 1.0)


# ---- 簽章與格式 ----

@given(tag=st.text(max_size=80), pos=position)
def test_any_text_tag_is_rejected_without_crashing(tag, pos):
    """[391444b] 非 ASCII 的 HMAC 標籤讓 compare_digest 丟例外，不用金鑰就能弄當整輪。"""
    assert verify_update(key_of(0), GLOBAL, 1, 0, tag) is False
    bad = train_reply(BAD, sign=False)
    bad.content[AUTH] = ConfigRecord({"tag": tag})
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(bad, pos)))


@given(auth=st.dictionaries(st.sampled_from(["tag", "sig", "x"]), st.one_of(st.integers(), st.binary(max_size=4), st.lists(st.integers(), max_size=2)), max_size=2),
       extra=st.sets(st.sampled_from(["junk", "arrays2", "config"]), max_size=2), pos=position,
       kind=st.sampled_from(["train", "eval"]))
def test_missing_tag_or_extra_records_never_crash(auth, extra, pos, kind):
    """[9d8c18c] auth 紀錄少了 tag、型別不對，或多塞別的紀錄，驗簽前就讓伺服器當掉。"""
    make = train_reply if kind == "train" else eval_reply
    bad = make(BAD)
    if auth or not extra:
        bad.content[AUTH] = ConfigRecord(auth)
    for name in extra:
        bad.content[name] = MetricRecord({"x": 1})
    srv = Server(range(4))
    if kind == "train":
        honest_only(srv, srv.train(with_bad(bad, pos)))
    else:
        srv.evaluate(with_bad(bad, pos, eval_reply))
        assert srv.logger.rounds[1]["n_eval_clients"] == 3


@given(values=st.dictionaries(st.sampled_from(["partition-id", "num-examples", "round", "train-loss", "unit-weight"]),
                              st.one_of(st.text(max_size=5), st.just("1.0"), st.booleans(), st.binary(max_size=3), st.floats()), min_size=1),
       pos=position)
def test_config_record_as_metrics_is_rejected(values, pos):
    """[e3c2575] 指標改用 ConfigRecord 放字串（"1.0"）：float() 過得了、int() 卻當掉。"""
    c = RecordDict({"arrays": array_record(update(1.0)),
                    "metrics": ConfigRecord({**train_metrics(BAD), **values})})
    c[AUTH] = ConfigRecord({"tag": "00"})
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(to_reply(c, 103), pos)))


@given(name=st.sampled_from(sorted(set(train_metrics(0)) - {"partition-id"})),
       value=st.lists(st.one_of(st.floats(), st.integers(-3, 3)).map(float), min_size=1, max_size=3), pos=position)
def test_list_metrics_are_rejected_even_when_signed(name, value, pos):
    """[28da2dc／595a218] 簽得過 HMAC 的列表型指標，寫紀錄時 float([..]) 讓整輪當掉。"""
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(train_reply(BAD, metrics=train_metrics(BAD, **{name: value})), pos)))


@given(name=st.sampled_from(["round", "dp-steps", "diverged", "num-test", "num-examples", "unit-weight"]),
       value=weird_numbers, pos=position)
def test_any_count_metric_value_never_crashes_or_corrupts_log(name, value, pos):
    """[b6edcee／f72a726] 計數欄位放 NaN、inf、小數或天文數字：int() 丟例外，或把紀錄的平均變成 NaN。"""
    srv = Server(range(4))
    model = srv.train(with_bad(train_reply(BAD, metrics=train_metrics(BAD, **{name: value})), pos))
    assert_sane(model)
    assert set(HONEST) <= set(srv.used)
    row = srv.logger.rounds[1]
    assert 0 <= row["n_diverged"] <= 4 and math.isfinite(row["local_mae_kmh"])
    assert list(srv.logger.rounds) == [1]  # 沒有寫進別輪


@given(name=st.sampled_from(["round", "num-examples", "num-jam", "ft-diverged", "partition-id"]),
       value=weird_numbers, pos=position)
def test_any_eval_count_value_never_crashes(name, value, pos):
    """[f72a726／b6edcee] 評估回覆的計數欄位（num-jam、ft-diverged…）同樣不能弄當紀錄。"""
    def reply(p):
        return eval_reply(p, eval_metrics(p, **{"ft-diverged": 0}))
    m = eval_metrics(BAD, **{"ft-diverged": 0, name: value})
    c = RecordDict({"metrics": MetricRecord(m)})
    c[AUTH] = ConfigRecord({"tag": sign_update(key_of(BAD), {}, 1, BAD, "eval|" + canonical_metrics(m))})
    srv = Server(range(4))
    srv.evaluate(with_bad(to_reply(c, 103, "evaluate"), pos, reply))
    row = srv.logger.rounds[1]
    assert row["n_eval_clients"] >= 3 and 0 <= row["n_ft_diverged"] <= 4
    assert math.isfinite(row["mae_kmh"]) and math.isfinite(row["jam_mae_kmh"])


@given(rnd=st.integers(0, 50).filter(lambda r: r != 1), pos=position)
def test_self_reported_round_must_match(rnd, pos):
    """[91917b3] 簽的是第 1 輪、指標卻自報別輪：紀錄會寫進錯的那一輪。"""
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(train_reply(BAD, metrics=train_metrics(BAD, rnd)), pos)))
    bad = eval_metrics(BAD, rnd)
    srv.evaluate(with_bad(eval_reply(BAD, bad), pos, eval_reply))
    assert list(srv.logger.rounds) == [1]


# ---- 指標欄位不一致 ----

@given(drop=st.sets(st.sampled_from(sorted(set(train_metrics(0)) - {"partition-id", "num-examples"}))),
       extra=st.dictionaries(st.text(min_size=1, max_size=6), st.floats(-10, 10), max_size=2), pos=position)
def test_one_reply_with_different_metric_keys_is_dropped(drop, extra, pos):
    """[28da2dc／7134c34] 多簽或少簽一個欄位，Flower 的 FedAvg 就中止整次訓練。"""
    m = {k: v for k, v in train_metrics(BAD).items() if k not in drop} | extra
    assume(set(m) != set(train_metrics(BAD)))
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(train_reply(BAD, metrics=m), pos)))


KEYSETS = [frozenset("ab"), frozenset("abc"), frozenset("a")]


@given(st.lists(st.lists(st.sampled_from(KEYSETS), max_size=7), min_size=1, max_size=6))
def test_metric_key_vote_only_remembers_real_majorities(rounds):
    """[e96d570] 「最多但沒過半」的欄位集合也被記成下一輪同票的參考；攻擊者可藉此接管多數決。"""
    last = None
    for sets in rounds:
        msgs = [to_reply(RecordDict({"metrics": MetricRecord({k: 1 for k in s})}), 1) for s in sets]
        kept, new = _majority_metric_keys(msgs, last)
        count = {s: sets.count(s) for s in KEYSETS}
        top = [s for s in KEYSETS if sets and count[s] == max(count.values())]
        majority = next((s for s in KEYSETS if 2 * count[s] > len(sets)), None)
        assert new == (majority or last)
        want = top[0] if len(top) == 1 else (last if last in top else None)  # 同票看上一輪過半的那個
        assert len(kept) == count.get(want, 0)
        assert all(frozenset(m.content["metrics"]) == want for m in kept)
        last = new


@given(missing=st.sets(st.integers(0, 3)), key=st.sampled_from(["num-examples", "unit-weight"]))
def test_missing_weight_field_never_aborts_even_when_majority(missing, key):
    """[caaea88] 過半回覆都漏掉聚合用的權重欄位：多數決把它們留下，加權平均時整輪當掉。"""
    srv = Server(range(4), weight_key=key)
    model = srv.train([train_reply(p, metrics={k: v for k, v in train_metrics(p).items() if not (p in missing and k == key)})
                       for p in range(4)])
    good = [p for p in range(4) if p not in missing]
    assert srv.used == good
    assert (model is None) == (not good)


@given(value=weird_numbers.filter(lambda v: v != 1), pos=position)
def test_unit_weight_can_only_be_one(value, pos):
    """[f65a58b／3bda034] client-level DP 靠每台權重相同；自報別的 unit-weight 就能放大自己。"""
    srv = Server(range(4), weight_key="unit-weight")
    honest_only(srv, srv.train(with_bad(train_reply(BAD, metrics=train_metrics(BAD, **{"unit-weight": value})), pos)))


# ---- 參數內容 ----

def corrupt(arrays, how, value, k):
    a = {n: v.copy() for n, v in arrays.items()}
    if how == "value":
        a[k].flat[0] = value
    elif how == "shape":
        a[k] = np.ones(a[k].size + 1, np.float32)
    elif how == "missing":
        del a[k]
    elif how == "extra":
        a["zz"] = np.ones(1, np.float32)
    elif how == "scalar":
        a[k] = np.ones((1, 1), np.float32)
    return a


@given(how=st.sampled_from(["value", "shape", "missing", "extra", "scalar"]),
       value=st.sampled_from([np.nan, np.inf, -np.inf]), k=st.sampled_from(["a", "b"]), pos=position)
def test_nonfinite_or_misshaped_update_only_hurts_itself(how, value, k, pos):
    """[c4cfb54／5f3a339] 含 NaN／inf 或形狀不符的更新讓全域模型變 NaN，或讓聚合當掉。"""
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(train_reply(BAD, corrupt(update(1.0), how, value, k)), pos)))


@given(dtype=st.sampled_from([np.float64, np.float16, np.int32, np.uint32, np.bool_]), pos=position)
def test_global_model_dtype_never_changes(dtype, pos):
    """[91917b3] float64 的更新排第一時，全域模型整個變 float64，下一輪所有 VD 都拒收。"""
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(train_reply(BAD, update(1.0, dtype)), pos)))


@given(n=st.one_of(st.integers(-5, 2**62), st.floats()), others=st.lists(st.integers(1, 1000), min_size=1, max_size=5))
def test_self_reported_sample_count_cannot_take_over(n, others):
    """[c4cfb54／5f3a339] 自報天文數字的筆數，在 FedAvg 下等於一台蓋過所有人。"""
    ns = [*others, n]
    srv = Server(range(len(ns)))
    model = srv.train([train_reply(p, update(1.0 if p < len(others) else 0.0), train_metrics(p, **{"num-examples": v}))
                       for p, v in enumerate(ns)])
    if model is None:
        return
    assert_sane(model)
    if len(ns) - 1 in srv.used and len(srv.used) >= 2:
        assert 0 < n <= 2**31
        if len(ns) >= 3:
            assert n <= 10 * np.median(ns)


@given(perms=st.lists(st.permutations(sorted(GLOBAL)), min_size=2, max_size=4), vals=st.lists(st.floats(-2, 2), min_size=4, max_size=4),
       clip=st.booleans())
def test_parameter_key_order_does_not_matter(perms, vals, clip):
    """[7ef846c] 簽章照名稱、DP 裁剪與平均卻照位置：合法 VD 只重排參數就能讓裁剪錯位或當掉。"""
    def run(order):
        wrap = (lambda s: DifferentialPrivacyServerSideFixedClipping(s, 1.0, 0.5, len(perms))) if clip else (lambda s: s)
        srv = Server(range(len(perms)), wrap=wrap)
        ups = [{"a": np.full((2, 3), vals[p], np.float32), "b": np.full(2, -vals[p] + 0.1, np.float32)} for p in range(len(perms))]
        with mock.patch("numpy.random.normal", side_effect=lambda loc=0.0, scale=1.0, size=None: np.zeros(size)):
            return srv.train([train_reply(p, {k: ups[p][k] for k in order[p]}) for p in range(len(perms))])
    got, want = run(perms), run([list(GLOBAL)] * len(perms))
    assert_sane(got)
    for k in GLOBAL:
        np.testing.assert_allclose(got[k], want[k], atol=1e-6)


# ---- DP 雜訊 ----

def dp_server(n, key, seen):
    srv = Server(range(n), weight_key=key,
                 wrap=lambda s: DifferentialPrivacyServerSideFixedClipping(s, 1.0, 1.0, n))
    real = dp_fixed_clipping.compute_stdv
    return srv, mock.patch.object(dp_fixed_clipping, "compute_stdv", side_effect=lambda s, c, m: seen.append(m) or real(s, c, m))


@given(ns=st.lists(st.integers(1, 40), min_size=3, max_size=6), rejected=st.sets(st.integers(0, 5)),
       key=st.sampled_from(["num-examples", "unit-weight"]))
def test_dp_noise_matches_the_weights_actually_used(ns, rejected, key):
    """[4a97b15／7ef846c／bb6fc21] client-level DP 的雜訊人數沒跟著被擋掉的回覆、加權欄位走：ε 低估，或被虛報筆數放大。"""
    seen = []
    srv, patch = dp_server(len(ns), key, seen)
    with patch:
        srv.train([train_reply(p, corrupt(update(1.0), "value", np.nan, "a") if p in rejected else None,
                               train_metrics(p, **{"num-examples": n})) for p, n in enumerate(ns)])
    if not srv.used:
        assert seen == []
        return
    w = [ns[p] if key == "num-examples" else 1 for p in srv.used]
    # 一台 VD 對加權平均的最大影響是 C×最大權重；雜訊人數就是它的倒數
    assert seen == [pytest.approx(sum(w) / max(w))]
    if key == "unit-weight":
        assert seen == [len(srv.used)]


@given(vals=st.lists(st.sampled_from([0.0, 1e-45, 1e-38, 1e-30, 1e-23, 1e-3, 1.0, -5.0]), min_size=2, max_size=5),
       adaptive=st.booleans())
def test_zero_length_update_never_divides_by_zero(vals, adaptive):
    """[b49199e] 送回原封不動的全域模型（或小到平方後變 0 的差值），DP 裁剪算 C／0 讓整輪中止。"""
    wrap = ((lambda s: AdaptiveClipping(s, noise_multiplier=1.0, num_sampled_clients=len(vals), initial_clipping_norm=0.1, clipped_count_stddev=1.0))
            if adaptive else (lambda s: DifferentialPrivacyServerSideFixedClipping(s, 1.0, 0.1, len(vals))))
    srv = Server(range(len(vals)), wrap=wrap)
    model = srv.train([train_reply(p, update(v)) for p, v in enumerate(vals)])
    if model is not None:
        assert_sane(model)
    assert {p for p, v in enumerate(vals) if abs(v) >= 1e-3} <= set(srv.used)


@given(big=st.integers(0, 6), small=st.integers(0, 6), c0=st.floats(0.05, 5))
def test_adaptive_clip_moves_toward_the_median(big, small, c0):
    """[b49199e] Flower 的自適應裁剪往反方向調，而且雜訊用「更新後」的 C（C 縮小時雜訊不足）。"""
    n = big + small
    assume(n >= 2)
    s = AdaptiveClipping(mock.Mock(), noise_multiplier=1.0, num_sampled_clients=n, initial_clipping_norm=c0, clipped_count_stddev=1.0)
    s._geometric_update(big / n)  # 被裁剪的比例
    after, noised = s.clipping_norm, []
    assert (after > c0) == (big / n > 0.5) and (after < c0) == (big / n < 0.5)
    parent = type(s).__mro__[1]
    with mock.patch.object(parent, "_add_noise_to_aggregated_arrays", lambda self, a: noised.append(self.clipping_norm)):
        s._add_noise_to_aggregated_arrays(None)
    assert noised == [c0] and s.clipping_norm == after  # 雜訊用這輪實際裁剪的 C，之後才換新的


# ---- 紀錄 ----

@given(tests=st.lists(st.tuples(st.integers(0, 5), st.floats(0, 100)), min_size=1, max_size=5))
def test_zero_test_samples_do_not_divide_by_zero(tests):
    """[e96d570] 只剩 0 筆測試資料的回覆時，本地 MAE 的加權平均除以零。"""
    out = results_log.aggregate_train([{**train_metrics(i), "num-test": n, "local-mae-kmh": v} for i, (n, v) in enumerate(tests)])
    used = [v for n, v in tests if n]
    assert ("local_mae_kmh" in out) == bool(used)
    if used:
        assert min(used) - 1e-9 <= out["local_mae_kmh"] <= max(used) + 1e-9


@given(replies=st.lists(st.tuples(st.sets(st.sampled_from(sorted(train_metrics(0)))),
                                  st.dictionaries(st.sampled_from(sorted(train_metrics(0))), weird_numbers, max_size=2)), max_size=4),
       kind=st.sampled_from(["train", "eval"]))
def test_logger_survives_missing_or_weird_fields(replies, kind):
    """[5f3a339] 紀錄程式遇到缺欄位（或 MSE 為負）的回覆就丟例外，整個伺服器跟著停。"""
    base = train_metrics if kind == "train" else eval_metrics
    srv = Server([0])
    rows = [{k: v for k, v in {**base(i + 1), **weird}.items() if k not in drop} for i, (drop, weird) in enumerate(replies)]
    with quiet():
        (srv.logger.on_train if kind == "train" else srv.logger.on_eval)([base(0), *rows])
    assert (1, 0) in srv.logger.clients  # 完整的那份一定有記到


@given(kinds=st.lists(st.sampled_from(["ok", "nan", "badkey", "huge", "extra", "round"]), min_size=4, max_size=7))
def test_audit_accepted_equals_what_was_averaged(kinds):
    """[1013052] 稽核紀錄在其他檢查之前就寫：HMAC 對、後來被擋掉的更新仍記成「採用」。"""
    def reply(p, kind):
        if kind == "nan":
            return train_reply(p, corrupt(update(1.0), "value", np.nan, "a"))
        if kind == "badkey":
            return train_reply(p, key=b"x" * 32)
        return train_reply(p, metrics=train_metrics(p, **{"huge": {"num-examples": 10**6}, "extra": {"more": 1},
                                                          "round": {"round": 9}}.get(kind, {})))
    srv = Server(range(len(kinds)))
    srv.train([reply(p, k) for p, k in enumerate(kinds)])
    assert sorted(a["pid"] for a in srv.audit if a["accepted"]) == sorted(srv.used)
    assert len(srv.audit) == len(kinds)


# ---- 簽章涵蓋範圍 ----

@given(name=st.sampled_from(sorted(train_metrics(0))), delta=st.floats(-1e6, 1e6).filter(lambda d: abs(d) > 1e-3),
       kind=st.sampled_from(["train", "eval"]))
def test_changing_any_metric_breaks_the_tag(name, delta, kind):
    """[7516985] 指標（含加權用的 num-examples）沒簽進 HMAC，中間人改它就能蓋過全部或讓紀錄失真。"""
    m = (train_reply if kind == "train" else eval_reply)(0)
    c, keys = m.content, {0: key_of(0), 1: key_of(0)}
    name = name if name in c["metrics"] else "mae-kmh"
    changed = {**dict(c["metrics"]), name: float(c["metrics"][name]) + delta}
    assume(float(changed["partition-id"]).is_integer())
    c["metrics"] = MetricRecord(changed)
    assert verify_reply(c, 1, keys) is False


metric_dicts = st.dictionaries(st.text(alphabet='ab"\\:,|{}=1.', max_size=8),
                               st.one_of(st.integers(-3, 3), st.floats(-3, 3), st.lists(st.integers(0, 2).map(float), max_size=2)), max_size=3)


@given(metric_dicts, metric_dicts)
def test_metric_serialisation_is_unambiguous(a, b):
    """[9d8c18c] 用自己拼的字串序列化指標：把兩個欄位併成一個名稱，序列化剛好一樣，簽章仍有效。"""
    def norm(d):
        return {k: [float(x) for x in v] if isinstance(v, list) else float(v) for k, v in d.items()}
    if canonical_metrics(a) == canonical_metrics(b):
        assert norm(a) == norm(b)
    if all(not isinstance(v, float) or v == v for v in a.values()):
        assert norm(json.loads(canonical_metrics(a))) == norm(a)


@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=12))
def test_each_node_counts_once_in_evaluation(sends):
    """[9d8c18c] 重送評估回覆（或同一節點用別的編號再送）能讓一台 VD 在平均裡算好幾次。"""
    srv = Server(range(4))
    srv.train([train_reply(p) for p in range(4)])  # 訓練時綁定：VD p 在節點 100+p
    srv.evaluate([eval_reply(pid, node=100 + node) for pid, node in sends])
    honest = {pid for pid, node in sends if pid == node}
    assert srv.logger.rounds.get(1, {}).get("n_eval_clients", 0) <= len({n for _, n in sends})
    # 節點冒用別人編號的一律不算；自己的只算一次
    assert srv.stats["n_eval_rejected"] == len(sends) - len(honest)


# ---- npy 標頭 ----

def npy_bytes(shape, dtype, payload: bytes, version=(1, 0), fortran=False) -> bytes:
    return npy_raw(repr({"descr": dtype, "fortran_order": fortran, "shape": tuple(shape)}).encode(), payload, version)


def npy_raw(head: bytes, payload: bytes = b"", version=(1, 0)) -> bytes:
    size = struct.pack("<H", len(head)) if version[0] == 1 else struct.pack("<I", len(head))
    return b"\x93NUMPY" + bytes(version) + size + head + payload


garbage_headers = st.builds(npy_raw, st.one_of(
    st.binary(max_size=60), st.text(alphabet="{}[]()'\",:1-~\x00 descrshap", max_size=40).map(lambda t: t.encode()),
    st.sampled_from([b"\x00", b"[" * 5000, b"-" * 9000 + b"1", b"{[]:1}", b"{1:2,'descr':1}"])))

lying_headers = st.builds(
    npy_bytes,
    shape=st.one_of(st.lists(st.sampled_from([0, 1, 2, 3, -1, -2, 2**20, 2**32, 2**40, 2**63]), max_size=4),
                    st.just([-1, -2])),
    dtype=st.sampled_from(["<f4", "<f8", "<u4", "|b1", "|S4", "<U2", "|O", "<c8", "<M8[s]"]),
    payload=st.one_of(st.binary(max_size=48), st.just(b"\0" * 8)), version=st.sampled_from([(1, 0), (2, 0), (3, 0), (1, 1), (9, 9)]), fortran=st.booleans())


@settings(max_examples=200)
@given(data=st.one_of(lying_headers, garbage_headers, st.binary(max_size=80)))
@example(data=npy_bytes((2**40,), "<f4", b"\0" * 64))  # 當初的攻擊：標頭要 4 TB
@example(data=npy_bytes((-1, -2), "<f4", b"\0" * 8))
@example(data=npy_bytes((2**32, 2**32), "<f4", b""))
def test_npy_header_is_trusted_only_when_the_bytes_are_really_there(data):
    """[1801ba3／9b1dd37／95987e2] 一百多 bytes 的 npy 標頭謊報形狀，np.load 先配置 4 TB；還有負維度、乘積溢位、字串型別。"""
    got = npy_header(data)
    if got is None:
        return
    shape, dtype = got
    assert all(d >= 0 for d in shape) and dtype.kind in "fiub"
    assert dtype.itemsize * math.prod(shape) <= len(data)  # 會配置的記憶體不超過實際收到的
    try:
        loaded = np.load(io.BytesIO(data), allow_pickle=False)
    except ValueError:  # 例如形狀 (0, 2^63)：不會配置記憶體，呼叫端也把 ValueError 當成拒絕
        return
    assert loaded.shape == shape and loaded.dtype == dtype


@given(shape=st.lists(st.integers(0, 4), max_size=3), dtype=st.sampled_from(["<f4", "<f8", "<u4", "<i2", "|b1"]))
def test_honest_arrays_always_pass_the_header_check(shape, dtype):
    """[1801ba3] 反面：誠實 VD 送的任何形狀都不能被標頭檢查誤擋。"""
    a = np.zeros(shape, dtype)
    assert npy_header(Array(a).data) == (tuple(shape), a.dtype)


@given(data=st.one_of(lying_headers, garbage_headers), k=st.sampled_from(["a", "b"]), pos=position)
def test_lying_header_in_an_upload_only_rejects_that_upload(data, k, pos):
    """[1801ba3] 上傳與評估回覆的謊報標頭：在算 HMAC 之前就要擋，不能弄當整輪。"""
    rec = array_record(update(1.0))
    rec[k] = Array(dtype="float32", shape=GLOBAL[k].shape, stype=rec["a"].stype, data=data)
    c = RecordDict({"arrays": rec, "metrics": MetricRecord(train_metrics(BAD)), AUTH: ConfigRecord({"tag": "00"})})
    srv = Server(range(4))
    honest_only(srv, srv.train(with_bad(to_reply(c, 103), pos)))
    c2 = RecordDict({"arrays": rec, "metrics": MetricRecord(train_metrics(0)), AUTH: ConfigRecord({"tag": "00"})})
    assert verify_reply(c2, 1, {0: key_of(0)}) is False


# ---- 執行編號、串通偵測、安全聚合指標 ----

@given(run_a=st.integers(0, 2**63), run_b=st.integers(0, 2**63), rnd=st.integers(1, 100))
def test_update_from_another_run_is_refused(run_a, run_b, rnd):
    """[454f54c] 金鑰跨執行沿用、簽章沒綁執行編號：上一次執行同一輪的更新可以重送進這次。"""
    m = train_reply(0, metrics=train_metrics(0, rnd), rnd=rnd, run=run_a)
    assert verify_reply(m.content, rnd, {0: key_of(0)}, run_b) is (run_a == run_b)


@given(how=st.sampled_from(["value", "shape", "missing", "extra"]), value=st.sampled_from([np.nan, np.inf]), pos=position,
       vals=st.lists(st.floats(-2, 2, width=32), min_size=3, max_size=3))
def test_collusion_filter_ignores_malformed_updates(how, value, pos, vals):
    """[abfefed] 串通偵測遇到形狀不符的更新就當掉；含 NaN 的會汙染累積分數，之後誰都抓不到。"""
    f = CollusionFilter()
    srv = Server(range(4), collusion_filter=f)
    rs = [train_reply(p, update(v)) for p, v in zip(HONEST, vals)]
    rs.insert(pos, train_reply(BAD, corrupt(update(1.0), how, value, "a")))
    assert_sane(srv.train(rs))
    assert BAD not in f.total and all(math.isfinite(v) for v in f.total.values())


@given(name=st.sampled_from(_SECAGG_INT_METRICS), value=weird_numbers)
def test_accepted_secagg_metrics_are_safe_to_sum(name, value):
    """[60ebd1e／3427b50] 安全聚合指標的 NaN、列表、31.5、1e308：int(float()) 或加總溢位讓整輪當掉。"""
    c = RecordDict({"metrics": MetricRecord({**train_metrics(0), name: value})})
    if _secagg_metrics_ok(c):
        total = sum(int(float(value)) for _ in range(1000))
        assert int(float(value)) == value and abs(total) <= 1000 * 2**53


@given(bits=st.sampled_from([16, 32]), data=st.data())
def test_every_frac_bits_the_server_allows_is_accepted(bits, data):
    """[f30322d] 16 位元環要用負的小數位數，指標檢查卻只收非負：誠實 VD 每輪全部被拒。"""
    frac = data.draw(st.integers(-8, bits - 2))
    c = RecordDict({"metrics": MetricRecord({"secagg-bits": bits, "secagg-frac-bits": frac, "secagg-clipped": 0})})
    assert _secagg_metrics_ok(c)
