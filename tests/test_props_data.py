"""過去修過的 bug 的屬性測試（五）：資料前處理、VD 端訓練、int8、統計與輸出。方括號是當初修正的 commit。"""
import unittest
import copy
import csv
import datetime as dt
import gzip
import io
import json
import math
import sys
import tempfile
import tokenize
import tomllib
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, RecordDict
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import assume, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import client_app  # noqa: E402
import tests.props  # noqa: E402,F401  （載入 Hypothesis 設定）
import data as D  # noqa: E402
import download_vd  # noqa: E402
import edge_int8  # noqa: E402
import edge_numpy as en  # noqa: E402
import nationwide_eval as nw  # noqa: E402
import paired_main32 as pm  # noqa: E402
import plot_results  # noqa: E402
import results_log  # noqa: E402
import vd_preprocess as vp  # noqa: E402
from edge_int8_c import to_c  # noqa: E402
from measure_vd_latency import latency  # noqa: E402
from secure_record import RecordError, session_pair  # noqa: E402
from task import TrafficModel, make_loader  # noqa: E402
from vd_parse import parse_vdlive_xml  # noqa: E402

T0 = pd.Timestamp("2024-03-04")
seeds = st.integers(0, 2**32 - 1)


# ---- 時間軸與聚合 ----

@given(n=st.integers(30, 200), drop=st.sets(st.integers(1, 198), max_size=60), lookback=st.integers(1, 12))
def test_windows_never_jump_over_missing_time(n, drop, lookback):
    """[a7bdf54] 資料集刪掉幾天後，列號 ≠ 時間：視窗把 2/7 的車速和 2/15 的接在一起。"""
    # 車速＝那個時間點的編號，所以一個視窗合法 ⇔ 它的值是連續整數
    df = pd.DataFrame({"time": pd.date_range(T0, periods=n, freq="5min"), "speed": np.arange(n, dtype=float)})
    with tempfile.TemporaryDirectory() as d:
        df.drop(index=[i for i in drop if i < n - 1]).to_csv(Path(d) / "v.csv", index=False)
        got = D.read_vd_csv(Path(d) / "v.csv")
    X, y = D.make_windows(got["speed"].to_numpy(), lookback)
    full = np.concatenate([X, y[:, None]], axis=1)
    assert (np.diff(full, axis=1) == 1).all()
    kept = set(range(n)) - {i for i in drop if i < n - 1}
    assert len(y) == sum(all(t - k in kept for k in range(lookback + 1)) for t in range(lookback, n))


minute_values = st.lists(st.one_of(st.none(), st.floats(1, 150)), min_size=12, max_size=40)


@settings(max_examples=25)
@given(speeds=minute_values, vols=st.lists(st.integers(0, 50), min_size=40, max_size=40), cuts=st.sets(st.integers(1, 39), max_size=4))
def test_splitting_input_files_never_changes_the_aggregate(speeds, vols, cuts):
    """[9fc0555] 逐檔聚合：同一個 5 分鐘桶的分鐘分在兩個檔時，要和一次讀完的結果一樣。"""
    df = pd.DataFrame({"vdid": "V", "time": [f"{T0 + pd.Timedelta(minutes=i):%Y-%m-%dT%H:%M:%S}+08:00" for i in range(len(speeds))],
                       "speed": speeds, "volume": vols[:len(speeds)], "occupancy": 5.0}).astype({"speed": float})
    with tempfile.TemporaryDirectory() as d:
        edges = [0, *sorted(c for c in cuts if c < len(df)), len(df)]
        files = [Path(d) / f"{i}.csv" for i in range(len(edges) - 1)]
        for f, a, b in zip(files, edges, edges[1:]):
            df[a:b].to_csv(f, index=False)
        with mock.patch("builtins.print"):
            got = vp.aggregate_files(files, "V")["V"]
    pd.testing.assert_frame_equal(got, vp.aggregate_5min(df), check_freq=False)
    for t, row in got.iterrows():  # 和逐桶直接算的定義對照
        i = int((t - T0) / pd.Timedelta(minutes=1))
        ok = [(s, v) for s, v in zip(speeds[i:i + 5], vols[i:i + 5]) if s is not None]
        want = (np.nan if len(ok) < 3 else sum(s * v for s, v in ok) / sum(v for _, v in ok) if any(v for _, v in ok)
                else sum(s for s, _ in ok) / len(ok))
        np.testing.assert_allclose(row["speed"], want, rtol=1e-9)


@given(xs=st.lists(st.one_of(st.none(), st.floats(1, 150)), min_size=1, max_size=40), max_gap=st.integers(0, 5))
def test_only_short_inner_gaps_are_filled(xs, max_gap):
    """[a7bdf54／9fc0555] 長缺口、頭尾缺口一律保留缺值，不能補出不存在的資料；原有的值不動。"""
    out = vp.fill_short_gaps(pd.Series(xs, dtype=float), max_gap)
    i = 0
    while i < len(xs):
        if xs[i] is not None:
            assert out[i] == xs[i]
            i += 1
            continue
        j = i
        while j < len(xs) and xs[j] is None:
            j += 1
        inner = i > 0 and j < len(xs)
        assert out[i:j].notna().all() if inner and j - i <= max_gap else out[i:j].isna().all()
        if inner and j - i <= max_gap:
            assert out[i:j].between(min(xs[i - 1], xs[j]) - 1e-9, max(xs[i - 1], xs[j]) + 1e-9).all()
        i = j


@settings(max_examples=25)
@given(seed=seeds, holes=st.lists(st.one_of(st.tuples(st.integers(0, 1400), st.integers(1, 1500)), st.tuples(st.just(0), st.integers(850, 1200))), max_size=3))
def test_vd_without_training_data_is_skipped_not_crashed_on(seed, holes):
    """[9318c69] 某台 VD 訓練段全缺：測試視窗數對不上，整個全線評估當掉。"""
    n = 1440
    v = 90 + np.random.default_rng(seed).normal(0, 5, n)
    for a, k in holes:
        v[a:a + k] = np.nan
    df = pd.DataFrame({"time": pd.date_range(T0, periods=n, freq="5min"), "speed": v})
    for fold in (nw.parse_fold("main"), ("x", "2024-03-07", "2024-03-08")):
        d = nw.split_with_times(df, fold, 12, "tod")
        assert len(d["t_test"]) == len(d["y_test"]) == len(d["X_test"])
        if len(d["y_test"]):
            raw = df.set_index("time")["speed"].reindex(pd.DatetimeIndex(d["t_test"])).to_numpy()
            np.testing.assert_allclose(raw, d["y_test"] * d["std"] + d["mean"], rtol=1e-3)


# ---- 下載與解析 ----

@given(size=st.integers(0, 5000), limit=st.integers(1, 5000), zipped=st.booleans())
def test_decompression_stops_at_the_limit(size, limit, zipped):
    """[95987e2] 幾 KB 的 gzip 解壓成幾 GB：解壓後超過上限就不收，也不能先整個解開。"""
    xml = b"<VDLiveList>" + b" " * size + b"</VDLiveList>"
    if zipped and len(xml) > limit:
        with pytest.raises(ValueError, match="解壓後超過"):
            parse_vdlive_xml(gzip.compress(xml), max_bytes=limit)
    else:
        assert parse_vdlive_xml(gzip.compress(xml) if zipped else xml, max_bytes=limit) == []


class FakeResponse(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}


@given(size=st.integers(0, 400), limit=st.integers(1, 400))
def test_download_size_is_capped(size, limit):
    """[2ef3f74] 伺服器出錯或被冒充時回一個無限長的回應，記憶體被吃光。"""
    body = FakeResponse(b"x" * size)
    with mock.patch.object(download_vd.urllib.request, "urlopen", lambda *a, **k: body):
        if size > limit:
            with pytest.raises(ValueError):
                download_vd.http_fetch("https://x", max_bytes=limit)
            assert body.closed
        else:
            assert download_vd.http_fetch("https://x", max_bytes=limit) == b"x" * size


@given(age=st.integers(0, 7200), offset=st.integers(-12, 14), zoned=st.booleans(), junk=st.sampled_from(["", "abc", "2024-13-01T00:00:00", None]))
def test_latency_handles_times_with_or_without_zone(age, offset, zoned, junk):
    """[2ef3f74] 時間沒標時區時和 UTC 相減丟 TypeError，整筆量測被吞掉。"""
    now = dt.datetime(2026, 11, 20, 14, 32, 15, tzinfo=dt.timezone.utc)
    t = (now - dt.timedelta(seconds=age)).astimezone(dt.timezone(dt.timedelta(hours=offset if zoned else 8)))
    s = t.isoformat() if zoned else t.replace(tzinfo=None).isoformat()
    vds = "".join(f"<VDLive><VDID>A</VDID><DataCollectTime>{x or ''}</DataCollectTime></VDLive>" for x in (s, junk))
    r = latency(f"<VDLiveList><UpdateTime>{s}</UpdateTime><VDLives>{vds}</VDLives></VDLiveList>".encode(), now)
    assert (r["update_lag_s"], r["collect_lag_s"]) == (age, [age])


# ---- DP 取樣與訓練 ----

@settings(max_examples=25)
@given(n=st.integers(2, 400), batch=st.integers(1, 130))
def test_sample_rate_and_steps_match_opacus(n, batch):
    """[a639e20／30af4c8] 取樣率或步數和實際訓練不一致，算出來的 ε 就是錯的。"""
    from opacus.data_loader import DPDataLoader
    loader = DPDataLoader.from_data_loader(make_loader(np.zeros((n, 2), np.float32), np.zeros(n, np.float32), batch, True))
    q, steps, expected = en.sampling(n, batch)
    assert (q, steps) == (loader.sample_rate, len(loader)) and expected == int(n * loader.sample_rate)
    X = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    p = nw.init_params(3, 4, np.random.default_rng(1))
    with mock.patch.object(en, "dp_step", side_effect=lambda p, *a: p) as step:
        _, q2, done = en.dp_train(p, X, X[:, 0], 2, batch, 0.1, 1.0, 1.0, np.random.default_rng(0))
    assert (q2, done, step.call_count) == (q, 2 * steps, 2 * steps)  # 空批次也要算一步


@settings(max_examples=8)
@given(sigma=st.floats(0.7, 3), n=st.integers(65, 300), batch=st.integers(8, 64), rounds=st.integers(1, 3))
def test_reported_epsilon_uses_the_true_sampling_rate(sigma, n, batch, rounds):
    """[a639e20] ε 用 batch/n 或 1/步數近似會低估；每輪 accountant 歸零則漏算之前的輪次。"""
    from privacy import compute_epsilon
    X = np.zeros((n, 14), np.float32)
    cfg = {"residual": True, "loss": "mse", "epochs": 1, "batch_size": batch, "lr": 0.0, "sigma": sigma, "clip": 1.0, "seed": 0, "delta": 1e-5}
    hists = []
    for fn in ("numpy", "torch"):
        hist, model = None, TrafficModel(12, 4, True, 2)
        for r in range(rounds):
            if fn == "numpy":
                _, _, hist, eps, steps, q = client_app._numpy_dp_train(model, X, X[:, 0], cfg, hist, 0, r)
            else:
                m = copy.deepcopy(model)
                _, _, hist, eps, steps, q = client_app._dp_train(m, torch.optim.SGD(m.parameters(), lr=0.0), make_loader(X, X[:, 0], batch, True),
                                                                 cfg, hist, 1)
        assert q == 1 / math.ceil(n / batch)
        assert eps == pytest.approx(compute_epsilon([(sigma, q, steps * rounds)], 1e-5))
        hists.append(hist)
    assert hists[0] == hists[1]


@given(seed=seeds, n=st.integers(0, 12), clip=st.floats(1e-3, 10), scale=st.floats(0.1, 30))
def test_gradient_sum_equals_individually_clipped_gradients(seed, n, clip, scale):
    """[30af4c8] 省記憶體的寫法若和「逐筆裁剪再加總」不同，敏感度就不是 C，DP 保證不成立。"""
    rng = np.random.default_rng(seed)
    p = {k: v.astype(np.float64) for k, v in nw.init_params(4, 5, rng).items()}
    X, y = rng.normal(0, scale, (n, 4)), rng.normal(0, scale, n)
    gs = en.per_sample_grads(p, X, y)
    norms = np.sqrt(sum((g ** 2).sum(tuple(range(1, g.ndim))) for g in gs.values()))
    f = np.minimum(1, clip / (norms + 1e-6))
    got = en.grad_sum(p, X, y, clip=clip)
    for k, g in gs.items():
        np.testing.assert_allclose(got[k], np.tensordot(f, g, axes=1), atol=1e-8 * max(1, clip))
    assert np.sqrt(sum((g ** 2).sum() for g in got.values())) <= n * clip * (1 + 1e-9)


# ---- VD 端程式 ----

RUN_CFG = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"]["config"]
GLOBAL = TrafficModel(12, 4, True, 2).state_dict()


def client_data(seed, scale):
    rng = np.random.default_rng(seed)
    x = lambda n: rng.normal(0, scale, (n, 14)).astype(np.float32)  # noqa: E731
    return {"X_train": x(40), "y_train": x(40)[:, 0], "X_test": x(9), "y_test": x(9)[:, 0], "mean": 80.0, "std": 10.0}


def call_client(fn, d, rnd=1, **over):
    cfg = {**RUN_CFG, "hidden-size": 4, "batch-size": 16, "verify-updates": False, "sign-models": False, "num-server-rounds": 1, **over}
    ctx = Context(run_id=1, node_id=1, node_config={"partition-id": 0, "num-partitions": 8}, state=RecordDict(), run_config=cfg)
    msg = Message(content=RecordDict({"arrays": ArrayRecord(copy.deepcopy(GLOBAL)), "config": ConfigRecord({"server-round": rnd})}),
                  dst_node_id=1, message_type="train")
    with mock.patch.object(client_app, "load_client_arrays", lambda *a, **k: d):
        return fn(msg, ctx).content


@settings(max_examples=25)
@given(seed=seeds, scale=st.sampled_from([1.0, 30.0, 1e6, 1e15]), use_dp=st.booleans(), lr=st.sampled_from([0.01, 1.0, 1e6]))
def test_diverged_training_never_uploads_nonfinite_weights(seed, scale, use_dp, lr):
    """[0da4caf／b7c8948] 一台 VD 訓練發散，NaN 汙染整個聯邦；只有發散時才送 diverged 欄位又讓 Flower 無法彙整。"""
    out = call_client(client_app.train_fn, client_data(seed, scale), **{"use-dp": use_dp, "learning-rate": lr, "edge-runtime": "numpy"})
    new = {k: v.numpy() for k, v in out["arrays"].items()}
    assert all(np.isfinite(v).all() for v in new.values())
    calm = call_client(client_app.train_fn, client_data(0, 1.0), **{"use-dp": use_dp, "learning-rate": 0.01, "edge-runtime": "numpy"})
    assert set(out["metrics"]) == set(calm["metrics"])  # 欄位和沒發散時完全一樣
    assert out["metrics"]["diverged"] in (0, 1) and calm["metrics"]["diverged"] == 0
    if out["metrics"]["diverged"]:
        assert all(np.array_equal(new[k], GLOBAL[k].numpy()) for k in new)


@settings(max_examples=25)
@given(seed=seeds, scale=st.sampled_from([1.0, 30.0, 1e6]), lr=st.sampled_from([0.01, 1.0, 1e6]))
def test_diverged_finetuning_falls_back_to_the_global_model(seed, scale, lr):
    """[a92afdc] 個人化微調發散時回報 NaN 誤差；應保留全域模型。"""
    d = client_data(seed, scale)
    m = call_client(client_app.evaluate_fn, d, **{"use-dp": False, "finetune-lr": lr, "finetune-epochs": 3})["metrics"]
    assert m["ft-diverged"] in (0, 1) and not math.isnan(m["ft-mae-kmh"])
    if m["ft-diverged"]:
        assert m["ft-mae-kmh"] == pytest.approx(m["mae-kmh"])


CHECK_CFG = {"lookback": 12, "hidden": 4, "residual": True, "calendar": "tod", "lag_day": False, "sign_models": True, "key_dir": "unused"}


def npy(shape, descr="<f4", data=b"") -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": descr, "fortran_order": False, "shape": shape})
    return buf.getvalue() + data


@given(name=st.sampled_from(sorted(GLOBAL)), shape=st.lists(st.integers(0, 2**40), max_size=3).map(tuple), descr=st.sampled_from(["<f4", "<f8", "|O", "<u4", ">f4"]),
       raw=st.one_of(st.none(), st.binary(max_size=80)), lie=st.booleans(), extra=st.booleans(), missing=st.booleans())
def test_vd_rejects_wrong_model_layout_before_reading_data(name, shape, descr, raw, lie, extra, missing):
    """[4d724e8／00523f7／8674db2] 標頭謊報 4 TB 形狀讓 VD 記憶體爆掉；多塞的陣列要先雜湊完才發現簽章不對。"""
    good = {k: Array(v.numpy()) for k, v in GLOBAL.items()}
    rec = ArrayRecord(good)
    data = npy(shape, descr) if raw is None else raw
    real = tuple(GLOBAL[name].shape)
    rec[name] = Array(dtype="float32" if lie else np.dtype(descr).name, shape=real if lie else shape, stype="numpy.ndarray", data=data)
    if extra:
        rec["junk"] = good[name]
    if missing:
        del rec[name]
    assume(extra or missing or raw is not None or (shape, descr) != (real, "<f4"))
    msg = Message(content=RecordDict({"arrays": rec, "config": ConfigRecord({"server-round": 1}), "auth": ConfigRecord({"sig": "00"})}),
                  dst_node_id=1, message_type="train")
    with mock.patch.object(client_app, "arrays_of") as read, mock.patch.object(client_app, "verify_model") as verify, \
            mock.patch.object(client_app, "load_server_public_key"), pytest.raises(RuntimeError):
        client_app._check_global_signature(CHECK_CFG, msg, 1, 1)
    assert not read.called and not verify.called


# ---- int8 ----

@given(scale=st.one_of(st.floats(1e-9, 1e4), st.integers(-25, 10).flatmap(lambda e: st.sampled_from([2.0**e, 2.0**e * (1 - 2**-40), 2.0**e * (1 + 2**-40)]))),
       acc=st.integers(-2**24, 2**24))
def test_int8_multiplier_always_fits_int32(scale, acc):
    """[3857025] 比例接近 2 的次方時進位到 2^31，超出 int32，C 版默默變成負數。"""
    m, s = edge_int8.multiplier(scale)
    assert 2**30 <= m < 2**31
    if s >= 1:
        assert abs(int(edge_int8.requant(acc, m, s)) - acc * scale) <= 0.5 + abs(acc * scale) * 2**-29


@settings(max_examples=25)
@given(seed=seeds, layer=st.integers(0, 2), weights=st.sampled_from([0.0, 1e-9, 1.0, 1e6]), calib=st.sampled_from([0.0, 1e-9, 1.0, 1e6]))
def test_c_export_is_safe_or_refused(seed, layer, weights, calib):
    """[fa408e5／3857025] 權重或校正資料全 0（或極端值）時位移超出範圍：C 的未定義行為，或被型別默默截斷。"""
    rng = np.random.default_rng(seed)
    p = nw.init_params(4, 5, rng)
    p[f"net.{2 * layer}.weight"] = p[f"net.{2 * layer}.weight"] * np.float32(weights)
    try:
        with np.errstate(all="ignore"):
            q = edge_int8.quantize(p, rng.normal(0, 1, (30, 4)) * calib)
            src = to_c(q)
    except (ValueError, OverflowError):  # 明確拒絕
        return
    assert "nan" not in src and "inf" not in src
    for L in q["layers"]:
        assert ((L["s"] >= 1) & (L["s"] <= 62)).all() and ((L["m"] > 0) & (L["m"] < 2**31)).all()
        for x in (L["w"], L["b"], L["m"], L["s"]):
            assert ", ".join(str(int(v)) for v in x.ravel()) in src


# ---- 統計與輸出 ----

pvals = st.lists(st.one_of(st.floats(0, 1), st.floats(0.001, 0.06), st.just(float("nan"))), max_size=30)


@given(pvals)
def test_holm_correction_only_makes_results_less_significant(ps):
    """[b6edcee] 一次做三十幾個檢定只看未校正的 p，會有偽陽性；NaN 不算檢定數。"""
    adj = pm.holm(ps)
    real = [(p, a) for p, a in zip(ps, adj) if not math.isnan(p)]
    assert [math.isnan(a) for a in adj] == [math.isnan(p) for p in ps]
    assert all(p <= a <= 1 for p, a in real)
    for r, (p, a) in enumerate(sorted(real)):
        assert a == pytest.approx(max(min(1, (len(real) - i) * q) for i, (q, _) in enumerate(sorted(real)[:r + 1])))
    for p, a in zip(ps, adj):
        assert (pm.verdict(p, a) == "是") == (not math.isnan(p) and a < 0.05)


@given(st.dictionaries(st.integers(1, 12), st.tuples(st.floats(1, 9), st.floats(1, 9)), min_size=2))
def test_paired_difference_matches_by_seed_not_by_order(runs):
    """[b6edcee] 主表要用同 seed 配對的 t 檢定：方向、配對、信賴區間都要對。"""
    from scipy import stats
    a, b = {f"s{k}": v[0] for k, v in runs.items()}, {f"s{k}": v[1] for k, v in reversed(runs.items())}
    d, s = pm.paired({**a, "only-a": 1.0}, {**b, "only-b": 1.0})
    assert sorted(d) == pytest.approx(sorted(a[k] - b[k] for k in a))
    assert s["n"] == len(runs) and s["mean_diff"] == pytest.approx(np.mean(d)) and s["ci_low"] <= s["mean_diff"] <= s["ci_high"]
    if np.std(d) > 1e-6:
        assert s["p_t"] == pytest.approx(stats.ttest_1samp(d, 0).pvalue, rel=1e-6)
        assert (s["p_t"] < 0.05) == (s["ci_low"] > 0 or s["ci_high"] < 0) or abs(s["p_t"] - 0.05) < 1e-6


cells = st.one_of(st.just(""), st.just("nan"), st.just("inf"), st.floats(0.5, 9).map(repr))


@settings(max_examples=8)
@given(st.lists(st.tuples(st.booleans(), st.lists(st.tuples(cells, cells), min_size=1, max_size=3)), min_size=1, max_size=4))
def test_plotting_survives_diverged_or_empty_runs(runs):
    """[1cf1895／a639e20／0da4caf] 一個 seed 發散（inf／nan）：標準差當掉，或整組平均變 inf。"""
    with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"), mock.patch.object(plot_results.plt.Figure, "savefig"):
        for i, (dp, rows) in enumerate(runs):
            r = Path(d) / f"r_seed{i}"
            r.mkdir()
            (r / "config.json").write_text(json.dumps({"run_config": {"use-dp": dp, "noise-multiplier": 1.1}}))
            (r / "metrics.csv").write_text("round,mae_kmh,rmse_kmh,epsilon_max\n" + "".join(f"{j},{m},{m},{e}\n" for j, (m, e) in enumerate(rows, 1)))
        assert plot_results.main([d]) == 0
        with (Path(d) / "summary_by_config.csv").open(encoding="utf-8") as f:
            got = {r["use_dp"]: r for r in csv.DictReader(f)}
    for dp in {r[0] for r in runs}:
        finite = [float(rows[-1][0]) for x, rows in runs if x == dp and rows[-1][0] not in ("", "nan", "inf")]
        assert got[str(dp)]["final_mae_mean"] == "" if not finite else float(got[str(dp)]["final_mae_mean"]) == pytest.approx(np.mean(finite))


@given(fails=st.integers(0, 25), old=st.booleans())
def test_csv_write_retries_and_never_leaves_a_half_file(fails, old):
    """[b2cef03] Windows 上目的檔被防毒短暫鎖住，整個實驗中斷；放棄時也不能弄壞原本的檔。"""
    real, calls = Path.replace, []

    def flaky(self, target):
        calls.append(1)
        if len(calls) <= fails:
            raise PermissionError("locked")
        return real(self, target)
    with tempfile.TemporaryDirectory() as d, mock.patch.object(Path, "replace", flaky), mock.patch.object(results_log.time, "sleep"):
        p = Path(d) / "m.csv"
        if old:
            p.write_text("old")
        if fails < 20:
            results_log._write_csv(p, ["a"], [{"a": 1}])
            assert p.read_text(encoding="utf-8").split() == ["a", "1"]
        else:
            with pytest.raises(PermissionError):
                results_log._write_csv(p, ["a"], [{"a": 1}])
            assert p.read_text() == "old" if old else not p.exists()
    assert len(calls) == min(fails + 1, 20)


@settings(max_examples=25)
@given(agg=st.sampled_from(["fedavg", "median", "trimmed", "krum", "multikrum", "bulyan"]), sigma=st.sampled_from([0.0, 1.0, 5.0]), frac=st.sampled_from([0.5, 1.0]))
def test_client_level_epsilon_is_claimed_only_for_plain_averaging(agg, sigma, frac):
    """[b49199e] 中位數、Krum 的敏感度不是 C/n：雜訊不夠，卻仍宣稱 client-level ε。"""
    import server_app
    cfg = {**RUN_CFG, "aggregator": agg, "client-dp-noise": sigma, "client-fraction": frac, "num-clients": 16}

    class Stop(Exception):
        pass
    seen = {}

    def logger(run_dir, cfg, extra, **k):
        seen.update(extra)
        raise Stop
    with mock.patch.object(server_app, "RunLogger", logger), mock.patch.object(server_app, "_manifest", lambda d: {}), mock.patch("builtins.print"), \
            pytest.raises(Stop):
        server_app.main(None, mock.Mock(run_config=cfg))
    c = seen["client_level_dp"]
    assert (c is None) == (sigma == 0)
    if c:
        assert (c["epsilon"] is not None) == (agg == "fedavg")


# ---- 安全記錄層 ----

@given(sizes=st.lists(st.integers(0, 300), min_size=1, max_size=8), mtu=st.integers(27, 120), window=st.integers(1, 64),
       keep=st.integers(1, 4), data=st.data())
def test_records_are_delivered_at_most_once_and_intact(sizes, mtu, window, keep, data):
    """[e546f2f] 重送、亂序、竄改、掉包任意混合：每則訊息最多交付一次、內容正確，之後的訊息不受影響。"""
    tx, rx = session_pair(b"m" * 32, b"c" * 16, b"s" * 16, window=window, max_pending=keep, strict=False)
    msgs = [bytes([i + 1]) * n for i, n in enumerate(sizes)]
    wire = [r for m in msgs for r in tx.seal(m, mtu)]
    assert all(len(r) <= mtu for r in wire)
    order = data.draw(st.lists(st.integers(0, len(wire) - 1), max_size=2 * len(wire)))
    got = []
    for i in order:
        r = bytearray(wire[i])
        if data.draw(st.booleans()):
            r[data.draw(st.integers(0, len(r) - 1))] ^= 1 << data.draw(st.integers(0, 7))
            with pytest.raises(RecordError):
                rx.open(bytes(r))
            continue
        try:
            m = rx.open(bytes(r))
        except RecordError as e:
            assert e.level == "warning"
            continue
        if m is not None:
            got.append(m)
    assert all(m in msgs for m in got)
    assert all(got.count(m) <= msgs.count(m) for m in got)
    assert rx.pending() <= keep
    fresh = [x for x in (rx.open(r) for r in tx.seal(b"after", 28)) if x is not None]  # 切成兩段，要排得進等待區
    assert fresh == [b"after"]


# ---- 原始碼層級的規則（逐檔檢查，不是隨機） ----

def nested_quote_lines(src: str) -> list[int]:
    """f-string 的 {} 裡用了和外層一樣的引號，或 {} 裡有反斜線：Python 3.12 以前是語法錯誤。"""
    bad, stack = [], []
    names = {getattr(tokenize, n, None): n for n in ("FSTRING_START", "FSTRING_END")}
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        kind = names.get(t.type)
        if stack and kind != "FSTRING_END" and (kind or t.type == tokenize.STRING):
            q = t.string.lstrip("rRbBfFuU")
            outer = stack[-1]
            if q.startswith(outer) or (len(outer) == 1 and q[0] == outer) or (t.type == tokenize.STRING and "\\" in t.string):
                bad.append(t.start[0])
        if kind == "FSTRING_START":
            stack.append(t.string.lstrip("rRbBfFuU"))
        elif kind == "FSTRING_END":
            stack.pop()
    return bad


@pytest.mark.skipif(sys.version_info < (3, 12), reason="3.12 以前語法錯誤會直接讓 import 失敗")
def test_nested_quote_detector_finds_the_original_bug():
    assert nested_quote_lines('x = f"{d["a"]}"\n') == [1]
    assert nested_quote_lines("x = f\"{d['a']}\" + f'{1}'\n") == []


@pytest.mark.parametrize("path", sorted(p for d in (".", "scripts", "tests", "web-vercel", "web-vercel/api", "web-vercel/api/_lib", "taiwan-cloud-run")
                                       for p in (ROOT / d).glob("*.py")), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_script_parses_on_python_311(path):
    """[a896335] f-string 巢狀同引號只有 3.12 以上能跑；桌機是 3.11，一執行就語法錯誤。"""
    src = path.read_text(encoding="utf-8")
    compile(src, str(path), "exec")
    if sys.version_info >= (3, 12):
        assert nested_quote_lines(src) == []


def test_every_import_of_a_packaged_module_is_packaged_too():
    """[5601838] py-modules 漏列模組：原始碼資料夾跑得動，安裝後 import 就失敗。沿著 import 關係一路檢查。"""
    import ast
    packaged = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["py-modules"])
    local = {p.stem for p in ROOT.glob("*.py")}
    for name in packaged:
        for node in ast.walk(ast.parse((ROOT / f"{name}.py").read_text(encoding="utf-8"))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert {m.split(".")[0] for m in mods} & local <= packaged, name
