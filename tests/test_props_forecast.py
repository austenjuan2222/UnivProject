"""過去修過的 bug 的屬性測試（六）：即時預測（桌機版與雲端版）和網頁。方括號是當初修正的 commit。"""
import unittest
import copy
import datetime as dt
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import example, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import data as D  # noqa: E402
import forecast_live as fl  # noqa: E402
import forecast_web as fw  # noqa: E402
import tests.props  # noqa: E402,F401  （載入 Hypothesis 設定）
from tests.test_forecast_live import naive_model  # noqa: E402
from tests.test_tdx_cloud import FakeRedis, collect, forecast, tdx  # noqa: E402

import collector  # noqa: E402  （test_tdx_cloud 已把 web-vercel/api/_lib 加進 sys.path）
import forecast_core as fc  # noqa: E402

NOW = dt.datetime(2026, 12, 4, 18, 20)
CFG = {"lookback": 12, "calendar": "tod"}
STATS = {"A": (85.0, 10.0), "B": (85.0, 10.0)}


def row(vd, minute, speed):
    """minute：相對 NOW 的分鐘。"""
    return {"vdid": vd, "time": f"{NOW + dt.timedelta(minutes=minute):%Y-%m-%dT%H:%M}:00+08:00", "speed": speed, "volume": 1, "occupancy": 5, "status": 0}


def desktop(rows, now=NOW, cfg=CFG, wall=NOW):
    """桌機版：抓資料換成假的，但照它要求的時間範圍給。"""
    def fetch(end, keep, minutes=0, after=0, fetch=None):
        return [r for r in rows if keep(r["vdid"]) and -minutes <= (dt.datetime.fromisoformat(r["time"]).replace(tzinfo=None) - end).total_seconds() / 60 < after]
    with mock.patch.object(fl, "fetch_minutes", fetch), mock.patch.object(fl, "taipei_now", lambda: wall):
        return fl.predict_all(naive_model(), cfg, STATS, ["A", "B"], now)


def cloud(rows, now=NOW, **_):
    return fc.predict_all(lambda x: float(x[-1]), CFG, STATS, ["A", "B"], now, rows)


minutes = st.dictionaries(st.integers(-75, -1), st.floats(20, 110), min_size=30)
future = st.dictionaries(st.integers(0, 24), st.floats(20, 110))
versions = pytest.mark.parametrize("run", [desktop, cloud], ids=["desktop", "cloud"])


@versions
@settings(max_examples=25)
@given(past=minutes, later=future, delay=st.integers(0, 15))
def test_predictions_never_depend_on_future_data(run, past, later, delay):
    """[c0c2bdf] 回測時多抓的「未來」資料參與補值，回測誤差看起來比實際好。"""
    rows = [row("A", m - delay, v) for m, v in past.items()]
    late = [row("A", m, v) for m, v in later.items()]
    wall = NOW + dt.timedelta(minutes=30)
    a, b = run(rows, wall=wall)["vds"], run(rows + late, wall=wall)["vds"]
    strip = lambda vds: [{**v, "preds": [{**p, "actual": None} for p in v["preds"]]} for v in vds]  # noqa: E731
    assert strip(a) == strip(b)


@versions
@settings(max_examples=25)
@given(past=st.one_of(minutes, st.just({m: 90.0 for m in range(-75, 0)})), delay=st.integers(0, 40), shift=st.integers(0, 4), b_live=st.booleans())
def test_stale_data_gives_no_prediction_and_labels_match_the_clock(run, past, delay, shift, b_live):
    """[c0c2bdf／609ff01／32cf358] 過期資料仍照樣預測；欄位標的時刻和真正的目標時段對不上。"""
    now = NOW + dt.timedelta(minutes=shift)
    r = run([row("A", m - delay, v) for m, v in past.items()] + [row("B", m, 77.0) for m in range(-80, 4) if b_live and m < shift], now=now)
    a, b = r["vds"]
    assert (len(b["preds"]), b["last_kmh"]) == ((3, 77.0) if b_live else (0, None))  # 不能拿別台的來用，也不受別台影響
    if r["stale"] or r["data_age_min"] > 20:
        assert r["stale"] and a["preds"] == []
    buckets = Counter((NOW + dt.timedelta(minutes=m - delay)).replace(second=0) - dt.timedelta(minutes=(m - delay) % 5) for m in past)
    for i, p in enumerate(a["preds"]):
        at = dt.datetime.strptime(p["at"], "%Y-%m-%d %H:%M")
        assert p["time"] == p["at"][-5:] and p["ahead_min"] == (at - now).total_seconds() / 60
        start = dt.datetime.strptime(a["preds"][0]["at"], "%Y-%m-%d %H:%M")
        assert at == start + dt.timedelta(minutes=5 * i) and at.minute % 5 == 0
        last = start - dt.timedelta(minutes=5)
        assert a["last_time"] == f"{last:%H:%M}" and last + dt.timedelta(minutes=5) <= now
        assert now - start <= dt.timedelta(minutes=20)  # 最後一筆的結束時間在 20 分鐘內
        if run is cloud:
            assert buckets[last] >= 3  # 最後一桶至少收到 3 分鐘


@versions
@given(gap=st.integers(0, 60), shift=st.integers(0, 4))
def test_one_silent_vd_never_shows_old_data_as_current(run, gap, shift):
    """[c0c2bdf／609ff01] 別台都正常、只有這台停止回報：舊資料被當成最新的往後預測。"""
    now = NOW + dt.timedelta(minutes=shift)
    a, b = run([row("A", m, 90.0) for m in range(-80, -gap)] + [row("B", m, 77.0) for m in range(-80, shift)], now=now)["vds"]
    assert len(b["preds"]) == 3
    if gap == 0:
        assert len(a["preds"]) == 3
    if gap > 22:  # 最後一個有 3 分鐘以上的桶，結束時間已超過 20 分鐘
        assert a["preds"] == [] and a["last_kmh"] is None
    for p in a["preds"][:1]:
        assert now - dt.datetime.strptime(p["at"], "%Y-%m-%d %H:%M") <= dt.timedelta(minutes=20)


@settings(max_examples=25)
@given(gaps=st.one_of(st.integers(0, 15).map(lambda n: set(range(n))), st.sets(st.integers(0, 14))), back=st.integers(0, 4))
@example(gaps={14, 13, 12, 9, 8, 6, 4, 3, 2, 1, 0}, back=1)  # 當初線上的情況（18:21）：年紀從桶的「開始」算就超過 20 分鐘
def test_cloud_uses_last_complete_bucket_when_minutes_are_skipped(gaps, back):
    """[609ff01／32cf358] TDX 跳分鐘，最後一桶湊不到 3 分鐘：32 台全部顯示「資料不足」。"""
    now = NOW + dt.timedelta(minutes=back)
    r = cloud([row("A", m, 90.0) for m in range(-80, 0) if -m - 1 not in gaps], now=now)["vds"][0]
    # 最近三桶（15 分鐘）任意缺，再往前都是完整的，結束時間都在 20 分鐘內：一定要預測得出來
    assert len(r["preds"]) == 3 and r["last_kmh"] == 90.0


@settings(max_examples=15)
@given(lookback=st.integers(3, 40), age=st.integers(0, 4))
def test_enough_minutes_are_fetched_for_any_lookback(lookback, age):
    """[99a389d] 只抓固定 70 分鐘：lookback 大於 12 的模型永遠顯示資料不足。"""
    from task import TrafficModel
    m = TrafficModel(lookback, 4, True, 2)
    for p in m.parameters():
        p.data.zero_()
    rows = [row("A", k, 90.0) for k in range(-400, 0)]
    with mock.patch(f"{__name__}.naive_model", lambda: m):
        assert len(desktop(rows, now=NOW + dt.timedelta(minutes=age - 4), cfg={**CFG, "lookback": lookback})["vds"][0]["preds"]) == 3


# ---- 模型與標準化參數 ----

BUNDLE = json.loads((ROOT / "web-vercel" / "api" / "_lib" / "model_bundle.json").read_text(encoding="utf-8"))


@given(horizon=st.integers(-2, 12))
def test_only_single_step_models_are_accepted(horizon):
    """[be0b55c] 30 分鐘模型被當成 5 分鐘模型遞迴，標示的時間全錯。"""
    import torch
    b = copy.copy(BUNDLE)
    b["model"] = {**b["model"], "horizon": horizon}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "b.json").write_text(json.dumps(b), encoding="utf-8")
        cfg = {"horizon": horizon, "lookback": 12, "hidden-size": 8, "residual": True, "calendar": "tod", "lag-day": False}
        (d / "config.json").write_text(json.dumps({"run_config": cfg}), encoding="utf-8")
        torch.save(naive_model().state_dict(), d / "final_model.pt")
        if horizon == 1:
            fc.load_bundle(d / "b.json")
            fl.load_model(d)
        else:
            with pytest.raises(ValueError):
                fc.load_bundle(d / "b.json")
            with pytest.raises(SystemExit):
                fl.load_model(d)


@settings(max_examples=25)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(20, 300), drop=st.sets(st.integers(1, 298), max_size=150), frac=st.floats(0.3, 0.9),
       flat=st.booleans())
def test_live_normalisation_equals_training_normalisation(seed, n, drop, frac, flat):
    """[be0b55c] 資料有斷層時，即時預測的 80% 切點和訓練不同，標準化參數就不一樣。"""
    v = np.full(n, 80.0) if flat else np.random.default_rng(seed).uniform(20, 110, n).round(3)
    df = pd.DataFrame({"time": pd.date_range("2024-03-04", periods=n, freq="5min"), "speed": v}).drop(index=[i for i in drop if i < n - 1])
    with tempfile.TemporaryDirectory() as d:
        df.to_csv(Path(d) / "a.csv", index=False)
        (Path(d) / "manifest.json").write_text(json.dumps({"clients": [{"vdid": "A", "file": "a.csv"}]}))
        want = D.split_series(D.read_vd_csv(Path(d) / "a.csv")["speed"].to_numpy(float), 3, frac)
        assert fl.vd_stats(Path(d), frac)["A"] == (want["mean"], want["std"])


# ---- 網頁伺服器 ----

@given(limit=st.integers(1, 6), hits=st.lists(st.tuples(st.sampled_from("ab"), st.sampled_from([0, 0, 0, 1, 20, 59.9, 60, 61])), max_size=60))
def test_rate_limit_is_per_client_and_recovers(limit, hits):
    """[c0c2bdf] 公開網址被一個人狂刷：只限制那個人，過了時間窗要放行。"""
    rl, now, windows = fw.RateLimit(limit, 60.0), 0.0, {}
    for who, wait in hits:
        now += wait
        start, n = windows.get(who, (now, 0))
        if now - start >= 60:
            start, n = now, 0
        windows[who] = (start, n + 1)
        assert rl.allow(who, now) == (n < limit)


@given(cap=st.integers(1, 4), ops=st.lists(st.tuples(st.sampled_from(["1.1.1.1", "2.2.2.2", "127.0.0.1"]), st.booleans()), max_size=60))
def test_connection_slots_balance_for_every_client(cap, ops):
    """[8542f3d] 單一來源佔滿所有連線；或連線結束沒還位置，久了誰都連不進來。"""
    srv = fw.make_server("127.0.0.1", 0, None, max_per_ip=cap)
    try:
        held = Counter()
        for ip, take in ops:
            if take:
                ok = srv._take(ip)
                assert ok == (ip == "127.0.0.1" or held[ip] < cap)
                held[ip] += ok
            elif held[ip]:
                srv._give(ip)
                held[ip] -= 1
            assert srv.per_ip == {k: v for k, v in held.items() if v and k != "127.0.0.1"}
    finally:
        srv.server_close()


@settings(max_examples=20)
@given(ops=st.lists(st.tuples(st.sampled_from(["1.1.1.1", "2.2.2.2", "3.3.3.3"]), st.booleans()), max_size=20), cap=st.integers(1, 3), total=st.integers(1, 4))
def test_connection_slots_are_returned_on_every_path(ops, cap, total):
    """[99a389d／8542f3d] 開執行緒失敗、總數已滿時也要把位置還回去。"""
    srv = fw.make_server("127.0.0.1", 0, None, max_conn=total, max_per_ip=cap)
    closed = []
    srv.shutdown_request = closed.append
    active = []

    def start(self, request, addr):
        if request == "boom":
            raise RuntimeError("can't start new thread")
        active.append(addr)
    try:
        with mock.patch.object(fw.ThreadingHTTPServer, "process_request", start), \
                mock.patch.object(fw.ThreadingHTTPServer, "process_request_thread", lambda *a: None):
            for ip, boom in ops:
                before, room = len(active), len(active) < total and Counter(a[0] for a in active)[ip] < cap
                if boom and room:
                    with pytest.raises(RuntimeError):
                        srv.process_request("boom", (ip, 1))
                else:
                    srv.process_request("r", (ip, 1))
                    assert len(active) == before + room
            while active:
                srv.process_request_thread("r", active.pop())
        assert srv.per_ip == {}
        assert sum(srv.slots.acquire(blocking=False) for _ in range(total + 1)) == total
    finally:
        srv.server_close()


# ---- TDX 與 Cloud Run ----

ENV = {"KV_REST_API_URL": "https://r", "KV_REST_API_TOKEN": "t", "TDX_CLIENT_ID": "i", "TDX_CLIENT_SECRET": "s"}


@given(st.lists(st.sampled_from(["ok", "revoked", "expired", "down", "always401"]), min_size=1, max_size=30))
def test_tdx_token_is_reused_and_refreshed_at_most_once(events):
    """[79da484] 每分鐘重新登入（一天約 3000 次）讓金鑰被停用：只有快取沒了或被作廢時才換，而且一次呼叫最多換一次。"""
    redis, issued, valid = FakeRedis(), [], set()

    def fetch_token(cid, sec):
        issued.append(1)
        valid.add(f"T{len(issued)}")
        return f"T{len(issued)}"
    for e in events:
        if e == "revoked":
            valid.clear()
        if e == "expired":
            redis.d.pop(collect.TOKEN_KEY, None)

        def live(vds, tok, e=e):
            if e == "down":
                raise urllib.error.HTTPError("https://tdx", 503, "", {}, io.BytesIO())
            if e == "always401" or tok not in valid:
                raise urllib.error.HTTPError("https://tdx", 401, "", {}, io.BytesIO())
            return []
        cached = redis.d.get(collect.TOKEN_KEY)
        need = 1 if not cached or e == "always401" or (cached not in valid and e != "down") else 0
        need += not cached and e == "always401"
        before = len(issued)
        try:
            collector.collect(ENV, live_rows=live, save=lambda *a, **k: None, call=redis, fetch_token=fetch_token)
            assert e not in ("down", "always401")
        except urllib.error.HTTPError:
            assert e in ("down", "always401")
        assert len(issued) - before == need


@given(size=st.integers(0, 5000), limit=st.integers(1, 5000), zipped=st.booleans())
def test_tdx_response_size_is_capped_after_decompression(size, limit, zipped):
    """[95987e2 同類] TDX 回應只檢查壓縮前的大小，解壓後可以大一千倍。"""
    raw = b"x" * size
    r = io.BytesIO(gzip.compress(raw) if zipped else raw)
    r.headers = {"Content-Encoding": "gzip"} if zipped else {}
    with mock.patch.object(tdx.urllib.request, "urlopen", lambda *a, **k: r), mock.patch.object(tdx, "MAX_BYTES", max(limit, 40)):
        if size > max(limit, 40):
            with pytest.raises(ValueError):
                tdx.http("https://x")
        else:
            assert tdx.http("https://x") == raw


hosts = st.one_of(st.sampled_from(["https://a.run.app", "https://a-b.asia-east1.run.app/", " https://a.run.app\n", "http://a.run.app", "https://a.run.app.evil.com",
                                   "https://evil.com/a.run.app", "https://evil.com#.run.app", "https://u@evil.com/.run.app", "https://a.run.app@evil.com",
                                   "https://evil.com\\.run.app", "https://a.run.app:443@evil.com", "https://a.run.app/x"]), st.text(max_size=30))


@given(url=hosts, body=st.sampled_from([b'{"vds": []}', b"{}", b"[]", b"oops"]))
def test_cloud_run_token_only_goes_to_cloud_run_and_never_to_logs(url, body):
    """[27f504d] 網址設錯或被改掉時，token 會送到別人的主機；標頭格式錯誤的訊息也會把 token 印進紀錄。"""
    from urllib.parse import urlsplit
    sent = []

    def fetch(u, timeout, headers=None):
        sent.append(u)
        assert urlsplit(u).scheme == "https" and urlsplit(u).hostname.endswith(".run.app")
        if body == b"oops":
            raise ValueError(f"Invalid header value {headers}")
        return body
    err = io.StringIO()
    with mock.patch.object(sys, "stderr", err):
        out, _ = forecast.respond(None, relay=lambda: b"desktop", cloud_run=lambda env: forecast.cloud_run(env, fetch=fetch),
                                  env={"TAIWAN_FORECAST_URL": url or "x", "TAIWAN_FORECAST_TOKEN": "s3cret-token"})
    assert "s3cret" not in err.getvalue() and b"s3cret" not in out
    assert out == (body if sent and body == b'{"vds": []}' else b"desktop")


# ---- 網頁上的相對時間 ----

PAGES = ["scripts/forecast_page.html", "web-vercel/public/index.html"]


@pytest.mark.skipif(not shutil.which("node"), reason="需要 node 執行網頁裡的 JavaScript")
@pytest.mark.parametrize("page", PAGES)
def test_relative_time_label_never_says_zero_minutes(page):
    """[9f02416／fc8a3c5] 欄頭出現「0 分前／0 分後」：四捨五入把不到半分鐘的差距變成 0。每一秒都檢查（前後 25 分鐘）。"""
    src = (ROOT / page).read_text(encoding="utf-8")
    code = "\n".join(m.group(0) for m in (re.search(p, src, re.M | re.S) for p in (r"^const tw = .*?$", r"^const nowMs = .*?$", r"^function rel\(.*?^\}")) if m)
    js = f"""let data = null, T = 0; Date.now = () => T;
{code}
const at = "2026-12-04 18:20", start = tw(at), out = [];
for (let s = -1500; s <= 1500; s++) {{ T = start + s * 1000; out.push([s, rel(at)]); }}
console.log(JSON.stringify(out));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert len(out) == 3001
    for s, label in out:
        if 0 <= s < 300:
            assert label == "現在這段", s
        else:
            n, word = re.fullmatch(r"(\d+) 分(前|後)", label).groups()
            assert int(n) >= 1 and word == ("後" if s < 0 else "前") and abs(int(n) - abs(s) / 60) <= 1, (s, label)
