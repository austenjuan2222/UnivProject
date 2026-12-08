"""Vercel 雲端版（TDX → Redis → numpy 預測）的測試；不連網路。"""
import datetime as dt
import importlib.util
import json
import sys
import unittest
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).parents[1]
LIB = ROOT / "web-vercel" / "api" / "_lib"
sys.path.insert(0, str(LIB))

import store  # noqa: E402
import tdx  # noqa: E402
from vd_parse import parse_vdlive_xml  # noqa: E402  (repo 根目錄的桌機版解析)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


forecast = load("vercel_forecast_tdx", ROOT / "web-vercel" / "api" / "forecast.py")
collect = load("vercel_collect", ROOT / "web-vercel" / "api" / "collect.py")


def lane(speed, vols, occ=10):
    return {"LaneID": 0, "LaneType": 1, "Speed": speed, "Occupancy": occ,
            "Vehicles": [{"VehicleType": t, "Volume": v, "Speed": speed} for t, v in vols.items()]}


def vd_json(vdid, lanes, status=0, t="2026-12-04T16:23:00+08:00"):
    return {"VDID": vdid, "Status": status, "DataCollectTime": t, "LinkFlows": [{"LinkID": "X", "Lanes": lanes}]}


def vd_xml(v):
    ls = "".join(
        f"<Lane><LaneID>0</LaneID><LaneType>1</LaneType><Speed>{ln['Speed']}</Speed><Occupancy>{ln['Occupancy']}</Occupancy><Vehicles>"
        + "".join(f"<Vehicle><VehicleType>{c['VehicleType']}</VehicleType><Volume>{c['Volume']}</Volume><Speed>{c['Speed']}</Speed></Vehicle>"
                  for c in ln["Vehicles"]) + "</Vehicles></Lane>"
        for ln in v["LinkFlows"][0]["Lanes"])
    return (f"<VDLive><VDID>{v['VDID']}</VDID><LinkFlows><LinkFlow><LinkID>X</LinkID><Lanes>{ls}</Lanes></LinkFlow></LinkFlows>"
            f"<Status>{v['Status']}</Status><DataCollectTime>{v['DataCollectTime']}</DataCollectTime></VDLive>")


CASES = [
    vd_json("A", [lane(80, {"S": 10, "L": 2}), lane(60, {"S": 4})]),  # 流量加權
    vd_json("B", [lane(-99, {"S": 5}), lane(70, {"S": 0})]),  # 錯誤碼車道剔除、流量 0 取平均
    vd_json("C", [lane(90, {"S": 3})], status=1),  # 狀態異常
    vd_json("D", [lane(250, {"S": 3})]),  # 沒有有效車道
    vd_json("E", [lane(50, {"S": -1, "L": 6}), lane(100, {"S": 2})]),  # 負流量不算
]


class ParseTest(unittest.TestCase):
    def test_same_as_desktop_xml_parser(self):
        xml = ("<VDLiveList><VDLives>" + "".join(vd_xml(v) for v in CASES) + "</VDLives></VDLiveList>").encode()
        want = parse_vdlive_xml(xml)
        got = tdx.parse_live({"VDLives": CASES}, {"A", "B", "C", "D", "E"})
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual(g.keys(), w.keys())
            for k in g:
                if isinstance(w[k], float):
                    self.assertAlmostEqual(g[k], w[k], msg=(w["vdid"], k))
                else:
                    self.assertEqual(g[k], w[k], msg=(w["vdid"], k))
        self.assertAlmostEqual(got[0]["speed"], (80 * 12 + 60 * 4) / 16)
        self.assertIsNone(got[2]["speed"])
        self.assertIsNone(got[3]["speed"])

    def test_keeps_only_our_vds(self):
        self.assertEqual([r["vdid"] for r in tdx.parse_live({"VDLives": CASES}, {"B"})], ["B"])

    def test_filter_lists_every_vd(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(tdx.live_url(forecast.VDS)).query)
        self.assertEqual(q["$format"], ["JSON"])
        self.assertEqual(q["$filter"][0].count(" or "), 31)
        for v in forecast.VDS:
            self.assertIn(f"VDID eq '{v}'", q["$filter"][0])

    def test_live_rows_uses_token(self):
        seen = []

        def fake(url, data=None, headers=None):
            seen.append((url, headers))
            if url == tdx.TOKEN_URL:
                self.assertIn(b"client_secret=s", data)
                return b'{"access_token": "T", "expires_in": 86400}'
            return json.dumps({"VDLives": CASES}).encode()
        rows = tdx.live_rows(["A"], tdx.token("i", "s", fetch=fake), fetch=fake)
        self.assertEqual([r["vdid"] for r in rows], ["A"])
        self.assertEqual(seen[1][1]["Authorization"], "Bearer T")


class FakeRedis:
    def __init__(self):
        self.d, self.cmds = {}, []

    def __call__(self, cfg, *cmd, **_):
        self.cmds.append(cmd)
        if cmd[0] == "SET":
            if "NX" in cmd and cmd[1] in self.d:
                return None
            self.d[cmd[1]] = cmd[2]
            return "OK"
        if cmd[0] == "GET":
            return self.d.get(cmd[1])
        if cmd[0] == "DEL":
            return int(self.d.pop(cmd[1], None) is not None)
        if cmd[0] == "MGET":
            return [self.d.get(k) for k in cmd[1:]]
        raise AssertionError(cmd)


def minute_rows(t, speed=90.0, vds=None):
    iso = t.strftime("%Y-%m-%dT%H:%M:00+08:00")
    return [{"vdid": v, "time": iso, "speed": speed, "volume": 10, "occupancy": 5.0, "status": 0}
            for v in (vds or forecast.VDS)]


class StoreTest(unittest.TestCase):
    def test_config_accepts_both_names(self):
        self.assertIsNone(store.config({}))
        self.assertEqual(store.config({"KV_REST_API_URL": "https://x/", "KV_REST_API_TOKEN": "t"}), ("https://x", "t"))
        self.assertEqual(store.config({"UPSTASH_REDIS_REST_URL": "https://y", "UPSTASH_REDIS_REST_TOKEN": "u"}), ("https://y", "u"))

    def test_save_then_load_window(self):
        r = FakeRedis()
        t0 = dt.datetime(2026, 12, 4, 16, 0)
        for k in range(10):
            store.save(minute_rows(t0 + dt.timedelta(minutes=k), vds=["A"]), t0 + dt.timedelta(minutes=k), call=r, cfg=1)
        self.assertEqual(r.cmds[0][3:], ("EX", str(store.TTL_S)))
        rows, got = store.load(t0 + dt.timedelta(minutes=9), 4, call=r, cfg=1)
        self.assertEqual(got, 5)
        self.assertEqual([x["time"][11:16] for x in rows], ["16:05", "16:06", "16:07", "16:08", "16:09"])
        _rows, got = store.load(t0 + dt.timedelta(minutes=30), 5, call=r, cfg=1)
        self.assertEqual(got, 0)


class CloudForecastTest(unittest.TestCase):
    def run_with(self, minutes, now=dt.datetime(2026, 12, 4, 16, 33), speed=90.0):
        r = FakeRedis()
        for k in range(minutes, 0, -1):
            t = now - dt.timedelta(minutes=k)
            store.save(minute_rows(t, speed), t, call=r, cfg=1)
        return forecast.cloud(1, now=now, load=lambda end, m, cfg: store.load(end, m, call=r, cfg=cfg))

    def test_nothing_collected(self):
        out = self.run_with(0)
        self.assertTrue(out["accumulating"])
        self.assertIn("還沒收到", out["error"])
        self.assertNotIn("vds", out)  # 網頁看到 error 且沒有 vds 會直接顯示訊息

    def test_still_accumulating(self):
        out = self.run_with(30)
        self.assertTrue(out["accumulating"])
        self.assertEqual(out["minutes"], 30)
        self.assertIn("30 分鐘", out["error"])

    def test_enough_history_predicts_every_vd(self):
        out = self.run_with(70)
        self.assertNotIn("error", out)
        self.assertEqual(out["source"], "TDX")
        self.assertFalse(out["stale"])
        self.assertEqual(len(out["vds"]), 32)
        for v in out["vds"]:
            self.assertEqual(len(v["preds"]), 3, v["vdid"])
            self.assertEqual(v["last_kmh"], 90.0)
            self.assertEqual([p["time"] for p in v["preds"]], ["16:30", "16:35", "16:40"])
            self.assertTrue(all(20 < p["kmh"] < 140 for p in v["preds"]), v)

    def tdx_gappy(self, now, last_data, skip_min):
        """TDX 的 DataCollectTime 會跳分鐘：實測 18:05 這桶只收到 18:08、18:09（不到 3 分鐘）。"""
        r = FakeRedis()
        start = dt.datetime(2026, 12, 4, 17, 0)
        skip = {dt.datetime(2026, 12, 4, 18, m) for m in skip_min}
        for k in range(80):
            t = start + dt.timedelta(minutes=k)
            if t <= last_data and t not in skip:
                store.save(minute_rows(t), t, call=r, cfg=1)
        return forecast.cloud(1, now=now, load=lambda end, m, cfg: store.load(end, m, call=r, cfg=cfg))

    def test_incomplete_last_bucket_uses_previous_one(self):
        out = self.tdx_gappy(dt.datetime(2026, 12, 4, 18, 15), dt.datetime(2026, 12, 4, 18, 14), (5, 6, 7, 10, 11, 12, 13, 14))
        self.assertNotIn("error", out)
        for v in out["vds"]:
            self.assertEqual(v["last_time"], "18:00", v["vdid"])
            self.assertEqual([p["time"] for p in v["preds"]], ["18:05", "18:10", "18:15"])

    def test_incomplete_buckets_still_predict_21_minutes_after_bucket_start(self):
        """18:21 實測：data_until 18:15，18:05、18:10 兩桶都不足 3 分鐘，最後完整桶 18:00（涵蓋到 18:04）。"""
        out = self.tdx_gappy(dt.datetime(2026, 12, 4, 18, 21), dt.datetime(2026, 12, 4, 18, 14), (5, 6, 7, 10, 11, 13))
        self.assertEqual(sum(bool(v["preds"]) for v in out["vds"]), 32)
        self.assertEqual(out["vds"][0]["last_time"], "18:00")

    def test_too_old_complete_bucket_gives_no_prediction(self):
        out = self.tdx_gappy(dt.datetime(2026, 12, 4, 18, 30), dt.datetime(2026, 12, 4, 18, 14), (5, 6, 7, 10, 11, 13))
        self.assertEqual(sum(bool(v["preds"]) for v in out.get("vds", [])), 0)

    def test_needs_three_minutes_per_bucket(self):
        """每 5 分鐘只收 1 次會湊不出 5 分鐘平均（訓練時要求每桶至少 3 分鐘）。"""
        r = FakeRedis()
        now = dt.datetime(2026, 12, 4, 16, 33)
        for k in range(70, 0, -5):
            t = now - dt.timedelta(minutes=k)
            store.save(minute_rows(t), t, call=r, cfg=1)
        out = forecast.cloud(1, now=now, load=lambda end, m, cfg: store.load(end, m, call=r, cfg=cfg))
        self.assertTrue(out.get("accumulating"))


class CollectTest(unittest.TestCase):
    def test_auth(self):
        self.assertFalse(collect.authorized("Bearer x", {}))
        self.assertFalse(collect.authorized("", {"CRON_SECRET": ""}))
        self.assertFalse(collect.authorized("Bearer y", {"CRON_SECRET": "x"}))
        self.assertFalse(collect.authorized("x", {"CRON_SECRET": "x"}))
        self.assertTrue(collect.authorized("Bearer x", {"CRON_SECRET": "x"}))
        self.assertTrue(collect.authorized("Bearer z", {"CRON_SECRET": "x", "CRON_SECRET1": "z"}))
        self.assertFalse(collect.authorized("Bearer ", {"CRON_SECRET1": ""}))

    def test_missing_env_refuses(self):
        with self.assertRaises(RuntimeError):
            collect.collect({"KV_REST_API_URL": "https://x", "KV_REST_API_TOKEN": "t"})

    def test_collects_and_saves(self):
        saved = []
        env = {"KV_REST_API_URL": "https://x", "KV_REST_API_TOKEN": "t", "TDX_CLIENT_ID": "i", "TDX_CLIENT_SECRET": "s"}
        out = collect.collect(env, live_rows=lambda vds, tok: tdx.parse_live({"VDLives": CASES}, {"A", "C"}),
                              save=lambda rows, now, cfg: saved.append((rows, cfg)), call=FakeRedis(),
                              fetch_token=lambda i, s: "T")
        self.assertEqual(out["rows"], 2)
        self.assertEqual(out["with_speed"], 1)
        self.assertEqual(saved[0][1], ("https://x", "t"))
        self.assertEqual(len(collect.VDS), 32)


class TokenCacheTest(unittest.TestCase):
    """TDX token 有效一天：每分鐘重要 token 會吃掉額度，改存 Redis 重用。"""
    ENV = {"KV_REST_API_URL": "https://x", "KV_REST_API_TOKEN": "t", "TDX_CLIENT_ID": "i", "TDX_CLIENT_SECRET": "s"}

    def run_collect(self, r, live, minted):
        def mint(i, s):
            minted.append(1)
            return f"T{len(minted)}"
        return collect.collect(self.ENV, live_rows=live, save=lambda *a, **k: None, call=r, fetch_token=mint)

    def test_token_reused_across_minutes(self):
        r, minted, used = FakeRedis(), [], []
        for _ in range(5):
            self.run_collect(r, lambda vds, tok: used.append(tok) or [], minted)
        self.assertEqual(len(minted), 1)
        self.assertEqual(used, ["T1"] * 5)
        sets = [c for c in r.cmds if c[0] == "SET" and c[1] == collect.TOKEN_KEY]
        self.assertLess(int(sets[0][4]), 86400)

    def test_expired_token_refreshed_once(self):
        import urllib.error
        r, minted, used = FakeRedis(), [], []
        r.d[collect.TOKEN_KEY] = "OLD"

        def live(vds, tok):
            used.append(tok)
            if tok == "OLD":
                raise urllib.error.HTTPError(tdx.LIVE_URL, 401, "Unauthorized", {}, None)
            return []
        self.run_collect(r, live, minted)
        self.assertEqual(used, ["OLD", "T1"])
        self.assertEqual(r.d[collect.TOKEN_KEY], "T1")


class SelfCollectTest(unittest.TestCase):
    """網頁打開時順便收集：同一分鐘只收一次，失敗不影響預測。"""

    def test_once_per_lock(self):
        import collector
        r, runs = FakeRedis(), []
        self.assertIsNone(collector.self_collect(1, call=r, run=lambda: runs.append(1)))
        self.assertIsNone(collector.self_collect(1, call=r, run=lambda: runs.append(1)))
        self.assertEqual(runs, [1])
        lock = [c for c in r.cmds if c[1] == collector.LOCK_KEY][0]
        self.assertIn("NX", lock)

    def test_failure_reported_not_raised(self):
        import collector

        def boom():
            raise RuntimeError("缺少 Redis 或 TDX 環境變數")
        d = collector.self_collect(1, call=FakeRedis(), run=boom)
        self.assertEqual(d["error"], "RuntimeError")


class DescribeErrorTest(unittest.TestCase):
    """失敗原因要看得出是哪一步、HTTP 幾號，但不能洩漏網址參數或密鑰。"""

    def test_http_error(self):
        import io
        import urllib.error
        e = urllib.error.HTTPError(tdx.TOKEN_URL + "?client_secret=zzz", 429, "Too Many", {},
                                   io.BytesIO(b'{"message":"API rate limit exceeded"}'))
        d = collect.describe(e)
        self.assertEqual(d["status"], 429)
        self.assertEqual(d["host"], "tdx.transportdata.tw")
        self.assertIn("rate limit", d["detail"])
        self.assertNotIn("zzz", json.dumps(d))

    def test_other_error(self):
        d = collect.describe(RuntimeError("Redis：ERR max requests limit exceeded"))
        self.assertEqual(d["error"], "RuntimeError")
        self.assertIn("max requests", d["detail"])


if __name__ == "__main__":
    unittest.main()
