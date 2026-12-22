"""筆電本機版（web-vercel/local.py）：只補缺的分鐘、丟掉太舊的、抓不到的下次再試；不連網路。"""
import datetime as dt
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("local_server", Path(__file__).parents[1] / "web-vercel" / "local.py")
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


class CacheTest(unittest.TestCase):
    def test_fetches_only_missing_and_drops_old(self):
        calls = []

        def fake(t):
            calls.append(t)
            return None if t.minute == 0 else [{"vdid": "A", "time": t.isoformat()}]
        c = local.Cache(fetch_minute=fake, workers=1)
        now = dt.datetime(2026, 12, 9, 12, 30)
        c.rows(now)
        self.assertEqual(len(calls), local.WINDOW_MIN + 1)
        calls.clear()
        rows = c.rows(now + dt.timedelta(minutes=1))
        # 新的一分鐘＋上次 404 的 12:00 重試
        self.assertEqual(sorted(calls), [dt.datetime(2026, 12, 9, 12, 0), now + dt.timedelta(minutes=1)])
        self.assertTrue(all(t >= now + dt.timedelta(minutes=1 - local.WINDOW_MIN) for t in c.got))
        self.assertEqual(len(rows), local.WINDOW_MIN)

    def test_serves_replay(self):
        import io

        class Fake(local.Handler):
            def __init__(self, path):
                self.path, self.wfile, self.sent = path, io.BytesIO(), []

            def send_response(self, code, message=None):
                self.sent.append(code)

            def send_header(self, *a):
                pass

            def end_headers(self):
                pass
        h = Fake("/replay.json")
        h.do_GET()
        self.assertEqual(h.sent, [200])
        self.assertTrue(h.wfile.getvalue().startswith(b'{"format":"univproject-replay/1"'))

    def test_url(self):
        self.assertTrue(local.minute_url(dt.datetime(2026, 12, 9, 8, 5)).endswith("/20261209/VDLive_0805.xml.gz"))


if __name__ == "__main__":
    unittest.main()
