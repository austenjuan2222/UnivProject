import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pub = load("publish_tunnel_url", ROOT / "scripts" / "publish_tunnel_url.py")
cloud = load("vercel_forecast", ROOT / "web-vercel" / "api" / "forecast.py")


class PublishTest(unittest.TestCase):
    def test_last_url_in_log_wins(self):
        log = "x https://old-one.trycloudflare.com\n...\n|  https://new-two.trycloudflare.com  |\n"
        self.assertEqual(pub.latest_url(log), "https://new-two.trycloudflare.com")

    def test_no_url(self):
        self.assertIsNone(pub.latest_url("starting tunnel\n"))


class CloudTest(unittest.TestCase):
    def test_accepts_only_trycloudflare_https(self):
        ok = json.dumps({"url": "https://salvador-hindu-atm-flashing.trycloudflare.com"}).encode()
        self.assertEqual(cloud.tunnel_url(ok), "https://salvador-hindu-atm-flashing.trycloudflare.com")
        for bad in ["http://a.trycloudflare.com", "https://evil.com", "https://a.trycloudflare.com.evil.com",
                    "https://a.trycloudflare.com/x", "https://evil.com/?.trycloudflare.com", 5]:
            with self.assertRaises(ValueError, msg=bad):
                cloud.tunnel_url(json.dumps({"url": bad}).encode())

    def test_relays_desktop_json_verbatim(self):
        body = json.dumps({"stale": False, "vds": [1]}).encode()
        pages = {cloud.TUNNEL_JSON: b'{"url": "https://a-b.trycloudflare.com"}',
                 "https://a-b.trycloudflare.com/api/forecast": body}
        self.assertEqual(cloud.relay(lambda u, t: pages[u]), body)

    def test_rejects_non_json_from_desktop(self):
        pages = {cloud.TUNNEL_JSON: b'{"url": "https://a-b.trycloudflare.com"}',
                 "https://a-b.trycloudflare.com/api/forecast": b"<html>502</html>"}
        with self.assertRaises(ValueError):
            cloud.relay(lambda u, t: pages[u])


class RespondOrderTest(unittest.TestCase):
    """桌機通道優先（不用 TDX）；通道不通才用雲端 Redis；兩者都沒有回離線訊息。"""

    def test_desktop_first(self):
        data, cache = cloud.respond(1, relay=lambda: b'{"vds": []}', cloud=lambda c: self.fail("不該用雲端"))
        self.assertEqual(data, b'{"vds": []}')
        self.assertIn("s-maxage", cache)

    def test_falls_back_to_cloud(self):
        def dead():
            raise OSError("通道沒開")
        data, _ = cloud.respond(1, relay=dead, cloud=lambda c: {"vds": [], "source": "TDX"})
        self.assertEqual(json.loads(data)["source"], "TDX")
        data, cache = cloud.respond(None, relay=dead, cloud=lambda c: self.fail("沒有 Redis"))
        self.assertEqual(json.loads(data), cloud.OFFLINE)
        self.assertEqual(cache, "no-store")


class CloudRunTest(unittest.TestCase):
    """設了 TAIWAN_FORECAST_URL／TAIWAN_FORECAST_TOKEN 就先用 Google Cloud Run（24 小時收高公局資料）。"""
    ENV = {"TAIWAN_FORECAST_URL": "https://vd-abc-de.a.run.app/", "TAIWAN_FORECAST_TOKEN": " t0k "}

    def test_sends_token_and_relays_verbatim(self):
        body, seen = b'{"vds": [1]}', []

        def fetch(url, timeout, headers):
            seen.append((url, headers))
            return body
        self.assertEqual(cloud.cloud_run(self.ENV, fetch), body)
        self.assertEqual(seen, [("https://vd-abc-de.a.run.app/api/forecast", {"Authorization": "Bearer t0k"})])

    def test_token_only_goes_to_cloud_run_https(self):
        for bad in ["http://a.run.app", "https://evil.com", "https://a.run.app.evil.com", "https://evil.com/a.run.app"]:
            with self.assertRaises(ValueError, msg=bad):
                cloud.cloud_run({**self.ENV, "TAIWAN_FORECAST_URL": bad}, lambda *a: self.fail("不該連線"))

    def test_rejects_reply_without_forecast(self):
        for bad in [b"<html>502</html>", b'{"error": "x"}', b"[]"]:
            with self.assertRaises(ValueError, msg=bad):
                cloud.cloud_run(self.ENV, lambda *a: bad)

    def test_cloud_run_before_tunnel(self):
        data, cache = cloud.respond(None, env=self.ENV, cloud_run=lambda env: b'{"vds": []}',
                                    relay=lambda: self.fail("不該連桌機"))
        self.assertEqual(data, b'{"vds": []}')
        self.assertIn("s-maxage", cache)

    def test_falls_back_to_tunnel_when_cloud_run_fails_or_is_not_set(self):
        def dead(env):
            raise OSError("503")
        data, _ = cloud.respond(None, env=self.ENV, cloud_run=dead, relay=lambda: b'{"vds": [2]}')
        self.assertEqual(data, b'{"vds": [2]}')
        data, _ = cloud.respond(None, env={}, cloud_run=lambda env: self.fail("沒設定"), relay=lambda: b'{"vds": [3]}')
        self.assertEqual(data, b'{"vds": [3]}')


if __name__ == "__main__":
    unittest.main()
