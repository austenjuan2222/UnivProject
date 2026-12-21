"""筆電本機版：不用 TDX 金鑰、不用暖機，打開就有預測。

直接抓高公局每分鐘的 VD 檔（只有台灣網路連得到，所以雲端不能用這條），用和雲端相同的 numpy 模型
（api/_lib/model_bundle.json），網頁也是同一份 public/index.html。
需求：Python 3.10+、numpy、pandas（不用 torch、不用訓練資料）。
執行（在 repo 根目錄）：python web-vercel/local.py  → 開 http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "api" / "_lib"), str(HERE.parent / "scripts")]
import forecast_core as fc  # noqa: E402
from download_vd import DEFAULT_BASE, _fetch_parse, http_fetch  # noqa: E402

MODEL, CFG, STATS, _ = fc.load_bundle(HERE / "api" / "_lib" / "model_bundle.json")
VDS = sorted(STATS)
WINDOW_MIN = 75  # 和雲端版 READ_MIN 相同
PAGE = (HERE / "public" / "index.html").read_bytes()
REPLAY = HERE / "public" / "replay.json"  # 歷史回放資料（tools/make_replay.py 產生）


def minute_url(t: dt.datetime) -> str:
    return f"{DEFAULT_BASE}/{t:%Y%m%d}/VDLive_{t:%H%M}.xml.gz"


def fetch_minute(t: dt.datetime, fetch=http_fetch):
    """該分鐘的列；還沒上傳（404）或抓失敗回 None，下次再試。"""
    rows, err = _fetch_parse(minute_url(t), fetch, set(VDS).__contains__, retries=2, backoff=1.0)
    return None if err else rows


class Cache:
    """每分鐘一份，只補還沒抓到的分鐘：第一次約抓 75 檔，之後每分鐘 1～2 檔。"""

    def __init__(self, fetch_minute=fetch_minute, workers: int = 4):
        self.got: dict[dt.datetime, list] = {}
        self.fetch_minute, self.workers, self.lock = fetch_minute, workers, threading.Lock()

    def rows(self, now: dt.datetime) -> list[dict]:
        want = [now - dt.timedelta(minutes=k) for k in range(WINDOW_MIN, -1, -1)]
        with self.lock:
            missing = [t for t in want if t not in self.got]
            with ThreadPoolExecutor(self.workers) as ex:
                for t, rows in zip(missing, ex.map(self.fetch_minute, missing)):
                    if rows is not None:
                        self.got[t] = rows
            for t in [t for t in self.got if t < want[0]]:
                del self.got[t]
            return [r for t in want for r in self.got.get(t, [])]


CACHE = Cache()


def forecast_json(now=None, cache=CACHE) -> dict:
    now = now or fc.taipei_now()
    r = fc.predict_all(MODEL, CFG, STATS, VDS, now, cache.rows(now))
    r["source"] = "高公局（本機）"
    return r


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            code, ctype, body = 200, "text/html; charset=utf-8", PAGE
        elif path == "/replay.json" and REPLAY.exists():
            code, ctype, body = 200, "application/json; charset=utf-8", REPLAY.read_bytes()
        elif path == "/api/forecast":
            try:
                out = forecast_json()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                out = {"error": f"{type(e).__name__}，請稍後再試"}
            code, ctype, body = 200, "application/json; charset=utf-8", json.dumps(out, ensure_ascii=False).encode()
        else:
            code, ctype, body = 404, "text/plain; charset=utf-8", b"not found"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    print("預先抓最近 75 分鐘的資料（約 1 分鐘）…", flush=True)
    r = forecast_json()
    print(f"抓到 {r['minutes']} 分鐘，資料到 {r.get('data_until')}；開 http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
