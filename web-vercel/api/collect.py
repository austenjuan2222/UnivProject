"""Vercel 函式：GET /api/collect → 抓一次 TDX 即時 VD（只留 32 台），存進 Redis。

要每分鐘呼叫一次（5 分鐘平均至少要 3 分鐘的資料，和訓練時一致）。
必須帶 Authorization: Bearer <CRON_SECRET>，避免任何人都能觸發、耗掉 TDX 額度。
收集核心在 _lib/collector.py（/api/forecast 被打開時也會順便收）。
"""
import hmac
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_lib"))
from collector import TOKEN_KEY, VDS, collect, describe  # noqa: E402,F401


def authorized(header: str, env=os.environ) -> bool:
    # CRON_SECRET1：Austen 在 Vercel 另外建的密碼名稱，兩個都認
    secrets = [s for s in (env.get("CRON_SECRET", ""), env.get("CRON_SECRET1", "")) if s]
    return any(hmac.compare_digest(header.encode(), f"Bearer {s}".encode()) for s in secrets)


class handler(BaseHTTPRequestHandler):  # noqa: N801 - Vercel 規定的名稱
    def do_GET(self):  # noqa: N802
        if not authorized(self.headers.get("Authorization", "")):
            code, body = 401, {"error": "unauthorized"}
        else:
            try:
                code, body = 200, collect()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                code, body = 502, describe(e)
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
