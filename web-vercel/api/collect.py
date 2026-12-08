"""Vercel 函式：GET /api/collect → 抓一次 TDX 即時 VD（只留 32 台），存進 Redis。

要每分鐘呼叫一次（5 分鐘平均至少要 3 分鐘的資料，和訓練時一致）。
必須帶 Authorization: Bearer <CRON_SECRET>，避免任何人都能觸發、耗掉 TDX 額度。
"""
import hmac
import json
import os
import sys
import traceback
import urllib.error
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_lib"))
import store  # noqa: E402
import tdx  # noqa: E402
from forecast_core import taipei_now  # noqa: E402

VDS = sorted(v["vdid"] for v in json.loads((HERE / "_lib" / "model_bundle.json").read_text(encoding="utf-8"))["vds"])


def authorized(header: str, env=os.environ) -> bool:
    # CRON_SECRET1：Austen 在 Vercel 另外建的密碼名稱，兩個都認
    secrets = [s for s in (env.get("CRON_SECRET", ""), env.get("CRON_SECRET1", "")) if s]
    return any(hmac.compare_digest(header.encode(), f"Bearer {s}".encode()) for s in secrets)


TOKEN_KEY = "tdx:token"
TOKEN_TTL_S = 23 * 3600  # TDX token 有效 24 小時，提早一小時換


def describe(e: Exception) -> dict:
    """回給排程看的失敗原因：哪台主機、HTTP 幾號、對方訊息前 200 字；不含網址參數與密鑰。"""
    out = {"error": type(e).__name__}
    if isinstance(e, urllib.error.HTTPError):
        out["status"] = e.code
        out["host"] = urllib.parse.urlsplit(e.url or "").hostname
        try:
            out["detail"] = e.read(200).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
    else:
        out["detail"] = str(e)[:200]
    return out


def collect(env=os.environ, live_rows=tdx.live_rows, save=store.save, call=store.call,
            fetch_token=tdx.token) -> dict:
    cfg = store.config(env)
    cid, sec = env.get("TDX_CLIENT_ID"), env.get("TDX_CLIENT_SECRET")
    if not cfg or not cid or not sec:
        raise RuntimeError("缺少 Redis 或 TDX 環境變數")

    def fresh_token():
        t = fetch_token(cid, sec)
        call(cfg, "SET", TOKEN_KEY, t, "EX", str(TOKEN_TTL_S))
        return t

    tok = call(cfg, "GET", TOKEN_KEY) or fresh_token()
    try:
        rows = live_rows(VDS, tok)
    except urllib.error.HTTPError as e:
        if e.code != 401:
            raise
        rows = live_rows(VDS, fresh_token())  # token 被提早作廢：換一次再試
    save(rows, taipei_now(), cfg=cfg)
    return {"ok": True, "rows": len(rows), "with_speed": sum(r["speed"] is not None for r in rows),
            "data_time": max((r["time"] for r in rows), default=None)}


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
