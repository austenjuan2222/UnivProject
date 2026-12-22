"""Vercel 函式：GET /api/forecast → 32 台 VD 的即時預測（JSON）。

先試 Google Cloud Run（環境變數 TAIWAN_FORECAST_URL、TAIWAN_FORECAST_TOKEN；台灣機房直接抓高公局，桌機可關機）。
沒設定或連不到時試桌機：讀 GitHub 上的 tunnel.json 取得桌機 Cloudflare 通道網址，轉抓桌機的 /api/forecast
（桌機直接抓高公局，不用 TDX 金鑰）。桌機通道沒開時，有設 Redis 就改用雲端版（collect.py 從 TDX 收的資料）。
CDN 快取 60 秒。
"""
import json
import os
import re
import sys
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_lib"))
import forecast_core as fc  # noqa: E402
import store  # noqa: E402

TUNNEL_JSON = "https://raw.githubusercontent.com/austenjuan2222/UnivProject/claude/project-thread-flkrik/web-vercel/tunnel.json"
ALLOWED = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
CLOUD_RUN = re.compile(r"https://[a-z0-9.-]+\.run\.app")  # token 只送到 Cloud Run
MAX_BYTES = 4 * 2**20
OFFLINE = {"error": "即時資料來源離線，請稍後再試"}
READ_MIN = 75  # 12 個 5 分鐘＋目前還沒滿的那一桶＋緩衝
NEED_MIN = 65  # 大約收集這麼久才湊得出 12 個完整的 5 分鐘

MODEL, CFG, STATS, BUNDLE = fc.load_bundle(HERE / "_lib" / "model_bundle.json")
VDS = sorted(STATS)


def fetch(url: str, timeout: float, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "univproject-forecast-relay", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # 非 2xx 會丟 HTTPError
        return r.read(MAX_BYTES + 1)


def cloud_run(env, fetch=fetch) -> bytes:
    base = env["TAIWAN_FORECAST_URL"].strip().rstrip("/")
    if not CLOUD_RUN.fullmatch(base):
        raise ValueError("TAIWAN_FORECAST_URL 不是 https://*.run.app")
    body = fetch(base + "/api/forecast", 15.0, {"Authorization": f"Bearer {env['TAIWAN_FORECAST_TOKEN'].strip()}"})
    data = json.loads(body) if len(body) <= MAX_BYTES else None
    if not isinstance(data, dict) or "vds" not in data:
        raise ValueError("Cloud Run 回傳的不是預測 JSON")
    return body


def tunnel_url(raw: bytes) -> str:
    url = json.loads(raw).get("url")
    if not isinstance(url, str) or not ALLOWED.fullmatch(url):
        raise ValueError("tunnel.json 的網址不是 https://*.trycloudflare.com")
    return url


def relay(fetch=fetch) -> bytes:
    base = tunnel_url(fetch(TUNNEL_JSON, 10.0))
    body = fetch(base + "/api/forecast", 15.0)
    if len(body) > MAX_BYTES or not isinstance(json.loads(body), dict):
        raise ValueError("桌機回傳的不是預測 JSON")
    return body


def cloud(cfg, now=None, load=store.load) -> dict:
    now = now or fc.taipei_now()
    rows, got = load(now, READ_MIN, cfg=cfg)
    r = fc.predict_all(MODEL, CFG, STATS, VDS, now, rows)
    if not any(v["preds"] for v in r["vds"]) and got < NEED_MIN:
        msg = (f"資料累積中：已收集 {got} 分鐘，約 {NEED_MIN - got} 分鐘後開始預測" if got
               else "目前沒有即時資料：還沒收到任何資料（TDX 資料來源暫停中，桌機展示通道也沒有開）")
        return {"error": msg, "accumulating": True, "minutes": got, "end": r["end"]}
    r["source"] = "TDX"
    return r


def respond(cfg, relay=relay, cloud=cloud, cloud_run=cloud_run, env=os.environ) -> tuple[bytes, str]:
    """Cloud Run → 桌機通道 → 有 Redis 就用雲端版。回傳（內容, Cache-Control）。"""
    ok = "public, s-maxage=60, stale-while-revalidate=120"
    if env.get("TAIWAN_FORECAST_URL"):
        try:
            return cloud_run(env), ok
        except Exception as e:  # noqa: BLE001 - 只印類別：標頭格式錯誤的訊息會帶出 token
            print(f"Cloud Run 失敗：{type(e).__name__} {getattr(e, 'code', '')}", file=sys.stderr)
    try:
        return relay(), ok
    except Exception:  # noqa: BLE001 - 桌機關機或通道沒開是常態，不印 traceback
        pass
    try:
        if not cfg:
            raise RuntimeError("沒有雲端資料來源")
        return json.dumps(cloud(cfg), ensure_ascii=False).encode("utf-8"), ok
    except Exception as e:  # noqa: BLE001 - 任何失敗都回錯誤訊息，不快取
        traceback.print_exc()
        msg = {"error": f"{type(e).__name__}，請稍後再試"} if cfg else OFFLINE
        return json.dumps(msg, ensure_ascii=False).encode("utf-8"), "no-store"


class handler(BaseHTTPRequestHandler):  # noqa: N801 - Vercel 規定的名稱
    def do_GET(self):  # noqa: N802
        data, cache = respond(store.config())
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)
