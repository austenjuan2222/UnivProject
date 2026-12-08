"""Vercel 函式：GET /api/forecast → 32 台 VD 的即時預測（JSON）。

有設 Redis（KV_REST_API_URL／TOKEN）時走雲端版：讀 collect.py 每分鐘從 TDX 收的資料，numpy 模型自己算，桌機可關機。
沒設時沿用舊做法：讀 GitHub 上的 tunnel.json 取得桌機 Cloudflare 通道網址，轉抓桌機的 /api/forecast。
CDN 快取 60 秒。
"""
import json
import re
import sys
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_lib"))
import collector  # noqa: E402
import forecast_core as fc  # noqa: E402
import store  # noqa: E402

TUNNEL_JSON = "https://raw.githubusercontent.com/austenjuan2222/UnivProject/claude/project-thread-flkrik/web-vercel/tunnel.json"
ALLOWED = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
MAX_BYTES = 4 * 2**20
OFFLINE = {"error": "桌機資料來源離線，請稍後再試"}
READ_MIN = 75  # 12 個 5 分鐘＋目前還沒滿的那一桶＋緩衝
NEED_MIN = 65  # 大約收集這麼久才湊得出 12 個完整的 5 分鐘

MODEL, CFG, STATS, BUNDLE = fc.load_bundle(HERE / "_lib" / "model_bundle.json")
VDS = sorted(STATS)


def fetch(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "univproject-forecast-relay"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # 非 2xx 會丟 HTTPError
        return r.read(MAX_BYTES + 1)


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
               else "資料累積中：還沒收到任何資料（每分鐘收集的排程可能還沒設定）")
        return {"error": msg, "accumulating": True, "minutes": got, "end": r["end"]}
    r["source"] = "TDX"
    return r


class handler(BaseHTTPRequestHandler):  # noqa: N801 - Vercel 規定的名稱
    def do_GET(self):  # noqa: N802
        cfg, cache = store.config(), "public, s-maxage=60, stale-while-revalidate=120"
        try:
            if cfg:
                err = collector.self_collect(cfg)  # 排程停了也能靠網頁開著累積資料
                out = cloud(cfg)
                if err:
                    out["collect_error"] = err
                data = json.dumps(out, ensure_ascii=False).encode("utf-8")
            else:
                data = relay()
        except Exception as e:  # noqa: BLE001 - 任何失敗都回錯誤訊息，不快取
            traceback.print_exc()
            msg = {"error": f"{type(e).__name__}，請稍後再試"} if cfg else OFFLINE
            data, cache = json.dumps(msg, ensure_ascii=False).encode("utf-8"), "no-store"
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)
