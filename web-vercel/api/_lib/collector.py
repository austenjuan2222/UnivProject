"""收集核心：TDX 即時 VD → Redis。由 /api/collect（外部排程每分鐘打）使用。"""
import json
import os
import urllib.error
import urllib.parse
from pathlib import Path

import store
import tdx
from forecast_core import taipei_now

VDS = sorted(v["vdid"] for v in json.loads((Path(__file__).resolve().parent / "model_bundle.json").read_text(encoding="utf-8"))["vds"])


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

