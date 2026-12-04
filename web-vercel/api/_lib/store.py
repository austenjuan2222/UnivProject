"""每分鐘收集結果存在 Upstash Redis（REST API）：一分鐘一個 key，2 小時後自動過期。

讀取用一次 MGET 取回最近 75 分鐘，免費額度下每分鐘收集＋每分鐘讀取一個月約 9 萬次指令。
環境變數：Vercel 建立 Upstash Redis 時自動加的 KV_REST_API_URL／KV_REST_API_TOKEN
（或 UPSTASH_REDIS_REST_URL／UPSTASH_REDIS_REST_TOKEN）。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import urllib.request

PREFIX = "vd1:"
TTL_S = 2 * 3600


def config(env=os.environ):
    url = env.get("KV_REST_API_URL") or env.get("UPSTASH_REDIS_REST_URL")
    tok = env.get("KV_REST_API_TOKEN") or env.get("UPSTASH_REDIS_REST_TOKEN")
    return (url.rstrip("/"), tok) if url and tok else None


def call(cfg, *cmd, timeout: float = 10.0):
    url, tok = cfg
    req = urllib.request.Request(url, data=json.dumps(list(cmd)).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read(16 * 2**20))
    if "error" in out:
        raise RuntimeError(f"Redis：{out['error']}")
    return out["result"]


def key(t: dt.datetime) -> str:
    return PREFIX + t.strftime("%Y%m%d%H%M")


def save(rows, now: dt.datetime, call=call, cfg=None) -> None:
    """now：收集當下（台灣時間）；同一分鐘重複收集會覆蓋，列裡自帶 DataCollectTime，讀取時再去重。"""
    call(cfg or config(), "SET", key(now), json.dumps(rows, ensure_ascii=False, separators=(",", ":")),
         "EX", str(TTL_S))


def load(end: dt.datetime, minutes: int, call=call, cfg=None) -> tuple[list[dict], int]:
    """end 之前 minutes 分鐘（含 end 這分鐘）的所有列，以及其中有收集到的分鐘數。"""
    keys = [key(end - dt.timedelta(minutes=k)) for k in range(minutes, -1, -1)]
    vals = call(cfg or config(), "MGET", *keys)
    got = [json.loads(v) for v in vals if v]
    return [r for rows in got for r in rows], len(got)
