"""交通部 TDX 國道即時 VD → 每 VD 一列（和 vd_parse.py 同算法）。

高公局開放資料擋海外連線，TDX 不擋（同樣來自高公局 NFB，每分鐘更新）。
車速：有效車道（0 < 車速 < 200）的流量加權平均，流量皆 0 取簡單平均；Status != 0 或無有效車道為 None。
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
import zlib

BASE = "https://tdx.transportdata.tw"
TOKEN_URL = BASE + "/auth/realms/TDXConnect/protocol/openid-connect/token"
LIVE_URL = BASE + "/api/basic/v2/Road/Traffic/Live/VD/Freeway"
MIN_SPEED, MAX_SPEED = 0.0, 200.0
MAX_BYTES = 32 * 2**20


def http(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 15.0) -> bytes:
    h = {"Accept-Encoding": "gzip", "User-Agent": "univproject-forecast"}
    h.update(headers or {})
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
        body = r.read(MAX_BYTES + 1)
        gz = r.headers.get("Content-Encoding") == "gzip"
    if len(body) > MAX_BYTES:
        raise ValueError("TDX 回應過大")
    if gz:  # 解壓後也不能超過上限（防壓縮炸彈）
        d = zlib.decompressobj(31)
        body = d.decompress(body, MAX_BYTES)
        if d.unconsumed_tail:
            raise ValueError("TDX 回應解壓後過大")
    return body


def token(client_id: str, secret: str, fetch=http) -> str:
    form = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": client_id,
                                   "client_secret": secret}).encode()
    body = fetch(TOKEN_URL, form, {"Content-Type": "application/x-www-form-urlencoded"})
    return json.loads(body)["access_token"]


def live_url(vds) -> str:
    """只要我們的 VD：整份約 2 MB，篩過只剩幾十 KB。"""
    flt = " or ".join(f"VDID eq '{v}'" for v in sorted(vds))
    return LIVE_URL + "?" + urllib.parse.urlencode({"$filter": flt, "$format": "JSON"})


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def parse_vd(x: dict) -> dict:
    st = _num(x.get("Status"))
    status = int(st) if st is not None else -1
    speeds, vols, occs = [], [], []
    for lf in x.get("LinkFlows") or []:
        for lane in lf.get("Lanes") or []:
            sp = _num(lane.get("Speed"))
            if sp is None or not (MIN_SPEED < sp < MAX_SPEED):
                continue
            vol = sum(v for v in (_num(c.get("Volume")) for c in lane.get("Vehicles") or []) if v and v > 0)
            speeds.append(sp)
            vols.append(vol)
            occ = _num(lane.get("Occupancy"))
            if occ is not None and 0 <= occ <= 100:
                occs.append(occ)
    total = sum(vols)
    if status != 0 or not speeds:
        speed = None
    elif total > 0:
        speed = sum(s * v for s, v in zip(speeds, vols)) / total
    else:
        speed = sum(speeds) / len(speeds)
    return {"vdid": x.get("VDID", ""), "time": x.get("DataCollectTime", ""), "speed": speed,
            "volume": int(total), "occupancy": sum(occs) / len(occs) if occs else None, "status": status}


def parse_live(doc, keep) -> list[dict]:
    lives = doc.get("VDLives", []) if isinstance(doc, dict) else doc
    return [parse_vd(x) for x in lives if x.get("VDID") in keep]


def live_rows(vds, tok: str, fetch=http) -> list[dict]:
    body = fetch(live_url(vds), None, {"Authorization": "Bearer " + tok})
    return parse_live(json.loads(body), set(vds))
