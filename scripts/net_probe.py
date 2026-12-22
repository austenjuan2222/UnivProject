#!/usr/bin/env python3
"""實測：經真的網路（例如手機 5G 熱點）傳一輪「下發＋上傳」要多久，補第 78 項沒有的實測。

只傳亂數位元組，大小和真的模型更新一樣；不含車流資料、模型或金鑰。只用 Python 內建套件。

伺服器端（桌機）：  python scripts/net_probe.py serve
                    cloudflared tunnel --url http://127.0.0.1:8099        （會給一個 https 網址）
VD 端（筆電，連手機熱點）：
                    python scripts/net_probe.py run --url https://xxx.trycloudflare.com --label 5G-家裡 --rounds 20
看結果：            python scripts/net_probe.py show results/net_probe.csv

一輪＝n 台 VD（執行緒）同時各自開新連線下載，都到齊後再同時上傳，等最慢的一台；和 lora_vs_5g.py 的定義相同。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SIZES = {"4bit": (841, 873), "32bit": (6308, 6340)}  # (上傳, 下發) bytes，同 fiveg_budget.UPLOAD／DOWNLOAD
MAX_BYTES = 10_000


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *a):
        pass

    def _reply(self, code: int, body: bytes = b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        n = self.path.removeprefix("/down/")
        if not (n.isascii() and n.isdigit() and len(n) < 6 and int(n) <= MAX_BYTES):
            return self._reply(404)
        self._reply(200, os.urandom(int(n)))

    def do_POST(self):
        n = self.headers.get("Content-Length", "")
        if self.path != "/up" or not (n.isascii() and n.isdigit() and len(n) < 6 and int(n) <= MAX_BYTES):
            self.close_connection = True
            return self._reply(400)
        got = len(self.rfile.read(int(n)))
        self._reply(200, str(got).encode())


def exchange(url: str, up: int | None, down: int | None, timeout: float) -> float | None:
    """開一條新連線，下載 down bytes 或上傳 up bytes；回傳秒數，失敗回 None。"""
    u = urlsplit(url)
    conn = (HTTPSConnection if u.scheme == "https" else HTTPConnection)(u.netloc, timeout=timeout)
    t = time.perf_counter()
    try:
        if down is not None:
            conn.request("GET", f"/down/{down}")
            r = conn.getresponse()
            ok = r.status == 200 and len(r.read()) == down
        else:
            conn.request("POST", "/up", os.urandom(up))
            r = conn.getresponse()
            ok = r.status == 200 and r.read() == str(up).encode()
        return time.perf_counter() - t if ok else None
    except OSError:
        return None
    except Exception as e:  # http.client 的協定錯誤也算這次傳輸失敗
        print("傳輸失敗：", type(e).__name__)
        return None
    finally:
        conn.close()


def run_round(url: str, bits: str, n_vd: int, timeout: float) -> dict:
    up, down = SIZES[bits]
    with ThreadPoolExecutor(n_vd) as ex:
        d = list(ex.map(lambda _: exchange(url, None, down, timeout), range(n_vd)))
        u = list(ex.map(lambda _: exchange(url, up, None, timeout), range(n_vd)))
    fail = sum(x is None for x in d + u)
    dm, um = max((x for x in d if x is not None), default=None), max((x for x in u if x is not None), default=None)
    return {"down_s": dm, "up_s": um, "total_s": dm + um if not fail else None, "failed": fail}


FIELDS = ["time", "label", "bits", "n_vd", "round", "down_s", "up_s", "total_s", "failed"]


def show(path: Path) -> str:
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = ["| 地點／網路 | 大小 | 台數 | 輪數 | 一輪中位數 | 最久 | 有傳輸失敗的輪數 |", "|---|---|---|---|---|---|---|"]
    for k in dict.fromkeys((r["label"], r["bits"], r["n_vd"]) for r in rows):
        g = [r for r in rows if (r["label"], r["bits"], r["n_vd"]) == k]
        x = [float(r["total_s"]) for r in g if r["total_s"]]
        med, mx = (f"{statistics.median(x):.2f} 秒", f"{max(x):.2f} 秒") if x else ("–", "–")
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {med} | {mx} | {len(g) - len(x)} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8099)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--label", required=True, help="這次的地點與網路，例如 5G-家裡、4G-國道休息站")
    r.add_argument("--rounds", type=int, default=20)
    r.add_argument("--vds", type=int, default=32)
    r.add_argument("--pause", type=float, default=2.0)
    r.add_argument("--timeout", type=float, default=60.0)
    r.add_argument("--out", type=Path, default=Path("results/net_probe.csv"))
    w = sub.add_parser("show")
    w.add_argument("csv", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        print(f"伺服器在 http://127.0.0.1:{a.port}（只聽本機；Ctrl+C 停止）", flush=True)
        try:
            Server(("127.0.0.1", a.port), Handler).serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "show":
        print(show(a.csv))
        return 0
    if exchange(a.url, None, 100, a.timeout) is None:
        print("連不上伺服器：確認桌機的 serve 和 cloudflared 都開著，網址有沒有貼錯。")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new = not a.out.exists()
    with open(a.out, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        wr = csv.DictWriter(f, FIELDS)
        if new:
            wr.writeheader()
        for bits in SIZES:
            for i in range(a.rounds):
                x = run_round(a.url, bits, a.vds, a.timeout)
                wr.writerow({"time": dt.datetime.now().isoformat(timespec="seconds"), "label": a.label, "bits": bits,
                             "n_vd": a.vds, "round": i + 1, **{k: "" if v is None else (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}})
                f.flush()
                print(f"{bits} 第 {i + 1}/{a.rounds} 輪：" + (f"{x['total_s']:.2f} 秒" if x["total_s"] else f"{x['failed']} 次傳輸失敗"), flush=True)
                time.sleep(a.pause)
    print("\n" + show(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
