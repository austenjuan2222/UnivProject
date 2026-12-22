#!/usr/bin/env python3
"""同樣 32 台 VD、同樣更新大小，一輪「下發＋上傳」用 LoRa 和用 5G 各要多久。

⚠ 兩邊都是模擬，沒有實機測試。LoRa 沿用第 76 項（lpwan_multicast_sim.py）；5G 沿用 fiveg_budget.py 的訊息大小，
補上連線往返、掉包重送、斷線與 32 台擠在同一個基地台。

5G 數字來源
- 「台灣一般」速率：2026 上半年三家電信中最低的上傳 27、下載 168 Mbit/s（Opensignal，經電腦王阿達整理）。
- 延遲：美國公路開車實測來回中位數 60～76 ms、最久 2～3 秒（Ghoshal 等，IMC 2023，4G／5G 混合，不是台灣也不是固定設備）。
- 同一篇有約 35% 的時間低於 5 Mbit/s，所以「很差」取更低的 1 Mbit/s（和 fiveg_budget.py 的壅塞情境相同）。
- 掉包率、斷線機率與時間都是假設；「很差」的掉包率取 10%，和 LoRa 模擬相同。

  python scripts/lora_vs_5g.py --seeds 100
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fiveg_budget import DOWNLOAD, UPLOAD  # noqa: E402
from lpwan_multicast_sim import ALL, REGIMES, UP_ALL, multicast, upload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MSS = 1400
TLS_BYTES = 5000   # 每次重新建立 TLS 連線的憑證與標頭（假設值）
RTO_S = 1.0        # RFC 6298 的初始重送等待，之後每次加倍
RETRY_MAX_S = 60.0


@dataclass(frozen=True)
class Net:
    name: str
    up_bps: float
    down_bps: float
    rtt_s: float       # 來回延遲中位數
    rtt_sigma: float   # 對數常態的離散程度
    loss: float        # 每個封包（含重送）掉的機率
    outage: float      # 這一輪開始時剛好斷線的 VD 比例
    outage_s: float    # 斷線平均多久


NETS = {
    "台灣一般": Net("台灣一般", 27e6, 168e6, 0.076, 0.5, 0.01, 0.0, 0.0),
    "很差": Net("很差", 1e6, 1e6, 0.5, 0.8, 0.10, 0.05, 60.0),
}


def exchange_s(nbytes: int, bps: float, n: Net, rng) -> float:
    """一次傳輸：TCP、TLS 1.3 各一趟來回，再送資料等回覆，共三趟；每趟或每個資料封包掉了就等逾時重送。"""
    t = (nbytes + TLS_BYTES) * 8 / bps
    for step in range(3):
        rtt = min(3.0, n.rtt_s * math.exp(n.rtt_sigma * rng.standard_normal()))
        packets = math.ceil(nbytes / MSS) if step == 2 else 1
        wait, alive = 0.0, packets
        rto = max(RTO_S, 2 * rtt)
        while (alive := int(rng.binomial(alive, n.loss))) > 0:
            wait += rto
            rto = min(rto * 2, RETRY_MAX_S)
        t += rtt + wait
    return t


def fiveg_round_s(up: int, down: int, n: Net, n_vd: int = 32, seed: int = 0, shared: bool = True) -> float:
    """32 台先各自下載、都到齊後各自上傳，等最慢的一台。shared：最壞情況，全部擠在同一個基地台平分速率。"""
    rng = np.random.default_rng([seed, 5])
    div = n_vd if shared else 1
    total = 0.0
    off = np.where(rng.random(n_vd) < n.outage, rng.exponential(n.outage_s or 1.0, n_vd), 0.0)
    for size, bps in ((down, n.down_bps), (up, n.up_bps)):
        total += max(off[v] + exchange_s(size, bps / div, n, rng) for v in range(n_vd))
        off = np.zeros(n_vd)
    return total


def lora_round_s(up: int, down: int, rg: str, seed: int = 0, n_vd: int = 32) -> float:
    g = REGIMES[rg]
    d = multicast(down, g["sf"], g["cap"], g["down"], 0.1, n_vd=n_vd, seed=seed, channels=g["channels"], **ALL)["confirmed_s"]
    u = upload(up, g["sf"], g["cap"], g["up"], n_vd=n_vd, seed=seed, mode="fec", channels=g["channels"], **g["ack"], **UP_ALL)["done_s"]
    return d + u


def _run(a):
    kind, up, down, key, seed = a
    return lora_round_s(up, down, key, seed) if kind == "LoRa" else fiveg_round_s(up, down, NETS[key], seed=seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results/lora_vs_5g")
    a = ap.parse_args(argv)
    cases = [("5G", k) for k in NETS] + [("LoRa", k) for k in
             ("台灣 SF9（單頻 10%）", "台灣 SF10（單頻 10%）", "台灣 SF9（1%）", "台灣 SF10（1%）", "EU868 SF12")]
    sizes = {"4 位元": (UPLOAD["4 位元"], DOWNLOAD["4 位元差值"]), "32 位元": (UPLOAD["32 位元"], DOWNLOAD["32 位元"])}
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for bits, (up, down) in sizes.items():
            for kind, key in cases:
                n = a.seeds if bits == "4 位元" or kind == "5G" else max(3, a.seeds // 10)
                x = np.array(list(ex.map(_run, [(kind, up, down, key, s) for s in range(n)], chunksize=2)))
                rows.append({"大小": bits, "方式": kind, "條件": key, "seeds": n, "平均秒": x.mean(), "p5": np.percentile(x, 5),
                             "p95": np.percentile(x, 95), "最久": x.max(), "5分鐘內完成": float((x < 300).mean())})
                r = rows[-1]
                print(f"{bits} | {kind} {key} | {r['平均秒']:.1f} 秒（{r['p5']:.1f}～{r['p95']:.1f}，最久 {r['最久']:.1f}） | 5 分鐘內 {r['5分鐘內完成']:.0%} | n={n}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
