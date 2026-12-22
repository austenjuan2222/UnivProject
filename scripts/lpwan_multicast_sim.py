#!/usr/bin/env python3
"""LoRa「群播＋FEC 備用包」下發與 32 台上傳的離散事件模擬，和 lpwan_budget.py 的公式逐項對照。

⚠ 這是模擬，不是實地測試：遺失率、成串長度、訊號強弱分布都是假設值，沒有真的 LoRa 裝置或現場量測。
只用 numpy（不需要 simpy／LoRaEnergySim）。第 64 項的 LoRaEnergySim 只模擬 Class A 逐台下行，沒有群播。

規則來源（2026-12-22 查原文）
- 台灣：NCC 低功率射頻器材技術規範 LP0002 5.8.1（920～925 MHz 物聯網器材）。跳頻系統至少 X 個頻道，
  X = 頻寬(MHz)/26×50 無條件進位且 ≥ 10；每個載波頻率在（頻道數 × 0.4 秒）內平均占用 ≤ 0.4 秒。
  沒有寫「工作週期幾 %」，但換算成單一頻率就是 0.4/4 = 10%。戶外峰值輸出 ≤ 0.5 W。
- LoRaWAN 區域參數 RP002-1.0.3／1.0.5：台灣屬 AS923-1，停留時間限制 400 ms，SF11／SF12 不可用；
  每包應用層上限 SF10 11、SF9 53、SF8 125、SF7 242 bytes；摘要表另把 AS923 列為工作週期 < 1%。
- 歐洲 EU868（原公式的假設）：VD 上行 1%；閘道器下行 RX2（869.525 MHz）10%。

  python scripts/lpwan_multicast_sim.py --seeds 100 --out docs/reports/lora_sim_2026-12-22
"""
from __future__ import annotations

import argparse
import csv
import functools
import heapq
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lpwan_budget  # noqa: E402
from lpwan_budget import LORAWAN_OVERHEAD, MAX_PAYLOAD, _insert, multicast_sends, time_on_air_ms, upload_cost  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TW_PAYLOAD = {7: 242, 8: 125, 9: 53, 10: 11}  # AS923、400 ms 限制（RP002 表 AS923 maximum payload size）
SEQ = 2            # FEC 包序號，和第 50 項一致
CAPTURE_DB = 6.0   # 同頻道同 SF 重疊時，比干擾強 6 dB 以上才收得到
POWER_STD_DB = 7.9  # 各 VD 到閘道器的訊號強弱差（和第 64 項 LoRaEnergySim 的陰影標準差相同）
SENSITIVITY = {7: -123.0, 8: -126.0, 9: -129.0, 10: -132.0, 11: -134.5, 12: -137.0}  # Georgiou & Raza, arXiv:1610.04793 表 I
# 都會區 LoRa 實測擬合的路徑損耗（arXiv:2109.07768，德國波恩）：PL = 132.41 + 10×1.58×log10(km)，標準差 9.9 dB
PL_1KM, PL_EXP, PL_STD = 132.41, 1.58, 9.9
EIRP_DBM = 16.0    # AS923 終端預設最大 EIRP
DOWN = {"4 位元": 809 + 64, "32 位元": 6276 + 64}
UP = {"4 位元": 809 + 32, "32 位元": 6276 + 32}
MAX_S = 7 * 86400

_mask = functools.lru_cache(maxsize=None)(lpwan_budget._mask)


def add_packet(basis: dict, i: int, k: int, code: str) -> None:
    """random：第 50 項實作的 GF(2) 固定亂數組合。ideal：任意收到 k 包就能解（例如 Reed–Solomon，專案沒有實作），只當下限。"""
    _insert(basis, _mask(i, k) if code == "random" else 1 << len(basis))


def ncc_hop_channels(band_mhz: float) -> int:
    return max(10, math.ceil(band_mhz / 26 * 50))


def loss_trace(p: np.ndarray, burst: float, n: int, rng) -> np.ndarray:
    """每台 VD 一列、每包一欄，True 是掉包。burst=1 為獨立遺失；>1 用兩態馬可夫鏈（Gilbert），
    平均遺失率仍是 p，但一次平均連掉 burst 包。"""
    p = np.asarray(p, dtype=float)
    u = rng.random((len(p), n))
    if burst <= 1:
        return u < p[:, None]
    out_of_bad = 1 / burst
    into_bad = np.minimum(1.0, p * out_of_bad / np.maximum(1 - p, 1e-9))
    x = np.empty((len(p), n), dtype=bool)
    x[:, 0] = u[:, 0] < p
    for i in range(1, n):
        x[:, i] = np.where(x[:, i - 1], u[:, i] >= out_of_bad, u[:, i] < into_bad)
    return x


def vd_loss(loss: float, n_vd: int, spread: bool, rng) -> np.ndarray:
    """spread：各台遺失率不同，Beta(1, 1/loss − 1)，平均仍是 loss（10% 時 32 台裡最差的約 30% 多）。"""
    if not spread or loss <= 0:
        return np.full(n_vd, loss)
    return np.minimum(rng.beta(1, 1 / loss - 1, n_vd), 0.9)


def received(pkt, others, power) -> bool:
    """同頻道、時間重疊的其他 VD 封包都要比它弱 6 dB 以上。"""
    s, e, v, ch = pkt
    return all(o is pkt or o[3] != ch or o[1] <= s or o[0] >= e or power[v] >= power[o[2]] + CAPTURE_DB for o in others)


def multicast(nbytes: int, sf: int, cap: int, duty: float, loss: float, n_vd: int = 32, seed: int = 0,
              burst: float = 1, spread: bool = False, common: float = 0.0, background_s: float = 0.0,
              report: bool = False, channels: int = 3, report_window_s: float | None = None, code: str = "random") -> dict:
    """閘道器一直送 FEC 包（間隔 = 空中時間 / duty）。
    common：所有 VD 同時掉的機率（外部干擾，從 loss 裡分出來，總平均不變）。
    background_s：每台 VD 平均每隔幾秒送一包 20 bytes 車流資料；VD 在發射時聽不到下行（半雙工）。
    report：VD 解完後送「解完了」（4 bytes），隨機延遲、會碰撞、會掉、閘道器在發射時聽不到；
      沒被收到就在下一個窗口再送。閘道器收齊全部回報才停。沒有 report 時，視為閘道器自動知道何時該停（公式的假設）。"""
    rng = np.random.default_rng([seed, 1])
    unit = cap - SEQ
    k = math.ceil(nbytes / unit)
    toa = time_on_air_ms(cap + LORAWAN_OVERHEAD, sf) / 1000
    gap = toa / duty
    p = vd_loss((loss - common) / (1 - common) if common else loss, n_vd, spread, rng)
    power = rng.normal(0, POWER_STD_DB, n_vd)
    n_max = min(int(MAX_S / gap) + 1, 6 * k + 400)
    lost = loss_trace(p, burst, n_max, rng)
    if common:
        lost |= rng.random(n_max) < common

    uplinks: list = []  # (開始, 結束, VD, 頻道, 是否為回報)
    if background_s:
        t_bg = time_on_air_ms(20 + LORAWAN_OVERHEAD, sf) / 1000
        for v in range(n_vd):
            starts = np.arange(rng.random() * background_s, n_max * gap, background_s)
            starts = starts + rng.random(len(starts)) * background_s * 0.1
            uplinks += [(s, s + t_bg, v, int(rng.integers(channels)), False) for s in starts]
    own = [[u for u in uplinks if u[2] == v] for v in range(n_vd)]
    busy = np.zeros((n_vd, n_max), dtype=bool)
    for v in range(n_vd):
        for s, e, *_ in own[v]:
            a, b = max(0, int((s - toa) // gap)), min(n_max, int(e // gap) + 1)
            for i in range(a, b):
                busy[v, i] |= s < i * gap + toa and e > i * gap

    t_rep = time_on_air_ms(4 + LORAWAN_OVERHEAD, sf) / 1000
    window = report_window_s or max(n_vd * t_rep * 2 / channels, t_rep / 0.01)  # 分散碰撞，也不超過 1% 工作週期
    bases = [{} for _ in range(n_vd)]
    decoded = [None] * n_vd
    reported = [None] * n_vd
    pending: list = []
    reports: list = []
    last = None
    for i in range(n_max):
        t0, t1 = i * gap, i * gap + toa
        # 先處理這一包開始前結束的回報
        while pending and pending[0][1] <= t0:
            r = heapq.heappop(pending)
            v = r[2]
            hit_gw = any(r[0] < j * gap + toa and r[1] > j * gap for j in range(max(0, int((r[0] - toa) // gap)), i + 1))
            near = [u for u in reports + uplinks if u[0] < r[1] and u[1] > r[0] and not (u[2] == v and u[0] == r[0])]
            if not hit_gw and rng.random() >= p[v] and received(r[:4], [u[:4] for u in near], power):
                reported[v] = r[1]
            elif reported[v] is None:
                s = r[1] + rng.random() * window + window / 2
                nr = (s, s + t_rep, v, int(rng.integers(channels)), True)
                reports.append(nr)
                heapq.heappush(pending, nr)
        if report and all(x is not None for x in reported):
            break
        if not report and all(x is not None for x in decoded):
            break
        last = i
        for v in range(n_vd):
            if decoded[v] is None and not lost[v, i] and not busy[v, i]:
                add_packet(bases[v], i, k, code)
                if len(bases[v]) == k:
                    decoded[v] = t1
                    if report:
                        s = t1 + rng.random() * window
                        nr = (s, s + t_rep, v, int(rng.integers(channels)), True)
                        reports.append(nr)
                        heapq.heappush(pending, nr)
    ok = all(x is not None for x in decoded)
    return {"k": k, "packets": last + 1, "toa_s": toa, "decoded_n": sum(x is not None for x in decoded),
            "decoded_s": max(decoded) if ok else None,
            "confirmed_s": max(reported) if report and all(x is not None for x in reported) else None}


def upload(nbytes: int, sf: int, cap: int, duty: float, n_vd: int = 32, loss: float = 0.1, seed: int = 0,
           mode: str = "confirmed", channels: int = 8, rx1: tuple = (0.10, False), rx2: float = 0.10, burst: float = 1, spread: bool = False,
           jitter: float = 0.1, max_s: float = MAX_S, code: str = "random") -> dict:
    """32 台同時上傳，各自受 duty 限制，隨機選頻道（純 ALOHA）。
    blind：每包送一次就算了。confirmed：LoRaWAN 確認封包，沒收到 ACK 就重送同一包。
    fec：先送 k 包再送備用包，閘道器解得回來後回一個 ACK 才停。
    ACK 在上行結束後 1 秒（RX1，同頻道）或 2 秒（RX2，另一個頻率）送出。rx1 = (工作週期, 是否所有頻道共用額度)，
    rx2 = RX2 的工作週期；閘道器只有一個發射機，兩個窗口都排不進去就沒有 ACK；
    閘道器發射時聽不到任何上行。"""
    rng = np.random.default_rng([seed, 2])
    unit = cap - SEQ if mode == "fec" else cap
    k = math.ceil(nbytes / unit)
    size = [unit] * (k - 1) + [nbytes - unit * (k - 1)]
    p = vd_loss(loss, n_vd, spread, rng)
    power = rng.normal(0, POWER_STD_DB, n_vd)
    t_ack = time_on_air_ms(LORAWAN_OVERHEAD, sf) / 1000
    bad = np.array([rng.random() < x for x in p])  # 成串遺失的目前狀態

    def channel_loss(v):
        if burst <= 1:
            return rng.random() < p[v]
        stay = rng.random() >= 1 / burst if bad[v] else rng.random() < p[v] / burst / max(1 - p[v], 1e-9)
        bad[v] = stay
        return stay

    def toa(i):
        b = cap if mode == "fec" else size[i]
        return time_on_air_ms(b + LORAWAN_OVERHEAD, sf) / 1000

    idx, sent = [0] * n_vd, 0
    got = [set() for _ in range(n_vd)]
    basis = [{} for _ in range(n_vd)]
    data_done, vd_done = [None] * n_vd, [None] * n_vd
    gw_tx: list = []
    gw_free: dict = {}
    recent: list = []
    ev = []
    for v in range(n_vd):
        heapq.heappush(ev, (rng.random() * toa(0) / duty if n_vd > 1 else 0.0, 0, v, None))
    lost_collision = lost_gw = heard = 0
    while ev:
        t, kind, v, pkt = heapq.heappop(ev)
        if t > max_s:
            break
        if kind == 0:  # 開始發射
            d = toa(idx[v])
            pkt = (t, t + d, v, int(rng.integers(channels)))
            recent.append(pkt)
            sent += 1
            heapq.heappush(ev, (t + d, 1, v, pkt))
            continue
        # 發射結束：判斷閘道器有沒有收到
        s, e, _, ch = pkt
        recent = [o for o in recent if o[1] > t - 10]
        i = idx[v]
        deaf = any(a < e and b > s for a, b in gw_tx[-8:])
        coll = not received(pkt, recent, power)
        ok = not deaf and not coll and not channel_loss(v)
        lost_gw += deaf
        lost_collision += coll and not deaf
        heard += ok
        acked = False
        if ok:
            if mode == "fec":
                if len(basis[v]) < k:
                    add_packet(basis[v], i, k, code)
                full = len(basis[v]) == k
            else:
                got[v].add(i)
                full = len(got[v]) == k
            if full and data_done[v] is None:
                data_done[v] = e
            if mode == "confirmed" or (mode == "fec" and full):
                for delay, slot, dc in ((1.0, "rx1" if rx1[1] else ch, rx1[0]), (2.0, "rx2", rx2)):
                    a = e + delay
                    if a >= gw_free.get(slot, 0.0) and all(a >= b or a + t_ack <= x for x, b in gw_tx[-8:]):
                        gw_tx.append((a, a + t_ack))
                        gw_free[slot] = a + t_ack / dc
                        acked = not channel_loss(v)
                        break
        if mode == "confirmed":
            idx[v] += acked
        else:
            idx[v] += 1
        finished = idx[v] >= k if mode in ("blind", "confirmed") else acked
        if finished:
            vd_done[v] = e
            continue
        gap = max((e - s) / duty, (e - s) + (0 if mode == "blind" else 2.0 + t_ack))
        heapq.heappush(ev, (s + gap * (1 + jitter * rng.random()), 0, v, None))
    done = [x for x in data_done if x is not None]
    return {"k": k, "sent": sent, "complete": len(done), "done_s": max(done) if len(done) == n_vd else None,
            "stop_s": max(vd_done) if all(x is not None for x in vd_done) else None,
            "collision_rate": lost_collision / max(sent, 1), "gw_busy_rate": lost_gw / max(sent, 1)}


def radius_km(sf: int, outage: float = 0.10) -> float:
    """距離多遠時仍有 1−outage 的地點訊號高於靈敏度（都會區實測路徑損耗）。"""
    from statistics import NormalDist
    allowed = EIRP_DBM - SENSITIVITY[sf] - PL_STD * NormalDist().inv_cdf(1 - outage)
    return 10 ** ((allowed - PL_1KM) / (10 * PL_EXP))


def gateway_groups(km: list, radius: float) -> list:
    """沿著國道一維貪婪覆蓋：最少要幾台閘道器，每台各管幾台 VD。"""
    groups, start = [], None
    for x in sorted(km):
        if start is None or x > start + 2 * radius:
            groups.append(0)
            start = x
        groups[-1] += 1
    return groups


def project_vd_km() -> list:
    """主實驗 32 台 VD（國道 1 號北向）的里程，從預測網站的模型檔讀編號。"""
    s = (ROOT / "web-vercel/api/_lib/model_bundle.json").read_text(encoding="utf-8")
    return sorted({float(x) for x in re.findall(r"VD-N1-N-([\d.]+)-", s)})


# ---------- 對照表 ----------
LADDER = [
    ("公式的假設：獨立掉包、自動知道何時停", {}),
    ("＋掉包成串（平均連掉 5 包）", dict(burst=5)),
    ("＋各台遺失率不同（平均仍 10%）", dict(spread=True)),
    ("＋一半的掉包是全體同時掉", dict(common=0.05)),
    ("＋VD 同時在上傳車流資料（每 5 分鐘一包）", dict(background_s=300)),
    ("＋VD 要回報「解完了」，會碰撞、會掉", dict(report=True)),
    ("以上全部", dict(burst=5, spread=True, common=0.05, background_s=300, report=True)),
]
ALL = LADDER[-1][1]
UP_LADDER = [
    ("只加碰撞與確認（不掉包）", dict(loss=0.0)),
    ("＋獨立掉包 10%", dict(loss=0.1)),
    ("＋成串、各台不同（平均仍 10%）", dict(loss=0.1, burst=5, spread=True)),
]
UP_ALL = UP_LADDER[-1][1]


def regime(sf, cap, down, up, channels, rx1, rx2):
    return dict(sf=sf, cap=cap, down=down, up=up, channels=channels, ack=dict(rx1=rx1, rx2=rx2))


# 台灣「單頻 10%」：NCC 規則換算，閘道器 ACK 每個頻道各自計算；「1%」：LoRaWAN 摘要表的 AS923 數字，保守地套用到所有設備
REGIMES = {
    "EU868 SF12": regime(12, MAX_PAYLOAD[12], 0.10, 0.01, 3, (0.01, True), 0.10),
    "EU868 SF7": regime(7, MAX_PAYLOAD[7], 0.10, 0.01, 3, (0.01, True), 0.10),
    **{f"台灣 SF{s}（單頻 10%）": regime(s, TW_PAYLOAD[s], 0.10, 0.10, 8, (0.10, False), 0.10) for s in (10, 9, 8, 7)},
    **{f"台灣 SF{s}（1%）": regime(s, TW_PAYLOAD[s], 0.01, 0.01, 8, (0.01, True), 0.01) for s in (10, 9, 8, 7)},
}


def formula_down_s(nbytes: int, sf: int, cap: int, duty: float, loss: float, n_vd: int = 32) -> float:
    """第 50 項的公式：20 個種子的平均包數 × 每包空中時間 ÷ 工作週期。"""
    k = math.ceil(nbytes / (cap - SEQ))
    n = np.mean([multicast_sends(k, n_vd, loss, seed=s) for s in range(20)])
    return float(n) * time_on_air_ms(cap + LORAWAN_OVERHEAD, sf) / 1000 / duty


def formula_up_s(nbytes: int, sf: int, cap: int, duty: float) -> float:
    if MAX_PAYLOAD.get(sf) == cap:
        return upload_cost(nbytes, sf)[1] / 1000 / duty
    full, last = divmod(nbytes, cap)
    t = full * time_on_air_ms(cap + LORAWAN_OVERHEAD, sf) + (time_on_air_ms(last + LORAWAN_OVERHEAD, sf) if last else 0)
    return t / 1000 / duty


def split_round_s(groups: list, rg: str, seed: int) -> float | None:
    """VD 分給多台閘道器、各自同時做 4 位元下發再上傳，等最慢的一台（沒算閘道器之間的干擾）。"""
    g, out = REGIMES[rg], []
    for i, n in enumerate(groups):
        s = seed * 1000 + i
        d = multicast(873, g["sf"], g["cap"], g["down"], 0.1, n_vd=n, seed=s, channels=g["channels"], **ALL)["confirmed_s"]
        u = upload(841, g["sf"], g["cap"], g["up"], n_vd=n, seed=s, mode="fec", channels=g["channels"], **g["ack"], **UP_ALL)["done_s"]
        if d is None or u is None:
            return None
        out.append(d + u)
    return max(out)


def _job(a):
    fn, args, kw = a
    return {"down": multicast, "up": upload}[fn](*args, **kw)


def summarize(vals: list) -> dict:
    x = np.array([v for v in vals if v is not None], dtype=float)
    if not len(x):
        return {"n_ok": 0}
    return {"n_ok": len(x), "mean": x.mean(), "p5": np.percentile(x, 5), "p95": np.percentile(x, 95), "max": x.max()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results/lora_sim")
    a = ap.parse_args(argv)
    rows, jobs = [], []

    def add(table, name, fn, args, kw, formula, key, seeds):
        rows.append({"table": table, "case": name, "formula_s": formula, "key": key})
        jobs.append([(fn, args, dict(kw, seed=s)) for s in range(seeds)])

    down_seeds, up_seeds = a.seeds, max(3, a.seeds // 4)  # 上傳逐包確認的事件數多很多
    for rg in ("EU868 SF12", "台灣 SF9（單頻 10%）"):  # A：下發，逐項加上現實條件
        g = REGIMES[rg]
        f = formula_down_s(873, g["sf"], g["cap"], g["down"], 0.1)
        for name, kw in LADDER:
            add("A 下發逐項", f"{rg}｜{name}", "down", (873, g["sf"], g["cap"], g["down"], 0.1), dict(kw, channels=g["channels"]),
                f, "confirmed_s" if kw.get("report") else "decoded_s", down_seeds)
    for bits, nb in DOWN.items():  # B：下發，各規則 × SF × 遺失率，全部條件
        for rg, g in REGIMES.items():
            for loss in ((0.05, 0.1, 0.2) if bits == "4 位元" else (0.1,)):
                add("B 下發全部條件", f"{bits}｜{rg}｜遺失 {loss:.0%}", "down", (nb, g["sf"], g["cap"], g["down"], loss),
                    dict(ALL, common=loss / 2, channels=g["channels"]),
                    formula_down_s(nb, g["sf"], g["cap"], g["down"], loss), "confirmed_s",
                    down_seeds if bits == "4 位元" else up_seeds)
    for rg in ("EU868 SF7", "EU868 SF12", "台灣 SF9（單頻 10%）"):  # C：上傳，逐項
        g = REGIMES[rg]
        for name, kw in UP_LADDER:
            add("C 上傳逐項", f"{rg}｜{name}", "up", (841, g["sf"], g["cap"], g["up"]),
                dict(kw, mode="fec", channels=g["channels"], **g["ack"]),
                formula_up_s(841, g["sf"], g["cap"], g["up"]), "done_s", down_seeds)
    for bits, nb in UP.items():  # D：上傳，三種確認方式
        for rg, g in REGIMES.items():
            for mode in ("blind", "confirmed", "fec"):
                if bits == "32 位元" and mode == "confirmed":
                    continue
                add("D 上傳全部條件", f"{bits}｜{rg}｜{mode}", "up", (nb, g["sf"], g["cap"], g["up"]),
                    dict(UP_ALL, mode=mode, channels=g["channels"], **g["ack"]),
                    formula_up_s(nb, g["sf"], g["cap"], g["up"]), "done_s", up_seeds)
    for rg, g in REGIMES.items():  # E：換成理想的備用包編碼，其餘條件和 B／D 的 4 位元 10% 相同
        if g["down"] == 0.01:
            continue
        add("E 理想備用包", f"下發｜{rg}", "down", (873, g["sf"], g["cap"], g["down"], 0.1),
            dict(ALL, channels=g["channels"], code="ideal"), formula_down_s(873, g["sf"], g["cap"], g["down"], 0.1), "confirmed_s", down_seeds)
        add("E 理想備用包", f"上傳｜{rg}", "up", (841, g["sf"], g["cap"], g["up"]),
            dict(UP_ALL, mode="fec", channels=g["channels"], code="ideal", **g["ack"]),
            formula_up_s(841, g["sf"], g["cap"], g["up"]), "done_s", up_seeds)
    with ProcessPoolExecutor(a.workers) as ex:
        flat = list(ex.map(_job, [j for g in jobs for j in g], chunksize=8))
    raw = []
    pos = 0
    for r, job in zip(rows, jobs):
        g = flat[pos:pos + len(job)]
        pos += len(job)
        r["seeds"] = len(job)
        raw += [{"case": r["case"], "table": r["table"], "seed": s, **x} for s, x in enumerate(g)]
        r.update(summarize([x[r["key"]] for x in g]))
        r["ratio"] = r["mean"] / r["formula_s"] if r["n_ok"] else None
        r["packets"] = float(np.mean([x.get("packets", x.get("sent")) for x in g]))
        for q in ("complete", "collision_rate", "gw_busy_rate"):
            if q in g[0]:
                r[q] = float(np.mean([x[q] for x in g]))
    a.out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    (a.out / "raw.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        x = f"{r['mean'] / 60:.1f}（{r['p5'] / 60:.1f}～{r['p95'] / 60:.1f}）分 ×{r['ratio']:.2f}" if r["n_ok"] else "做不完"
        extra = f" 完成 {r['complete']:.1f}/32 碰撞 {r['collision_rate']:.0%} 閘道器忙 {r['gw_busy_rate']:.0%}" if "complete" in r else ""
        print(f"{r['table']} | {r['case']} | 公式 {r['formula_s'] / 60:.1f} 分 | 模擬 {x} | {r['n_ok']}/{r['seeds']} | 包數 {r['packets']:.1f}{extra}")
    print("\n| 每台半徑 | 閘道器 | 單台最多管 | 規則 | 下發＋上傳（fec）全部做完，平均（5～95%） |\n|---|---|---|---|---|")
    km = project_vd_km()
    for r_km in (2, 5, 10, 15):
        gr = gateway_groups(km, r_km)
        for rg in ("台灣 SF10（單頻 10%）", "台灣 SF9（單頻 10%）", "台灣 SF9（1%）"):
            x = summarize([split_round_s(gr, rg, s) for s in range(up_seeds)])
            print(f"| {r_km} km | {len(gr)} | {max(gr)} | {rg} | {x['mean'] / 60:.1f}（{x['p5'] / 60:.1f}～{x['p95'] / 60:.1f}）分 |")
    print(f"\n32 台 VD 里程 {km[0]}～{km[-1]} km")
    for sf in (7, 8, 9, 10, 12):
        g = gateway_groups(km, radius_km(sf))
        print(f"SF{sf} 估計半徑 {radius_km(sf):.1f} km → {len(g)} 台閘道器，單台最多管 {max(g)} 台")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
