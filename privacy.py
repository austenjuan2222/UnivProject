"""跨輪次累計 DP-SGD 隱私預算 ε。

問題：Flower 每輪都重新建立 ClientApp/PrivacyEngine，Opacus accountant 會歸零，
`privacy_engine.get_epsilon()` 只反映「這一輪」。

做法：每輪結束把（σ, q, 步數）附加到 client 的 `context.state`，
每次用全部歷史重算 RDP 總和再轉成 (ε, δ)。公式與 Opacus `RDPAccountant`
完全相同（同一組 orders、同一個 `compute_rdp` / `get_privacy_spent`）。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Optional

import numpy as np
from opacus.accountants.analysis import rdp as rdp_analysis

# 與 opacus.accountants.RDPAccountant.DEFAULT_ALPHAS 相同
ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


@lru_cache(maxsize=None)
def _rdp_per_step(q: float, sigma: float) -> np.ndarray:
    """一步的 RDP；多步就是乘上步數（compute_rdp 自己也是這樣算），所以每組 (q, σ) 只要算一次。"""
    rdp = np.asarray(rdp_analysis.compute_rdp(q=q, noise_multiplier=sigma, steps=1, orders=ORDERS))
    rdp.setflags(write=False)
    return rdp


def compute_epsilon(history: Iterable[tuple[float, float, int]], delta: float) -> float:
    """history = [(noise_multiplier σ, sample_rate q, steps), ...]。"""
    total = np.zeros(len(ORDERS))
    any_steps = False
    for sigma, q, steps in history:
        if steps <= 0:
            continue
        any_steps = True
        total = total + _rdp_per_step(float(q), float(sigma)) * int(steps)
    if not any_steps:
        return 0.0
    eps, _ = rdp_analysis.get_privacy_spent(orders=ORDERS, rdp=total, delta=delta)
    return float(eps)


def append_history(history: Optional[dict], sigma: float, q: float, steps: int) -> dict:
    """在 {"sigma": [...], "q": [...], "steps": [...]} 附加一筆；設定相同就累加步數。"""
    h = {"sigma": [], "q": [], "steps": []} if history is None else {
        k: list(history[k]) for k in ("sigma", "q", "steps")
    }
    for i, (s, qq) in enumerate(zip(h["sigma"], h["q"])):
        if s == sigma and qq == q:
            h["steps"][i] += int(steps)
            return h
    h["sigma"].append(float(sigma))
    h["q"].append(float(q))
    h["steps"].append(int(steps))
    return h


def history_tuples(history: Optional[dict]) -> list[tuple[float, float, int]]:
    if history is None:
        return []
    return list(zip(history["sigma"], history["q"], history["steps"]))


def client_level_epsilon(noise_multiplier: float, rounds: int, delta: float,
                         sample_rate: float = 1.0) -> float:
    """client-level DP-FedAvg（更新量裁剪後在伺服器加噪）的累計 ε。

    每輪是一次取樣率 q 的高斯機制，共 rounds 次；q=1 為每輪全部 client 參與。
    q<1 時以 Poisson 取樣的 RDP 公式計算（取樣放大）；Flower 實際是每輪固定抽 m 個 client，
    這是文獻（McMahan et al. 2018）常用的近似。noise_multiplier<=0 時沒有保證（∞）。
    """
    if noise_multiplier <= 0:
        return float("inf")
    return compute_epsilon([(noise_multiplier, sample_rate, rounds)], delta)
