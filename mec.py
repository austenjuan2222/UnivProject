"""5G MEC（行動邊緣運算）兩層聚合：VD → MEC → 雲端（只依賴 numpy 與 secagg 的遮罩函式）。

部署想像（對應報告 5.3 節「與 5G 行動通訊的關聯與應用」）：
- 每台 VD 經 5G mMTC 切片把更新傳到就近的 MEC 伺服器（基地台旁），MEC 先聚合轄區內的 VD；
- 每台 MEC 再把「一份」聚合結果經回程網路（backhaul）傳到雲端，雲端合併成新全域模型。

為什麼要兩層：
1. 回程流量：雲端每輪收到的份數從 VD 數（32）降到 MEC 數（2～4）。
2. 防禦不必二選一：Multi-Krum、參考 VD 檢查都要看到「個別更新」，安全聚合卻只讓伺服器看到加總。
   兩層時可以 MEC 層看個別 VD 更新做 Multi-Krum（MEC 屬於路段營運方的可信邊緣），
   MEC → 雲端改用安全聚合，雲端只看得到所有 MEC 的加總，看不到任何一個路段的模型。
3. 數學性質：兩層都用「依樣本數加權」的 FedAvg 時，結果和單層 FedAvg 完全相同（見 tests/test_mec.py），
   所以沒有攻擊、沒有防禦時準確度不會變，差別只在流量與防禦能放在哪一層。

record-level DP-SGD 在 VD 端完成，之後的聚合都是後處理，兩層架構不改變各 VD 的 ε。
"""
from __future__ import annotations

import re

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from secagg import FRAC_BITS, count_clipped, mask_update, unmask_sum

_DIR = re.compile(r"-([NS])-")
_ROAD = re.compile(r"^VD-([^-]+)-")
_KM = re.compile(r"-[NS]-(\d+(?:\.\d+)?)")


def vd_road(vdid: str) -> str:
    """VDID 裡的國道編號（N1、N3、N1H…）；看不出來回傳空字串。里程只有在同一條國道上才能比較。"""
    m = _ROAD.match(vdid)
    return m.group(1) if m else ""


def vd_direction(vdid: str) -> str:
    """VDID（例如 VD-N1-S-23.010-M-LOOP）裡的行車方向 N／S；看不出來回傳空字串。"""
    m = _DIR.search(vdid)
    return m.group(1) if m else ""


def vd_km(vdid: str) -> float:
    m = _KM.search(vdid)
    return float(m.group(1)) if m else float("inf")


def assign_mec(vdids: list[str], mode: str) -> list[list[int]]:
    """把 VD（依 manifest 順序的編號）分給 MEC。

    mode：
    - "none"：不分層，全部一組（等於單層聯邦學習）；
    - "direction"：每條國道的北向、南向各一台 MEC（同方向的路段通常屬於同一個營運轄區）；
    - "size:K"：每條國道各自依（方向, 里程）排序，再每 K 台相鄰 VD 一台 MEC（模擬沿線每隔幾公里一座基地台）。
    不同國道不會分在同一組；只有一條國道時，分組和以前完全相同。
    """
    idx = list(range(len(vdids)))
    if mode == "none":
        return [idx]
    order = sorted(idx, key=lambda i: (vd_road(vdids[i]), vd_direction(vdids[i]), vd_km(vdids[i]), i))
    if mode == "direction":
        groups: dict[tuple[str, str], list[int]] = {}
        for i in order:
            groups.setdefault((vd_road(vdids[i]), vd_direction(vdids[i]) or "?"), []).append(i)
        return [g for _, g in sorted(groups.items())]
    if mode.startswith("size:"):
        k = int(mode.split(":", 1)[1])
        if k < 1:
            raise ValueError(f"MEC 每組至少 1 台 VD，收到 {k}")
        roads: dict[str, list[int]] = {}
        for i in order:
            roads.setdefault(vd_road(vdids[i]), []).append(i)
        return [g[s:s + k] for g in roads.values() for s in range(0, len(g), k)]
    raise ValueError(f"未知的 MEC 分組方式：{mode}（可用 none、direction、size:K）")


# ---- 單層聚合（扁平向量，形狀 (n, d)）----

def fedavg(U: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    return (np.asarray(U, dtype=np.float64) * w[:, None]).sum(0) / w.sum()


def median(U: np.ndarray) -> np.ndarray:
    return np.median(np.asarray(U, dtype=np.float64), axis=0)


def krum_need(f: int) -> int:
    return 2 * f + 3


def multikrum(U: np.ndarray, w: np.ndarray, f: int, m: int = 0) -> tuple[np.ndarray, list[int]]:
    """Multi-Krum（Blanchard et al. 2017）：每份算它和最近 n−f−2 份的距離平方和，挑分數最小的 m 份（預設 n−f）
    依樣本數加權平均。和 Flower 的 MultiKrum 同一個定義。回傳（聚合結果, 被選中的列索引）。"""
    U = np.asarray(U, dtype=np.float64)
    n = len(U)
    if n < krum_need(f):
        raise ValueError(f"Multi-Krum 假設 f={f} 時至少要 {krum_need(f)} 份更新，只有 {n}")
    d2 = ((U[:, None, :] - U[None, :, :]) ** 2).sum(-1)
    k = n - f - 2
    scores = np.array([np.sort(np.delete(d2[i], i))[:k].sum() for i in range(n)])
    m = m or n - f
    sel = sorted(np.argsort(scores, kind="stable")[:m].tolist())
    return fedavg(U[sel], np.asarray(w)[sel]), sel


def group_f(n: int, f: int) -> int:
    """一台 MEC 只看得到轄區內 n 份更新，Multi-Krum 能假設的被入侵台數上限是 (n−3)//2。"""
    return max(0, min(f, (n - 3) // 2))


def cap_norms(U: np.ndarray, cap: float) -> tuple[np.ndarray, int]:
    """把長度超過「本組中位數 × cap」的更新縮回這個長度（方向不變），回傳（新更新, 被縮的份數）。
    MEC 轄區太小、Multi-Krum 能假設的 f 不夠時，漏網的惡意更新至多和誠實更新一樣長，傷害有上限。"""
    U = np.asarray(U, dtype=np.float64)
    if cap <= 0 or len(U) == 0:
        return U, 0
    if cap < 1:
        raise ValueError(f"norm cap 要 ≥ 1（中位數的倍數），收到 {cap}")
    norms = np.linalg.norm(U, axis=1)
    limit = cap * float(np.median(norms))
    over = norms > limit
    scale = np.where(over, limit / np.maximum(norms, 1e-12), 1.0)
    return U * scale[:, None], int(over.sum())


def aggregate_group(U: np.ndarray, w: np.ndarray, how: str, f: int = 0,
                    norm_cap: float = 0.0) -> tuple[np.ndarray, list[int]]:
    """回傳（聚合結果, 被採用的列索引）。norm_cap > 0 時先做長度上限再聚合。"""
    U, _ = cap_norms(U, norm_cap)
    if how == "fedavg":
        return fedavg(U, w), list(range(len(U)))
    if how == "median":
        return median(U), list(range(len(U)))
    if how == "multikrum":
        if len(U) < krum_need(0):  # 斷線後只剩 1～2 台：Multi-Krum 無法定義，改用平均（norm_cap 仍有效）
            return fedavg(U, w), list(range(len(U)))
        return multikrum(U, w, f)
    raise ValueError(f"未知的聚合方式：{how}（可用 fedavg、median、multikrum）")


# ---- MEC → 雲端：安全聚合（成對遮罩，雲端只看得到加總）----

def secure_cloud_average(mec_vecs: list[np.ndarray], mec_weights: list[float], rnd: int, run: int = 0,
                         frac_bits: int = FRAC_BITS) -> tuple[np.ndarray, list[dict], int]:
    """每台 MEC 上傳「樣本數 × 聚合更新 ＋ 和其他 MEC 的成對遮罩」（Z_{2^32} 定點數），雲端加總後遮罩互相抵銷，
    只還原出加權平均。回傳（加權平均, 雲端實際收到的遮罩後上傳, 被截到定點上限的值個數）。

    MEC 的 X25519 金鑰在這裡臨時產生（模擬每台 MEC 有自己的金鑰對）；實際部署由營運方簽發。
    """
    n = len(mec_vecs)
    keys = [X25519PrivateKey.generate() for _ in range(n)]
    pubs = {i: k.public_key() for i, k in enumerate(keys)}
    masked, clipped = [], 0
    for i, (v, wt) in enumerate(zip(mec_vecs, mec_weights)):
        upd = {"delta": np.asarray(v, dtype=np.float64)}
        clipped += count_clipped(upd, wt, n, frac_bits=frac_bits)
        masked.append(mask_update(upd, wt, i, range(n), keys[i], pubs, rnd, run, frac_bits=frac_bits))
    avg = unmask_sum(masked, float(sum(mec_weights)), frac_bits=frac_bits, bits=32)["delta"]
    return avg, masked, clipped


def hierarchical_round(U: np.ndarray, w: np.ndarray, groups: list[list[int]], mec_agg: str = "fedavg",
                       f: int = 0, cloud: str = "fedavg", rnd: int = 0, run: int = 0,
                       norm_cap: float = 0.0) -> tuple[np.ndarray, dict]:
    """一輪兩層聚合。U：每台 VD 的更新量（相對全域模型，形狀 (n_vd, d)），w：樣本數。

    groups 只放本輪有回應的 VD（空的組＝這台 MEC 本輪掉線，直接略過）。
    MEC 層用 mec_agg（Multi-Krum 的 f 依組大小自動降到可行值；norm_cap > 0 時先限制每份更新的長度）；雲端依「每台 MEC 被採用 VD 的樣本數」加權，
    cloud="fedavg" 明文合併，cloud="secagg" 用成對遮罩，雲端只看得到加總。
    回傳（全域更新量, 資訊：各 MEC 採用的 VD、實際用的 f、雲端收到幾份、定點截斷數）。
    """
    U = np.asarray(U, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    groups = [list(g) for g in groups if len(g)]
    if not groups:
        raise ValueError("本輪沒有任何 MEC 回應")
    vecs, weights, used, fs = [], [], [], []
    for g in groups:
        fg = group_f(len(g), f) if mec_agg == "multikrum" else 0
        v, sel = aggregate_group(U[g], w[g], mec_agg, fg, norm_cap)
        vecs.append(v)
        used.append([g[s] for s in sel])
        weights.append(float(w[[g[s] for s in sel]].sum()))
        fs.append(fg)
    clipped = 0
    if cloud == "secagg" and len(groups) > 1:
        out, _, clipped = secure_cloud_average(vecs, weights, rnd, run)
    elif cloud in ("fedavg", "secagg"):
        out = fedavg(np.stack(vecs), np.asarray(weights))
    else:
        raise ValueError(f"未知的雲端合併方式：{cloud}（可用 fedavg、secagg）")
    small = sum(1 for g in groups if mec_agg == "multikrum" and len(g) < krum_need(0))
    return out, {"used": used, "f_per_mec": fs, "cloud_uploads": len(groups), "secagg_clipped": clipped,
                 "fallback_groups": small}


def backhaul(n_vd: int, groups: list[list[int]], n_params: int, bytes_per_value: int = 4) -> dict:
    """每輪雲端收到的上傳份數與位元組（單層：每台 VD 一份；兩層：每台 MEC 一份）。
    VD → MEC 這段走 5G 無線接取網路，留在基地台附近，不進回程網路。"""
    flat = n_vd * n_params * bytes_per_value
    hier = len(groups) * n_params * bytes_per_value
    return {"flat_uploads": n_vd, "mec_uploads": len(groups), "flat_bytes": flat, "mec_bytes": hier,
            "reduction": 1 - hier / flat if flat else 0.0}
