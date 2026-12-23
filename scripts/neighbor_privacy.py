#!/usr/bin/env python3
"""分享相鄰測站車速時加上保護，改善還剩多少（第 77 項；接續第 75 項的 ftx5+nb）。

每台 VD 每 5 分鐘對外只放出一個加過雜訊的值，上下游共用同一個（各抽一次雜訊等於放出兩次，隱私成本加倍）。
收到的一方只能用這個值：趨勢、標準化都從它算，屬於後處理，不增加隱私成本。

  z<倍率>  保護單一車輛。5 分鐘車速是 n 台車的流量加權平均，改掉一台車的車速（裁到 0～120）最多動 120/n，
           所以加標準差 z×120/n 的高斯雜訊；一台車經過 K 站就累計 K 次（vehicle_epsilon）。車流量 n 視為公開。
  jam<ε>   保護整筆讀值。只放出「有沒有 < 60 km/h」，以隨機回應翻轉（每筆 ε；連續 k 筆累計 k×ε）。
  nb／jaminf 是同樣特徵、不加雜訊的上限；nb2c 是第 75 項原本的特徵改掉內插值後的版本。

  python scripts/neighbor_privacy.py --data-dir data/processed_28d_n1_all471 \
      --globals results/weak_spot_v2_n1all/globals --out results/neighbor_privacy_n1all
"""
from __future__ import annotations

from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

from weak_spot_v2 import (GROUPS, STEP, _clients, _train_job, markdown, neighbor_features, neighbors, plan_runs,
                          sample_cols, summarize, vd_series, widen)  # 先載入：它會把 BLAS 設成單緒

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from edge_numpy import predict  # noqa: E402
from evalkit import FED, JAM_KMH, add_options, load_params, make_out, parser, save_report  # noqa: E402
from nationwide_eval import local_finetune  # noqa: E402

VMAX = 120.0
LAGS = 4
Z = [0, 1, 3, 10, 30]
JAM_EPS = [np.inf, 4, 2, 1]
SHARED = ["nb"] + [f"z{z}" for z in Z[1:]] + [f"jam{e}" for e in JAM_EPS] + ["nb2c"]
RAW = ["ft", "ftx5"] + SHARED
METHODS = RAW + [m + "+gate60" for m in RAW]
PAIRS = ([(m, "ftx5") for m in SHARED] + [(m + "+gate60", "ftx5+gate60") for m in SHARED]
         + [(m + "+gate60", "ft+gate60") for m in ["ftx5"] + SHARED])
EVAL_GROUPS = {**GROUPS, "自己沒有補值": lambda d: d["clean"]}


def release_speed(speed: np.ndarray, n: np.ndarray, z: float, rng: np.random.Generator) -> np.ndarray:
    """放出的車速；內插補的值（n 缺）和沒車的時段不放出。"""
    n = np.where(n > 0, n, np.nan)
    return np.clip(speed, 0, VMAX) + rng.normal(size=len(speed)) * z * VMAX / n


def release_jam(speed: np.ndarray, n: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """放出的壅塞旗標 ±1，以 1/(1+e^ε) 的機率翻轉。"""
    bit = np.where(speed < JAM_KMH, 1.0, -1.0) * np.where(rng.random(len(speed)) < 1 / (1 + np.exp(eps)), -1, 1)
    return np.where((n > 0) & ~np.isnan(speed), bit, np.nan)


def shrink(x: np.ndarray, sd: np.ndarray, train) -> np.ndarray:
    """標準化，並依已知的雜訊大小往平均縮（車少、雜訊大的時段少信一點）；平均與變異只用訓練段放出的值估。"""
    ok = ~np.isnan(x[train])
    xt, var = x[train][ok], sd[train][ok] ** 2
    if len(xt) == 0:
        return np.full(len(x), np.nan)
    w = 1 / (var + 100)                                   # 100：車速本身變異的粗估，只影響權重
    m = np.average(xt, weights=w)
    tau2 = max(np.average((xt - m) ** 2 - var, weights=w), 1.0)
    return (x - m) * tau2 / (tau2 + sd ** 2) / np.sqrt(tau2)


def lag_features(times: np.ndarray, series: list[pd.Series | None]) -> np.ndarray:
    """每個鄰居四欄：預測當下已放出的最後 4 筆（沒有的補 0）。"""
    cols = [np.zeros(len(times)) if s is None else s.reindex(pd.DatetimeIndex(times - k * STEP)).to_numpy()
            for s in series for k in range(1, LAGS + 1)]
    return np.nan_to_num(np.stack(cols, 1)).astype(np.float32)


def vehicle_epsilon(z: float, stations: int, delta: float = 1e-7) -> float:
    """一台車經過 K 站（每站落在一筆讀值）後的累計 ε；RDP 換算，是上界。"""
    from privacy import client_level_epsilon              # opacus 載入慢，只有算 ε 時才需要
    return client_level_epsilon(z, stations, delta)


def attack_success(z: float, stations: int) -> float:
    """最壞情況：攻擊者已知其他所有車，只在兩種車速（0 或 120）中猜這台車是哪一種的最高正確率。"""
    return NormalDist().cdf(np.sqrt(stations) / (2 * z))


def _eval_job(args):
    data_dir, fold, seed, part, a = args
    clients = _clients(data_dir, fold, a)
    g = load_params(Path(a.globals) / f"{fold[0]}_s{seed}.npz")
    ids = [d["vdid"] for d in clients]
    nbs = neighbors(ids)

    @lru_cache(None)
    def shared(j):
        """VD j 放出的全部版本；亂數種子只跟 VD 有關，所以上下游收到的是同一份。"""
        if j is None:
            return dict.fromkeys(SHARED)
        df = vd_series(data_dir, ids[j])
        t, v, n = df.index, df["speed"].to_numpy(float), df["volume"].to_numpy(float)
        train = np.asarray(t <= clients[j]["t_train"].max())
        out = {}
        for z in Z:
            x = release_speed(v, n, z, np.random.default_rng([seed, j, 76]))
            out[f"z{z}" if z else "nb"] = shrink(x, z * VMAX / np.where(n > 0, n, np.nan), train)
        for e in JAM_EPS:
            out[f"jam{e}"] = release_jam(v, n, e, np.random.default_rng([seed, j, 77]))
        out["nb2c"] = np.where(np.isnan(n), np.nan, (v - clients[j]["mean"]) / clients[j]["std"])
        return {k: pd.Series(x, t) for k, x in out.items()} | {"real": pd.Series(~np.isnan(n), t)}

    parts = []
    for pid in range(part, len(clients), a.parts):
        d = clients[pid]
        X, Xte, cols = d["X_train"], d["X_test"], sample_cols(d)
        y, tt = cols["y"], cols["time"]

        def tune(p, Xt, epochs):
            return local_finetune(p, Xt, d["y_train"], epochs, a.batch_size, a.ft_lr, np.random.default_rng([seed, pid, 999]))

        real = shared(pid)["real"]
        clean = np.logical_and.reduce([real.reindex(tt - k * STEP, fill_value=False).to_numpy(bool) for k in range(a.lookback + 1)])
        cols |= {"clean": clean, "e_naive": cols["last"] - y}
        preds = {"ft": predict(tune(dict(g), X, a.ft_epochs), Xte), "ftx5": predict(tune(dict(g), X, 5 * a.ft_epochs), Xte)}
        near = [shared(j) for j in nbs[pid]]
        for m in SHARED:
            make = neighbor_features if m == "nb2c" else lag_features
            f_tr, f_te = (make(d[t], [s[m] for s in near]) for t in ("t_train", "t_test"))
            q = tune(widen(g, f_tr.shape[1]), np.concatenate([f_tr, X], 1), 5 * a.ft_epochs)
            preds[m] = predict(q, np.concatenate([f_te, Xte], 1))
        parts.append(pd.DataFrame(cols | {f"e_{m}": (p * d["std"] + d["mean"] - y).astype(np.float32) for m, p in preds.items()}))
    return pd.concat(parts, ignore_index=True).assign(fold=fold[0], seed=seed)


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--globals", help="第 75 項訓練好的全域模型；不給就訓練到 <out>/globals")
    p.add_argument("--out", required=True)
    add_options(p, folds=["main", "w3", "w4"], seeds=[1, 2, 3], workers=8)
    p.set_defaults(ft_epochs=2, ft_lr=0.05, **FED)
    a = p.parse_args(argv)
    out, runs = plan_runs(a)
    with Pool(a.workers) as pool:
        if a.globals is None:
            a.globals = str(make_out(out / "globals"))
            pool.map(_train_job, [(*r, a) for r in runs], chunksize=1)
        df = pd.concat(pool.map(_eval_job, [(*r, i, a) for r in runs for i in range(a.parts)], chunksize=1), ignore_index=True)
    for m in RAW:
        df[f"e_{m}+gate60"] = df[f"e_{m}"].where(df["last"] >= JAM_KMH, df["e_naive"])
    df.to_pickle(out / "errors.pkl")
    summary, pairs = summarize(df, a.seeds, METHODS, PAIRS, EVAL_GROUPS)
    cost = pd.DataFrame([{"z": z, "stations": k, "epsilon": vehicle_epsilon(z, k), "attack_success": attack_success(z, k)}
                         for z in Z[1:] for k in (1, 20, 240, 800)])
    cost.to_csv(out / "vehicle_cost.csv", index=False)
    save_report(out, markdown(summary, pairs, METHODS, "有保護的相鄰測站分享"), vars(a), groups=summary, pairs=pairs)
    print(cost.to_string(), "完成", sep="\n")


if __name__ == "__main__":
    main()
