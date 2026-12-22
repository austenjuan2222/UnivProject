#!/usr/bin/env python3
"""伺服器（或偷聽的人）能從 VD 上傳的調整量看出什麼？有加和沒加差分隱私各試一次
（系展評審提問：「為什麼需要做差分隱私」）。

攻擊一「還原車速」：更新只由一個訓練視窗算出來時，第一層的 權重梯度 ÷ 偏差梯度 就是輸入本身，
  可以直接除出過去 1 小時的 12 筆車速。這是最壞情況（批次 1、一步），用來說明「只有數字、沒有車速」不等於看不出車速。
攻擊二「有沒有出事」：正常的一輪（整個訓練段、批次 64、1 epoch）。攻擊者知道全域模型和這台 VD 其餘所有資料，
  只猜「某一天有沒有一段 1 小時的事故」。做法是把更新投影到「事故那幾筆的梯度差」方向，看 AUC（0.5 = 亂猜）。
  攻擊者知道的比現實多很多，所以這是偏嚴格的稽核，不是實際洩漏機率。

三種訓練：none（不裁剪、不加雜訊）、clip（只裁剪）、dp（裁剪＋σ 雜訊），同一個起始全域模型、同一組事故。
  python scripts/update_leakage.py --data-dir data/processed_28d_32 --out results/leakage
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import calendar_features, client_info, load_client_arrays, make_windows, read_vd_csv  # noqa: E402
from edge_numpy import B0, W0, dp_step, dp_train, per_sample_grads  # noqa: E402
from mec_sim import flat  # noqa: E402

LB, LR, BATCH = 12, 0.2, 64
BIG = 1e9  # 等於不裁剪
MODES = {"none": (0.0, BIG), "clip": (0.0, 1.0), "dp": (1.1, 1.0)}


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def invert_single(before: dict, after: dict) -> np.ndarray:
    """從一步、一筆的更新還原輸入：每個神經元 dW0 = d·x、dB0 = d，相除就是 x；挑 |dB0| 最大的神經元。"""
    dw, db = after[W0] - before[W0], after[B0] - before[B0]
    k = int(np.abs(db).argmax())
    return dw[k] / db[k] if db[k] else np.zeros(dw.shape[1])


def add_incident(speed: np.ndarray, start: int, rng: np.random.Generator, length: int = 12) -> np.ndarray:
    """從 start 起 length 筆（1 小時）改成 10～20 km/h。"""
    s = speed.copy()
    s[start:start + length] = rng.uniform(10, 20, length)
    return s


def windows(speed: np.ndarray, times, d: dict, n_train: int):
    """用固定的標準化參數（沒有事故時的）造訓練視窗，兩種情況只差那幾筆。"""
    return make_windows((speed[:n_train] - d["mean"]) / d["std"], LB, 1, calendar_features(times[:n_train], "tod"))


def grad_sum(g: dict, X, y, clip: float) -> np.ndarray:
    gs = per_sample_grads(g, X, y)
    G = np.concatenate([gs[k].reshape(len(y), -1) for k in g], axis=1)
    return (G * np.minimum(1, clip / (np.linalg.norm(G, axis=1) + 1e-6))[:, None]).sum(0)


def incident_direction(g: dict, A, B, clip: float) -> np.ndarray:
    """「有事故」減「沒事故」的更新期望方向（在起始全域模型上算）。A、B 是 (X, y)，同長度。"""
    diff = (A[0] != B[0]).any(1) | (A[1] != B[1])
    v = -(grad_sum(g, A[0][diff], A[1][diff], clip) - grad_sum(g, B[0][diff], B[1][diff], clip))
    return v / np.linalg.norm(v)


def _job(a):
    data_dir, n_vd, rounds, seed, pids, trials = a
    from edge_mcu_qemu import train_global
    g, _ = train_global(data_dir, n_vd, rounds, seed)
    rows = []
    for pid in pids:
        d = load_client_arrays(data_dir, pid, n_vd, LB, 0.8, 1, "tod", False)
        df = read_vd_csv(Path(data_dir) / client_info(data_dir, pid, n_vd)["file"])
        speed, n_train = df["speed"].to_numpy(float), int(len(df) * 0.8)
        rng = np.random.default_rng([seed, pid, 77])
        # 事故放在原本順暢的一小時（前後都 > 80、沒有缺值），代表「平常不塞的時段突然出事」
        ok = [i for i in range(LB, n_train - 3 * LB) if np.nanmin(speed[i - LB:i + 2 * LB]) > 80
              and not np.isnan(speed[i - LB:i + 2 * LB]).any()]
        start = int(rng.choice(ok))
        with_, without = (windows(s, df["time"], d, n_train) for s in (add_incident(speed, start, rng), speed))
        X, y = without
        pick = rng.choice(len(y), 200, replace=False)
        for mode, (sigma, clip) in MODES.items():
            v = incident_direction(g, with_, without, clip)
            score = {0: [], 1: []}
            for t in range(trials):
                for lab, (Xi, yi) in ((1, with_), (0, without)):
                    r = np.random.default_rng([seed, pid, t, lab, 5])
                    new = dp_train(dict(g), Xi, yi, 1, BATCH, LR, sigma, clip, r)[0]
                    score[lab].append(float((flat(new) - flat(g)) @ v))
            err, base = [], []
            for j in pick:
                new = dp_step(g, X[j:j + 1], y[j:j + 1], LR, sigma, clip, 1, np.random.default_rng([seed, pid, j, 6]))
                xh = np.clip(np.nan_to_num(invert_single(g, new)[-LB:]) * d["std"] + d["mean"], 0, 130)
                truth = X[j, -LB:] * d["std"] + d["mean"]
                err.append(np.abs(xh - truth).mean())
                base.append(np.abs(d["mean"] - truth).mean())
            rows.append({"seed": seed, "pid": pid, "mode": mode, "sigma": sigma, "auc_incident": auc(score[1], score[0]),
                         "recon_mae_kmh": float(np.mean(err)), "recon_median_kmh": float(np.median(err)),
                         "guess_mean_mae_kmh": float(np.mean(base)), "trials": trials})
    return rows


def main() -> int:
    from multiprocessing import Pool

    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--num-vd", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=5, help="起始全域模型先訓練幾輪（DP σ=1.1）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pids", type=int, nargs="+", default=[0, 8, 16, 24])
    ap.add_argument("--trials", type=int, default=100, help="有事故、沒事故各重訓幾次")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with Pool(min(len(a.seeds), 4)) as pool:
        rows = sum(pool.map(_job, [(a.data_dir, a.num_vd, a.rounds, s, a.pids, a.trials) for s in a.seeds]), [])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    t = pd.DataFrame(rows).groupby(["mode", "seed"])[["auc_incident", "recon_mae_kmh", "recon_median_kmh",
                                                    "guess_mean_mae_kmh"]].mean()
    print(t.round(3).to_string())
    print(t.groupby("mode").mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
