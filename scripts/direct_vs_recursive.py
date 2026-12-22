#!/usr/bin/env python3
"""預測 15 分鐘後：現在網頁的遞迴做法（5 分鐘模型接三次）對照直接訓練 horizon=3 的模型（numpy 版 FedAvg、record-level DP）。
兩者用同一批測試視窗、同一個預測目標、同一組 seed。
  python scripts/direct_vs_recursive.py --data-dir data/processed_28d_32 --out results/direct_vs_recursive
"""
from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_client_arrays  # noqa: E402
from edge_numpy import dp_train, predict  # noqa: E402
from mec_sim import flat, init_params, unflat  # noqa: E402

STEP = 2 * np.pi * 5 / 1440  # 5 分鐘在一天的圓上轉多少


def shift_tod(cal: np.ndarray, steps: int) -> np.ndarray:
    """(sin, cos) 時段特徵往後移 steps 個 5 分鐘（負數往前）。"""
    s, c, a = cal[:, 0], cal[:, 1], steps * STEP
    return np.stack([s * np.cos(a) + c * np.sin(a), c * np.cos(a) - s * np.sin(a)], 1)


def recursive(p: dict, X: np.ndarray, steps: int) -> np.ndarray:
    """X 的時段特徵是第 steps 步的目標時間；每步把預測接回車速視窗（同 forecast_live.forecast）。"""
    cal, z = X[:, :2], X[:, 2:]
    for k in range(1, steps + 1):
        out = predict(p, np.concatenate([shift_tod(cal, k - steps), z], 1))
        z = np.concatenate([z[:, 1:], out[:, None]], 1)
    return out


def train(data: list[dict], seed: int, rounds: int) -> dict:
    g = init_params(14, 32, np.random.default_rng([seed, 0]))
    w = np.array([len(d["y_train"]) for d in data], float)
    for rnd in range(1, rounds + 1):
        gv = flat(g)
        U = [flat(dp_train(dict(g), d["X_train"], d["y_train"], 1, 64, 0.2, 1.1, 1.0,
                           np.random.default_rng([seed, pid, rnd]))[0]) - gv for pid, d in enumerate(data)]
        g = unflat(gv + np.average(U, axis=0, weights=w), g)
    return g


def _job(a):
    data_dir, n, rounds, seed = a
    d1, d3 = ([load_client_arrays(data_dir, i, n, 12, 0.8, h, "tod", False) for i in range(n)] for h in (1, 3))
    g1, g3 = train(d1, seed, rounds), train(d3, seed, rounds)
    e = {"naive": [], "recursive": [], "direct": []}
    jam = []
    for d in d3:
        X, y = d["X_test"], d["y_test"]
        for k, p in (("naive", X[:, -1]), ("recursive", recursive(g1, X, 3)), ("direct", predict(g3, X))):
            e[k].append(np.abs(p - y) * d["std"])
        jam.append(y * d["std"] + d["mean"] < 60)
    jam = np.concatenate(jam)
    e = {k: np.concatenate(v) for k, v in e.items()}
    return {"seed": seed, **{k: float(v.mean()) for k, v in e.items()}, **{f"{k}_jam": float(v[jam].mean()) for k, v in e.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--num-vd", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with Pool(min(len(a.seeds), 4)) as pool:
        rows = pool.map(_job, [(a.data_dir, a.num_vd, a.rounds, s) for s in a.seeds])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: round(v, 4) for k, v in r.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
