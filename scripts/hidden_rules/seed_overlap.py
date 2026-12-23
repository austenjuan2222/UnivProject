#!/usr/bin/env python3
"""量「相鄰 seed 共用雜訊」的影響：同一組 VD、同一個設定，每組 3 個連號 seed、組間相隔 100 萬，看組內是不是比組間像。

client_app 的亂數種子是 seed + 1000×VD編號 + 輪次，所以 seed=1 的第 r+1 輪和 seed=2 的第 r 輪完全相同（批次與 DP 雜訊都一樣）。
這裡直接呼叫 client_app._dp_train，種子的設法和 train_fn 逐行相同，聚合是依樣本數加權的 FedAvg。

  python scripts/hidden_rules/seed_overlap.py --data-dir data/processed_28d --groups 12
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from client_app import _dp_train  # noqa: E402
from data import load_client_arrays, load_manifest  # noqa: E402
from task import TrafficModel, evaluate, make_loader, set_seed, unwrap  # noqa: E402

CFG = {"sigma": 1.1, "clip": 1.0, "delta": 1e-5, "loss": "mse"}


def run(args):
    data_dir, seed, rounds, sigma = args
    cfg = {**CFG, "sigma": sigma}
    torch.set_num_threads(1)
    n = len(load_manifest(data_dir)["clients"])
    ds = [load_client_arrays(data_dir, i, n, calendar="tod") for i in range(n)]
    new = lambda: TrafficModel(12, 32, True, 2)  # noqa: E731
    set_seed(seed)
    g = {k: v.clone() for k, v in new().state_dict().items()}
    start = torch.cat([v.flatten() for v in g.values()])
    w = np.array([len(d["y_train"]) for d in ds], float)
    w /= w.sum()
    for rnd in range(1, rounds + 1):
        acc = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in g.items()}
        for pid, d in enumerate(ds):
            s = seed + 1000 * pid + rnd              # 和 client_app.train_fn 相同
            set_seed(s)
            m = new()
            m.load_state_dict(g)
            opt = torch.optim.SGD(m.parameters(), lr=0.2)
            m = _dp_train(m, opt, make_loader(d["X_train"], d["y_train"], 64, True, seed=s), cfg, None, 1)[0]
            for k, v in unwrap(m).state_dict().items():
                acc[k] += w[pid] * v.double()
        g = {k: v.float() for k, v in acc.items()}
    m = new()
    m.load_state_dict(g)
    r = [evaluate(m, d["X_test"], d["y_test"], d["mean"], d["std"])["mae_kmh"] for d in ds]
    t = np.array([len(d["y_test"]) for d in ds], float)
    return (sigma, seed), (float(np.dot(r, t) / t.sum()), (torch.cat([v.flatten() for v in g.values()]) - start).numpy())


def anova(x: np.ndarray) -> str:
    """x：(組, 組內 seed)。組內是連號 seed，組間相隔 100 萬。獨立時組內變異 = 組間變異，組內相關 = 0。"""
    from scipy import stats
    k, m = x.shape
    within = x.var(axis=1, ddof=1).mean()
    between = m * x.mean(1).var(ddof=1)
    f = between / within
    icc = (between - within) / (between + (m - 1) * within)
    return (f"平均 {x.mean():.4f}；組內標準差 {np.sqrt(within):.4f}、組間換算 {np.sqrt(between):.4f}；"
            f"F({k - 1}, {k * (m - 1)}) = {f:.2f}，p = {stats.f.sf(f, k - 1, k * (m - 1)):.4f}；組內相關 {icc:+.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--groups", type=int, default=12)
    p.add_argument("--size", type=int, default=3, help="每組幾個連號 seed（專案慣例是 3）")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--sigmas", type=float, nargs=2, default=[1.1, 1.5])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    seeds = [[1 + i + 1_000_000 * k for i in range(a.size)] for k in range(a.groups)]
    jobs = [(a.data_dir, s, a.rounds, z) for z in a.sigmas for g in seeds for s in g]
    with Pool(a.workers) as pool:
        out = dict(pool.imap_unordered(run, jobs))
    mae = {z: np.array([[out[z, s][0] for s in g] for g in seeds]) for z in a.sigmas}
    for z in a.sigmas:
        print(f"σ={z} 的 MAE：{anova(mae[z])}")
    print(f"同 seed 配對差（σ={a.sigmas[1]} − σ={a.sigmas[0]}）：{anova(mae[a.sigmas[1]] - mae[a.sigmas[0]])}")
    # 訓練造成的位移（最後模型 − 初始模型）兩兩內積相關：DP 雜訊共用多少看這裡最直接
    d = np.array([[out[a.sigmas[0], s][1] for s in g] for g in seeds])
    flat = d.reshape(-1, d.shape[-1])
    c = np.corrcoef(flat - flat.mean(0))
    same = np.array([[i // a.size == j // a.size and i != j for j in range(len(c))] for i in range(len(c))])
    other = ~same & ~np.eye(len(c), dtype=bool)
    print(f"模型位移的相關係數：連號 seed {c[same].mean():+.3f}，相隔很遠的 seed {c[other].mean():+.3f}")


if __name__ == "__main__":
    main()
