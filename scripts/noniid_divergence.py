#!/usr/bin/env python3
"""課程作業 4（智慧交通實作 LAB02）的兩個觀察用本專案真實資料重做，並量化智慧交通講義的「安全降級」：

1. Non-IID：真實切分（每台 VD 一個路段，車流型態不同）vs IID 對照（把所有 VD 的訓練視窗打散、照原筆數重分）。
   比較各 VD 塞車樣本比例的分散程度、每輪 client divergence（本地模型與當輪全域模型的 L2 距離平均）與全域模型 MAE。
2. 安全降級：基地台或 MEC 斷線時，VD 只能用手上「上一版」全域模型。拿第 r 輪的全域模型評估，
   看斷線越久誤差多多少，以及最壞退回 naive（下一筆＝最後一筆）時是多少。

VD 端訓練用 edge_numpy（record-level DP-SGD，和 mec_sim.py 相同），只用 numpy／pandas。

  python scripts/noniid_divergence.py --data-dir data/processed_28d_32 --seeds 1 2 3 --out results/noniid
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_client_arrays, load_manifest  # noqa: E402
from edge_numpy import dp_train  # noqa: E402
from mec import fedavg  # noqa: E402
from mec_sim import evaluate, flat, init_params, unflat  # noqa: E402

JAM_KMH = 60.0


def iid_partition(clients: list[dict], rng: np.random.Generator) -> list[dict]:
    """IID 對照：把所有 VD 的訓練視窗（已各自標準化）混在一起打散，照原本每台的筆數重新分配。測試集不動。"""
    X = np.concatenate([d["X_train"] for d in clients])
    y = np.concatenate([d["y_train"] for d in clients])
    idx = rng.permutation(len(y))
    out, s = [], 0
    for d in clients:
        n = len(d["y_train"])
        take = idx[s:s + n]
        s += n
        out.append(dict(d, X_train=X[take], y_train=y[take]))
    return out


def jam_fraction(d: dict) -> float:
    """訓練段實際車速 < 60 km/h 的比例（標準化前的尺度）。"""
    return float(np.mean(d["y_train"] * d["std"] + d["mean"] < JAM_KMH))


def run(clients: list[dict], eval_clients: list[dict], a, seed: int) -> dict:
    g = init_params(clients[0]["X_train"].shape[1], a.hidden, np.random.default_rng([seed, 0]))
    w = np.array([len(d["y_train"]) for d in clients], dtype=np.float64)
    div, history = [], {}
    for rnd in range(1, a.rounds + 1):
        gv = flat(g)
        locs = np.empty((len(clients), gv.size))
        for pid, d in enumerate(clients):
            local, _, _ = dp_train(dict(g), d["X_train"], d["y_train"], 1, a.batch_size, a.lr, a.sigma, a.clip,
                                   np.random.default_rng([seed, pid, rnd]))
            locs[pid] = flat(local)
        new = fedavg(locs, w)
        div.append(float(np.mean(np.linalg.norm(locs - new, axis=1))))
        g = unflat(new, g)
        if rnd in a.snapshots or rnd == a.rounds:
            history[rnd] = evaluate(g, eval_clients)["mae_kmh"]
    return {"divergence": div, "mae_by_round": history, "naive": evaluate(g, eval_clients)["naive_mae_kmh"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="results/noniid")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--snapshots", nargs="+", type=int, default=[1, 2, 5, 10, 15])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=1.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=32)
    a = p.parse_args(argv)

    n = len(load_manifest(a.data_dir)["clients"])
    data_dir = str(Path(a.data_dir).resolve())
    real = [load_client_arrays(data_dir, i, n, 12, 0.8, 1, "tod") for i in range(n)]
    jam = np.array([jam_fraction(d) for d in real])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    res = {"real": [], "iid": []}
    for seed in a.seeds:
        iid = iid_partition(real, np.random.default_rng([seed, 77]))
        res["real"].append(run(real, real, a, seed))
        res["iid"].append(run(iid, real, a, seed))
        print(f"seed {seed}: real MAE {res['real'][-1]['mae_by_round'][a.rounds]:.3f}  "
              f"IID MAE {res['iid'][-1]['mae_by_round'][a.rounds]:.3f}", flush=True)
    jam_iid = np.array([jam_fraction(d) for d in iid_partition(real, np.random.default_rng([a.seeds[0], 77]))])

    def mean_div(kind, r):
        return np.mean([x["divergence"][r - 1] for x in res[kind]])

    last = a.rounds
    lines = [f"# Non-IID 與安全降級（{n} VD、{a.rounds} 輪、DP σ={a.sigma}、seeds {a.seeds}）", "",
             "## 1. 資料偏斜（各 VD 訓練段塞車樣本比例）", "",
             f"- 真實切分：最小 {jam.min():.1%}、中位數 {np.median(jam):.1%}、最大 {jam.max():.1%}（標準差 {jam.std():.1%}）",
             f"- IID 對照：最小 {jam_iid.min():.1%}、最大 {jam_iid.max():.1%}（標準差 {jam_iid.std():.1%}）", "",
             "## 2. Client divergence 與全域模型 MAE", "",
             "| 切分 | 第 1 輪 divergence | 第 %d 輪 divergence | 全域 MAE（各 seed） |" % last, "|---|---|---|---|"]
    for kind, name in (("real", "真實（Non-IID）"), ("iid", "IID 對照")):
        maes = " / ".join(f"{x['mae_by_round'][last]:.3f}" for x in res[kind])
        lines.append(f"| {name} | {mean_div(kind, 1):.4f} | {mean_div(kind, last):.4f} | {maes} |")
    ratio = mean_div("real", last) / max(mean_div("iid", last), 1e-12)
    diffs = [r["mae_by_round"][last] - i["mae_by_round"][last] for r, i in zip(res["real"], res["iid"])]
    lines += ["", f"第 {last} 輪真實切分的 divergence 是 IID 的 {ratio:.1f} 倍；全域 MAE 配對差（真實 − IID）"
              f"{' / '.join(f'{d:+.3f}' for d in diffs)}。兩者都在同一組真實測試資料上評估。", "",
              "## 3. 安全降級：斷線後只能用舊的全域模型", "",
              "| VD 手上的模型 | 全域 MAE（3 seed 平均） | 比最新模型多 |", "|---|---|---|"]
    final = np.mean([x["mae_by_round"][last] for x in res["real"]])
    for r in sorted(set(a.snapshots) | {last}):
        m = np.mean([x["mae_by_round"][r] for x in res["real"]])
        lines.append(f"| 第 {r} 輪的全域模型（斷線 {last - r} 輪） | {m:.3f} | {m - final:+.3f} |")
    lines.append(f"| 退回 naive（下一筆＝最後一筆） | {res['real'][0]['naive']:.3f} | {res['real'][0]['naive'] - final:+.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "raw.json").write_text(json.dumps({"jam_real": jam.tolist(), "jam_iid": jam_iid.tolist(), **res},
                                             ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
