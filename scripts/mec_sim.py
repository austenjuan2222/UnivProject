#!/usr/bin/env python3
"""5G MEC 兩層聚合實驗：單層（VD → 雲端）vs 兩層（VD → MEC → 雲端），同一份資料、同一組 seed 配對比較。

VD 端訓練用 edge_numpy（和 Opacus 同一個 record-level DP-SGD 演算法，只靠 numpy），所以這支腳本不需要
Flower／PyTorch，也不會動到正式實驗流程；數字只在本腳本內互相比較（單層對照組也在這裡用同一份程式重跑）。

每個設定名稱：
  flat-fedavg                    單層 FedAvg（基準）
  flat-multikrum                 單層 Multi-Krum（雲端要看個別更新，不能配安全聚合）
  mec:<分組>-fedavg               兩層 FedAvg（數學上等於單層 FedAvg，用來確認）
  mec:<分組>-multikrum-secagg     MEC 層 Multi-Krum ＋ MEC → 雲端安全聚合（雲端只看到加總）
分組：direction（北向／南向各一台 MEC）或 size:K（沿線每 K 台相鄰 VD 一台 MEC）。

範例（桌機，真實資料 32 VD）：
  python scripts/mec_sim.py --data-dir data/processed_28d_32 --seeds 1 2 3 --rounds 20 --out results/mec
  python scripts/mec_sim.py --data-dir data/processed_28d_32 --attack-ids 3,9,14,20,27 --byzantine-f 3 --out results/mec_attack5
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import load_client_arrays, load_manifest, n_calendar  # noqa: E402
from edge_numpy import dp_train, predict  # noqa: E402
from mec import assign_mec, backhaul, hierarchical_round, multikrum, fedavg  # noqa: E402
from security import poison_update  # noqa: E402

KEYS = ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"]


def init_params(n_in: int, hidden: int, rng: np.random.Generator) -> dict:
    """和 torch.nn.Linear 預設初始化同分佈：權重與偏差都是 U(−1/√fan_in, 1/√fan_in)。"""
    shapes = [(hidden, n_in), (hidden,), (hidden, hidden), (hidden,), (1, hidden), (1,)]
    fans = [n_in, n_in, hidden, hidden, hidden, hidden]
    return {k: rng.uniform(-1 / np.sqrt(f), 1 / np.sqrt(f), s).astype(np.float32)
            for k, s, f in zip(KEYS, shapes, fans)}


def flat(p: dict) -> np.ndarray:
    return np.concatenate([p[k].ravel() for k in KEYS]).astype(np.float64)


def unflat(v: np.ndarray, like: dict) -> dict:
    out, i = {}, 0
    for k in KEYS:
        n = like[k].size
        out[k] = v[i:i + n].reshape(like[k].shape).astype(np.float32)
        i += n
    return out


def evaluate(p: dict, clients: list[dict]) -> dict:
    err, naive, n = 0.0, 0.0, 0
    for d in clients:
        pred = predict(p, d["X_test"])
        err += float(np.abs((pred - d["y_test"]) * d["std"]).sum())
        naive += float(np.abs((d["X_test"][:, -1] - d["y_test"]) * d["std"]).sum())
        n += len(d["y_test"])
    return {"mae_kmh": err / n, "naive_mae_kmh": naive / n}


def run_one(config: str, clients: list[dict], vdids: list[str], a, seed: int) -> dict:
    n_in = clients[0]["X_train"].shape[1]
    g = init_params(n_in, a.hidden, np.random.default_rng([seed, 0]))
    attackers = set(a.attack)
    w = np.array([len(d["y_train"]) for d in clients], dtype=np.float64)
    if config.startswith("mec:"):
        rest = config[4:]
        mode = rest.split("-")[0]
        mec_agg = "multikrum" if "multikrum" in rest else "fedavg"
        cloud = "secagg" if rest.endswith("secagg") else "fedavg"
        groups = assign_mec(vdids, mode)
    else:
        groups = None
    rejected_attackers, rejected_honest, clipped, f_used = 0, 0, 0, str(a.byzantine_f if "multikrum" in config else 0)
    for rnd in range(1, a.rounds + 1):
        gv = flat(g)
        U = np.empty((len(clients), gv.size))
        for pid, d in enumerate(clients):
            rng = np.random.default_rng([seed, pid, rnd])
            local, _, _ = dp_train(dict(g), d["X_train"], d["y_train"], a.local_epochs, a.batch_size, a.lr,
                                   a.sigma, a.clip, rng)
            if pid in attackers:
                prng = np.random.default_rng([seed, rnd] if a.attack_type == "collude" else [seed, pid, rnd])
                local = poison_update(g, local, a.attack_type, a.attack_scale, prng)
            U[pid] = flat(local) - gv
        if config == "flat-fedavg":
            delta, used = fedavg(U, w), list(range(len(clients)))
        elif config == "flat-multikrum":
            delta, used = multikrum(U, w, a.byzantine_f)
        elif groups is not None:
            delta, info = hierarchical_round(U, w, groups, mec_agg, a.byzantine_f, cloud, rnd, seed)
            used = [i for x in info["used"] for i in x]
            clipped += info["secagg_clipped"]
            f_used = "/".join(map(str, info["f_per_mec"]))
        else:
            raise ValueError(f"未知的設定：{config}")
        dropped = set(range(len(clients))) - set(used)
        rejected_attackers += len(dropped & attackers)
        rejected_honest += len(dropped - attackers)
        g = unflat(gv + delta, g)
    r = evaluate(g, clients)
    r.update({"config": config, "seed": seed, "rejected_attackers": rejected_attackers,
              "rejected_honest": rejected_honest, "secagg_clipped": clipped, "f_used": f_used,
              "cloud_uploads_per_round": len(groups) if groups else len(clients)})
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="results/mec")
    p.add_argument("--configs", nargs="+", default=[
        "flat-fedavg", "mec:direction-fedavg", "mec:size:8-fedavg",
        "flat-multikrum", "mec:direction-multikrum-secagg", "mec:size:8-multikrum-secagg"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=1.1, help="DP-SGD 雜訊倍數（record-level）")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--lookback", type=int, default=12)
    p.add_argument("--calendar", default="tod")
    p.add_argument("--byzantine-f", type=int, default=3, help="Multi-Krum 假設的被入侵台數（MEC 層依組大小自動降低）")
    p.add_argument("--attack-ids", default="", help="例如 3,9,14：這些 VD（manifest 編號）被入侵")
    p.add_argument("--attack-type", default="flip", choices=["flip", "noise", "collude"])
    p.add_argument("--attack-scale", type=float, default=10.0)
    a = p.parse_args(argv)
    a.attack = [int(x) for x in a.attack_ids.split(",") if x.strip()]

    manifest = load_manifest(a.data_dir)
    n = len(manifest["clients"])
    data_dir = str(Path(a.data_dir).resolve())
    clients = [load_client_arrays(data_dir, i, n, a.lookback, 0.8, 1, a.calendar) for i in range(n)]
    vdids = [d["vdid"] for d in clients]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_params = flat(init_params(a.lookback + n_calendar(a.calendar), a.hidden, np.random.default_rng(0))).size

    rows = []
    for cfg in a.configs:
        for seed in a.seeds:
            t0 = time.time()
            r = run_one(cfg, clients, vdids, a, seed)
            r["seconds"] = round(time.time() - t0, 1)
            rows.append(r)
            print(f"{cfg:34s} seed={seed}  MAE={r['mae_kmh']:.3f}  naive={r['naive_mae_kmh']:.3f}  "
                  f"拒絕 攻擊者/誠實={r['rejected_attackers']}/{r['rejected_honest']}  {r['seconds']}s", flush=True)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    base = {r["seed"]: r["mae_kmh"] for r in rows if r["config"] == a.configs[0]}
    spread = (max(base.values()) - min(base.values())) if len(base) > 1 else 0.0
    lines = [f"# MEC 兩層聚合實驗（{n} VD、{a.rounds} 輪、σ={a.sigma}、seeds {a.seeds}、被入侵 {a.attack or '無'}）", "",
             f"基準：{a.configs[0]}；seed 間差距（基準組最大−最小）= {spread:.3f}", "",
             "| 設定 | 雲端每輪收到份數 | Multi-Krum 的 f（各 MEC） | MAE 平均 | 各 seed | 對基準的配對差值 | 判讀 |",
             "|---|---|---|---|---|---|---|"]
    for cfg in a.configs:
        rs = [r for r in rows if r["config"] == cfg]
        diffs = [r["mae_kmh"] - base[r["seed"]] for r in rs if r["seed"] in base]
        sig = ("—" if cfg == a.configs[0] else
               ("不顯著" if not diffs or max(abs(x) for x in diffs) < spread or
                not (all(x > 0 for x in diffs) or all(x < 0 for x in diffs)) else "顯著"))
        lines.append(f"| {cfg} | {rs[0]['cloud_uploads_per_round']} | {rs[0]['f_used']} | {np.mean([r['mae_kmh'] for r in rs]):.3f} | "
                     f"{' / '.join(f'{r['mae_kmh']:.3f}' for r in rs)} | "
                     f"{' / '.join(f'{x:+.3f}' for x in diffs)} | {sig} |")
    if any(int(x) < a.byzantine_f for r in rows if "multikrum" in r["config"] for x in r["f_used"].split("/")):
        lines += ["", f"⚠ 有 MEC 轄區太小，Multi-Krum 只能假設少於 {a.byzantine_f} 台被入侵（每組至少要 2f+3 台）；"
                  "被入侵的 VD 若集中在同一台 MEC，超過該組 f 的部分擋不住。"]
    lines += ["", f"naive（下一筆＝最後一筆）MAE：{rows[0]['naive_mae_kmh']:.3f}", "",
              "回程流量（每輪雲端收到的上傳，float32）："]
    for mode in sorted({c[4:].split("-")[0] for c in a.configs if c.startswith("mec:")}):
        b = backhaul(n, assign_mec(vdids, mode), n_params)
        lines.append(f"- {mode}：{b['flat_uploads']} 份 {b['flat_bytes'] / 1024:.1f} KB → "
                     f"{b['mec_uploads']} 份 {b['mec_bytes'] / 1024:.1f} KB（少 {b['reduction']:.0%}）")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
