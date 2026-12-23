#!/usr/bin/env python3
"""不用 PyTorch 時，一台 VD 本地訓練要多少記憶體（和 scripts/edge_footprint.py 的 PyTorch＋Opacus 版比較）。

父行程用 data.py 切好這台 VD 的訓練／測試視窗存成 .npz（VD 上這一步可以用 numpy 自己做），
再開一個只 import numpy、psutil 和 edge_numpy 的子行程量記憶體與時間；最後在父行程用同樣的設定
跑 PyTorch＋Opacus 版本地訓練，比較本地測試 MAE（DP 雜訊不同，只能比分布，不會一模一樣）。

  python scripts/edge_footprint_numpy.py --data-dir data/processed_28d_32 --rounds 20 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 和 PyTorch 那邊一樣單執行緒
    os.environ[v] = "1"
import sys, time, json
import psutil
proc = psutil.Process(); base = proc.memory_info().rss
import numpy as np
sys.path.insert(0, sys.argv[1])
from edge_numpy import dp_train, predict
libs = proc.memory_info().rss
d = np.load(sys.argv[2]); c = json.loads(sys.argv[3])
p = {k[2:]: d[k] for k in d.files if k.startswith("p:")}
rng = np.random.default_rng(c["seed"]); peak = proc.memory_info().rss; times = []
for _ in range(c["rounds"]):
    t0 = time.perf_counter()
    p, q, steps = dp_train(p, d["X_train"], d["y_train"], c["epochs"], c["batch_size"], c["lr"], c["sigma"], c["clip"], rng)
    times.append(time.perf_counter() - t0); peak = max(peak, proc.memory_info().rss)
mae = float(np.abs((predict(p, d["X_test"]) - d["y_test"]) * float(d["std"])).mean())
print(json.dumps({"base": base, "libs": libs, "peak": peak, "sec": sorted(times)[len(times) // 2], "mae": mae, "q": q, "steps": steps}))
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--pid", type=int, default=0)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = p.parse_args(argv)

    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import numpy as np
    import torch

    from client_app import _new_model
    from edge_footprint import torch_rounds, vd_setup
    from task import evaluate, set_seed

    torch.set_num_threads(1)
    cfg, d = vd_setup(a.data_dir, a.pid, a.rounds)
    c = {k: cfg[k] for k in ("epochs", "batch_size", "lr", "sigma", "clip", "rounds")}
    assert cfg["residual"], "edge_numpy 只實作 residual=true（目前預設）"

    print(f"VD {a.pid}：訓練 {len(d['y_train'])} 筆，每輪 {c['epochs']} epoch，{a.rounds} 輪，只在本地訓練（不聯邦）")
    print("| seed | numpy：Python 本身 | 載入 numpy 後 | 峰值 | 每輪中位數 | 本地測試 MAE | PyTorch＋Opacus MAE |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        for seed in a.seeds:
            set_seed(seed)
            init = _new_model(cfg).state_dict()
            f = Path(tmp) / f"vd{seed}.npz"
            np.savez(f, X_train=d["X_train"], y_train=d["y_train"], X_test=d["X_test"], y_test=d["y_test"],
                     std=np.float32(d["std"]), **{f"p:{k}": v.numpy() for k, v in init.items()})
            out = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT), str(f), json.dumps(c | {"seed": seed})],
                                 capture_output=True, text=True, check=True)
            r = json.loads(out.stdout.strip().splitlines()[-1])
            # 對照：同樣起點、同樣設定，用 client_app 的 PyTorch＋Opacus DP-SGD
            for _, state, _ in torch_rounds(cfg, d, init, a.rounds, seed * 1000, seed * 1000):
                pass
            m = _new_model(cfg)
            m.load_state_dict(state)
            t = evaluate(m, d["X_test"], d["y_test"], d["mean"], d["std"])["mae_kmh"]
            mb = 2 ** 20
            print(f"| {seed} | {r['base'] / mb:.0f} MB | {r['libs'] / mb:.0f} MB | {r['peak'] / mb:.0f} MB | "
                  f"{r['sec']:.3f} 秒 | {r['mae']:.3f} | {t:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
