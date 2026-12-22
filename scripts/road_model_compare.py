#!/usr/bin/env python3
"""一條路一個模型，還是多條路共用一個模型？（不訓練，只讀 nationwide_eval.py 存好的模型）

每條路的測試資料都用每個模型預測，各做兩種：
  微調前（raw）  全域模型直接用
  微調後（ft）   每台 VD 在自己的訓練段再跑 --ft-epochs 個 epoch（同 weak_spot_fix.py，不加雜訊、不上傳）
標準化一律用該台 VD 自己的訓練段，所以「換路」是指模型沒看過那條路，不是完全沒有那條路的資料。

極端情況分組：
  塞車           實際 < 60 km/h；嚴重塞車：實際 < 40 km/h
  正在急減速     最後一筆比 3 筆前低 ≥ 15 km/h（預測當下就看得到）
  下一筆驟降     實際比最後一筆低 ≥ 15 km/h（事後才知道；naive 在這組必然至少錯 15，只適合模型間互比）

範例（模型先各自訓練好；joint 是兩條路的 VD 放同一個資料夾訓練）：
  python scripts/road_model_compare.py --roads n1=data/n1 n3=data/n3 \\
      --models n1=results/n1/models n3=results/n3/models joint=results/joint/models --out results/road_compare
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from edge_numpy import predict  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402
from nationwide_eval import JAM_KMH, KEYS, day_bootstrap, load_fold, parse_fold, region, time_band  # noqa: E402
from weak_spot_fix import local_finetune  # noqa: E402

SHARP_KMH = 15.0
MIN_VDS, MIN_N, MIN_DAYS = 10, 1000, 3   # 低於任一項就標「樣本少」
GROUPS = {
    "全部": lambda d: np.ones(len(d), bool),
    "北段北向": lambda d: (d["region"] == "北段") & (d["dir"] == "N"),
    "北段南向": lambda d: (d["region"] == "北段") & (d["dir"] == "S"),
    "中段": lambda d: d["region"] == "中段",
    "南段": lambda d: d["region"] == "南段",
    "晨峰": lambda d: d["band"] == "晨峰",
    "昏峰": lambda d: d["band"] == "昏峰",
    "塞車（<60）": lambda d: d["y"] < JAM_KMH,
    "嚴重塞車（<40）": lambda d: d["y"] < 40,
    "正在急減速": lambda d: d["trend"] <= -SHARP_KMH,
    "下一筆驟降": lambda d: d["y"] - d["last"] <= -SHARP_KMH,
}


def _job(args):
    road, data_dir, fold, seed, models, a = args
    t0 = time.time()
    params = {}
    for name, folder in models.items():
        with np.load(Path(folder) / f"{fold[0]}_dp_s{seed}.npz") as z:
            params[name] = {k: z[k] for k in KEYS}
    parts = []
    for pid, d in enumerate(load_fold(Path(data_dir), fold, a.lookback, a.calendar)):
        kmh = lambda z: (z * d["std"] + d["mean"]).astype(np.float32)  # noqa: B023,E731
        y, raw = kmh(d["y_test"]), kmh(d["X_test"][:, -a.lookback:])
        tt = pd.DatetimeIndex(d["t_test"])
        cols = {"y": y, "last": raw[:, -1], "trend": raw[:, -1] - raw[:, -4], "date": tt.normalize(),
                "band": time_band(tt.hour + tt.minute / 60), "e_naive": np.abs(raw[:, -1] - y)}
        for name, g in params.items():
            rng = np.random.default_rng([seed, pid, 999])   # 每個模型同一組微調批次，才是配對比較
            ft = local_finetune(dict(g), d["X_train"], d["y_train"], a.ft_epochs, a.batch_size, a.ft_lr, rng)
            cols[f"{name}|raw"] = np.abs(kmh(predict(g, d["X_test"])) - y)
            cols[f"{name}|ft"] = np.abs(kmh(predict(ft, d["X_test"])) - y)
        f = pd.DataFrame(cols)
        f["vdid"], f["region"], f["dir"] = d["vdid"], region(vd_km(d["vdid"])), vd_direction(d["vdid"])
        parts.append(f)
    df = pd.concat(parts, ignore_index=True).astype({c: "category" for c in ("vdid", "band", "region", "dir")})
    print(f"{road} {fold[0]} seed={seed} VD={len(parts)} " +
          " ".join(f"{c}={df[c].mean():.3f}" for c in df if c == "e_naive" or "|" in c) +
          f" {time.time() - t0:.0f}s", flush=True)
    return df


def ci(sub: pd.DataFrame, diff: np.ndarray, rng) -> tuple[float, float]:
    g = pd.DataFrame({"date": sub["date"].to_numpy(), "d": diff}).groupby("date")["d"].agg(["sum", "count"])
    return day_bootstrap(g["sum"].to_numpy(), g["count"].to_numpy(), rng)


def summarize(road: str, fold: str, frames: list[pd.DataFrame], own: str) -> list[dict]:
    """frames：同一條路、同一切法，各 seed 一份（列順序相同）。own＝這條路自己訓練的模型名稱。"""
    rng, base, rows = np.random.default_rng(0), frames[0], []
    models = [c for c in base if "|" in c]
    errs = {m: np.stack([f[m].to_numpy() for f in frames], 1) for m in models}
    for gname, fn in GROUPS.items():
        mask = np.asarray(fn(base))
        sub = base[mask]
        if not len(sub):
            continue
        nv = sub["e_naive"].to_numpy()
        days, vds = sub["date"].nunique(), sub["vdid"].nunique()
        for m in models:
            name, stage = m.split("|")
            e, o = errs[m][mask], errs[f"{own}|{stage}"][mask]
            lo, hi = ci(sub, e.mean(1) - nv, rng)
            olo, ohi = ci(sub, (e - o).mean(1), rng) if name != own else (0.0, 0.0)
            rows.append({
                "road": road, "fold": fold, "group": gname, "model": name, "stage": stage, "vds": vds, "n": len(sub),
                "days": days, "small": vds < MIN_VDS or len(sub) < MIN_N or days < MIN_DAYS,
                "mae": e.mean(), "mae_seeds": " / ".join(f"{v:.3f}" for v in e.mean(0)), "naive": nv.mean(),
                "improve_pct": 100 * (1 - e.mean() / nv.mean()), "seeds_beat_naive": int((e.mean(0) < nv.mean()).sum()),
                "vs_naive_lo": lo, "vs_naive_hi": hi, "vs_own": (e - o).mean(), "vs_own_lo": olo, "vs_own_hi": ohi,
                "seeds_beat_own": int((e.mean(0) < o.mean(0)).sum())})
    return rows


def markdown(s: pd.DataFrame, n_seeds: int) -> str:
    lines = ["# 各自訓練、換路、合訓的比較（DP，MAE km/h）", "",
             "raw＝微調前、ft＝每台 VD 本機微調後。「比自己訓練」＝和這條路自己訓練、同階段的模型相差多少（負＝更好）。",
             f"區間為按天重抽 95%；VD < {MIN_VDS}、樣本 < {MIN_N} 或天數 < {MIN_DAYS} 標「樣本少」。", ""]
    for (road, fold), g in s.groupby(["road", "fold"], sort=False):
        lines += [f"## {road}、切法 {fold}", "",
                  "| 組別 | VD | 樣本 | 天 | 模型 | 階段 | MAE | naive | 改善 | 贏 naive seed | 模型−naive [95%] | 比自己訓練 [95%] |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            own = "—" if r.vs_own_lo == r.vs_own_hi == 0 else f"{r.vs_own:+.3f} [{r.vs_own_lo:+.3f}, {r.vs_own_hi:+.3f}]"
            lines.append(f"| {r.group}{'（樣本少）' if r.small else ''} | {r.vds} | {r.n} | {r.days} | {r.model} | {r.stage} | "
                         f"{r.mae:.3f} | {r.naive:.3f} | {r.improve_pct:+.1f}% | {r.seeds_beat_naive}/{n_seeds} | "
                         f"[{r.vs_naive_lo:+.3f}, {r.vs_naive_hi:+.3f}] | {own} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pair = lambda s: tuple(s.split("=", 1))  # noqa: E731
    p.add_argument("--roads", nargs="+", type=pair, required=True, help="名稱=資料夾；名稱要和自己訓練的模型同名")
    p.add_argument("--models", nargs="+", type=pair, required=True, help="名稱=<out>/models")
    p.add_argument("--out", required=True)
    p.add_argument("--folds", nargs="+", default=["main", "w3", "w4"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--ft-epochs", type=int, default=2)
    p.add_argument("--ft-lr", type=float, default=0.05)
    p.add_argument("--lookback", type=int, default=12)
    p.add_argument("--calendar", default="tod")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    models = dict(a.models)
    if missing := [r for r, _ in a.roads if r not in models]:
        p.error(f"--models 缺少這些路自己訓練的模型：{missing}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = [(r, d, parse_fold(f)) for r, d in a.roads for f in a.folds]
    jobs = [(r, d, f, s, models, a) for r, d, f in keys for s in a.seeds]
    rows, buf = [], []
    with Pool(min(a.workers, len(jobs))) as pool:
        for job, df in zip(jobs, pool.imap(_job, jobs)):   # 依序收，湊滿一組 seed 就彙總，不把全部留在記憶體
            buf.append(df)
            if len(buf) == len(a.seeds):
                rows += summarize(job[0], job[2][0], buf, job[0])
                buf = []
    s = pd.DataFrame(rows)
    s.to_csv(out / "groups.csv", index=False, encoding="utf-8")
    (out / "summary.md").write_text(markdown(s, len(a.seeds)), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
